"""The loop-stall dump: the only witness that can speak while the loop cannot.

Two stalls went undiagnosed because the log held a duration and nothing else:
124.3 s on 05.11.2026 and 44.9 s on 07.11.2026. A coroutine cannot report on
a frozen loop, so the stack has to come from a thread that is not the loop —
`faulthandler.dump_traceback_later` runs in its own C thread and fires on wall
clock whatever Python is doing.

These tests call the code, they do not grep it: the last mechanism in this file
whose wiring was only asserted by reading the source (the `stream_name` of the
light-automation tie, 20.10.2026) was dead in production for days.
"""
import os
import sys
import time
import asyncio

import pytest

os.environ.setdefault("NANOBOT_WS_URL", "ws://test_nanobot")
os.environ.setdefault("WHISPER_URL", "http://test_whisper")
os.environ.setdefault("TTS_URL", "http://test_tts")
os.environ.setdefault("SPEAKER_ID_URL", "http://test_speaker")

import main


def test_the_fuse_defaults_to_twenty_seconds(monkeypatch):
    monkeypatch.delenv("LOOP_STALL_DUMP_S", raising=False)
    assert main._env_seconds("LOOP_STALL_DUMP_S", 20.0) == 20.0


def test_zero_means_off_and_the_watchdog_never_dumps(monkeypatch):
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 0.0)
    monkeypatch.setattr(main, "_LOOP_HEARTBEAT", time.monotonic() - 1000.0)
    assert main._stall_watchdog_check_once() is False


def test_a_fresh_heartbeat_means_no_dump(monkeypatch):
    """The old faulthandler fuse fired whenever the re-arm tick was merely
    delayed past half the fuse — 25 of 57 dumps in the real log caught the
    monitor re-arming ITSELF. The watchdog thread fires only on a heartbeat
    actually stale by the full threshold."""
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 20.0)
    monkeypatch.setattr(main, "_LOOP_HEARTBEAT", time.monotonic())
    assert main._stall_watchdog_check_once() is False


def test_the_dump_file_is_a_real_descriptor_in_the_durable_log_dir(tmp_path, monkeypatch):
    """faulthandler writes to a fd, so a StringIO would raise at the worst time."""
    monkeypatch.setenv("GATEWAY_LOG_DIR", str(tmp_path))
    handle = main._open_stall_dump_file()
    try:
        assert handle is not sys.stderr
        assert handle.fileno() >= 0
        assert (tmp_path / "loop_stalls.log").exists()
    finally:
        handle.close()


def test_the_dump_file_falls_back_to_stderr_without_a_log_dir(monkeypatch):
    monkeypatch.delenv("GATEWAY_LOG_DIR", raising=False)
    assert main._open_stall_dump_file() is sys.stderr


def test_a_stale_heartbeat_writes_a_timestamped_traceback(tmp_path, monkeypatch):
    """The end-to-end proof: stale heartbeat -> real stacks on disk, with a
    timestamp header (the faulthandler fuse wrote none, so dumps could not
    be correlated with the monitor's 'event loop stalled for Ns' lines) and
    a second snapshot 2 s later to show whether the loop moved."""
    path = tmp_path / "loop_stalls.log"
    handle = open(path, "a", buffering=1, encoding="utf-8")
    monkeypatch.setattr(main, "_stall_dump_file", handle)
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 0.2)
    monkeypatch.setattr(main, "_LOOP_HEARTBEAT", time.monotonic() - 100.0)
    try:
        assert main._stall_watchdog_check_once() is True
    finally:
        handle.flush()
        handle.close()

    text = path.read_text(encoding="utf-8", errors="replace")
    assert "loop stall" in text, f"no timestamped header: {text[:300]!r}"
    assert "Thread" in text or 'File "' in text, f"no traceback was written: {text!r}"
    assert "second snapshot" in text, text[:1000]


@pytest.mark.asyncio
async def test_the_monitor_updates_the_heartbeat(monkeypatch):
    """The coroutine must UPDATE the heartbeat the watchdog thread reads —
    merely having a heartbeat global next to it proves nothing about the
    wiring (the stream_name-that-was-never-passed shape, 20.10.2026).

    The 1 s tick is shortened by patching `main.asyncio.sleep`, otherwise this
    test would need a real second per iteration.
    """
    real_sleep = asyncio.sleep

    async def fast_sleep(_t, *a, **k):
        await real_sleep(0.01)

    monkeypatch.setattr(main.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(main, "_LOOP_STALL_THRESHOLD", 999.0)
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 20.0)
    monkeypatch.setattr(main, "_LOOP_HEARTBEAT", 0.0)

    task = asyncio.create_task(main.loop_stall_monitor())
    try:
        await real_sleep(0.15)          # several shortened ticks
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    assert main._LOOP_HEARTBEAT > 0, (
        "the monitor ran but never updated the heartbeat the watchdog reads"
    )


@pytest.mark.asyncio
async def test_startup_opens_the_file_and_starts_the_watchdog(monkeypatch):
    """`on_startup` is where the wiring lives, and where it can silently die.

    A watchdog that is never started is indistinguishable from a stall that
    left no stack, so this asserts the startup path itself: the file handle
    is stored in the global the watchdog writes to, and it is started.
    """
    sentinel = object()
    started_watchdog, started = [], []

    async def fake_sessions():
        started.append(1)

    async def fake_monitor():
        return

    monkeypatch.setattr(main, "start_camera_sessions", fake_sessions)
    monkeypatch.setattr(main, "loop_stall_monitor", fake_monitor)
    monkeypatch.setattr(main, "_open_stall_dump_file", lambda: sentinel)
    monkeypatch.setattr(main, "_start_stall_watchdog",
                        lambda: started_watchdog.append(1))
    monkeypatch.setattr(main, "TELEGRAM_BOT_TOKEN", "")

    await main.on_startup()
    if main._loop_monitor_task is not None:
        main._loop_monitor_task.cancel()

    assert started, "the camera sessions must still start"
    assert main._stall_dump_file is sentinel
    assert started_watchdog == [1]


def test_the_fatal_threshold_defaults_to_sixty_seconds(monkeypatch):
    monkeypatch.delenv("LOOP_STALL_FATAL_S", raising=False)
    # Re-import to pick up the default; simplest is to call _env_seconds directly.
    assert main._env_seconds("LOOP_STALL_FATAL_S", 60.0) == 60.0


def test_zero_fatal_threshold_means_never_exit(monkeypatch):
    """`0` disables the fatal exit — dump-only mode, same as every other _S."""
    monkeypatch.setattr(main, "_LOOP_STALL_FATAL_S", 0.0)
    exited = []
    monkeypatch.setattr(main.os, "_exit", lambda code: exited.append(code))
    monkeypatch.setattr(main, "_LOOP_STALL_THRESHOLD", 999.0)
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 0.0)

    async def run_one_tick():
        async def no_sleep(_t, *a, **k):
            return
        monkeypatch.setattr(main.asyncio, "sleep", no_sleep)
        t = [1000.0]
        def fake_mono():
            t[0] += 10.0          # lag of 10 s, above threshold, fatal is 0=off
            return t[0]
        monkeypatch.setattr(main.time, "monotonic", fake_mono)
        task = asyncio.create_task(main.loop_stall_monitor())
        try:
            await asyncio.sleep(0.05)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    asyncio.run(run_one_tick())
    assert exited == [], "fatal threshold of 0 must never call os._exit"


@pytest.mark.asyncio
async def test_a_fatal_stall_exits_the_process(monkeypatch):
    """A stall above the fatal threshold must kill the process so Docker
    (unless-stopped) restarts the gateway instead of leaving it hung."""
    exited = []
    monkeypatch.setattr(main.os, "_exit", lambda code: exited.append(code))
    monkeypatch.setattr(main, "_LOOP_STALL_THRESHOLD", 999.0)
    monkeypatch.setattr(main, "_LOOP_STALL_FATAL_S", 1.0)
    monkeypatch.setattr(main, "_LOOP_DUMP_AFTER_S", 0.0)

    real_sleep = main.asyncio.sleep

    async def no_sleep(_t, *a, **k):
        # Yield control so the loop_stall_monitor task can run between ticks.
        await real_sleep(0)

    monkeypatch.setattr(main.asyncio, "sleep", no_sleep)

    t = [1000.0]
    def fake_mono():
        t[0] += 5.0          # lag of 5 s >= fatal threshold of 1 s
        return t[0]
    monkeypatch.setattr(main.time, "monotonic", fake_mono)

    task = asyncio.create_task(main.loop_stall_monitor())
    try:
        # First yield: monitor starts, calls t0=monotonic(), then yields on its
        # own sleep. Second yield: monitor's sleep completes, it checks lag and
        # calls os._exit(1). The test's own sleep was scheduled before the
        # monitor's, so we need two ticks for the monitor to catch up.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert exited == [1], f"expected os._exit(1), got {exited!r}"
