# Emergency Stop Word «заткнись» Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Сказать голое «заткнись» (одно аварийное слово, без синонимов) в любой комнате — и отменить все текущие диалоги на всех камерах, с обиженным подтверждением «Поняла. Умолкаю.» из одной комнаты.

**Architecture:** Единая синхронная точка `_emergency_stop(reason) -> bool` на сессии + глобальный оркестратор `_emergency_stop_all(origin, reason)`, который останавливает все зарегистрированные `CameraSession` и шедулит подтверждение ровно на одной (origin, иначе первая активная). Три триггера: (1) транскрипт Whisper — точное «заткнись» после стрипа wake-слов, до follow-up peak-гейта; (2) отдельный всегда-слушающий Vosk стоп-матчер на один токен, кормится в `_vosk_wake_step` (idle и «LLM думает»); (3) barge-in: кормление стоп-матчера во время TTS в мьютед-ветке `_feed_audio`, за флагом `CAMERA_STOP_BARGE` (дефолт off до оффлайн-спайка на дампах).

**Tech Stack:** Python/asyncio, Vosk (`vosk_wake.VoskWakeMatcher`), pytest (`tests/`, hand-built реальные сессии через `CameraSession(CameraConfig(...))` как в `test_camera_client.py`).

**Spec:** Дизайн согласован в беседе 13.12.2026; инициатива в Hindsight `kp-296b4e8a842e405a91e35e4dce25d725`.

## Global Constraints

- Стоп-слово ровно одно: `заткнись`. Синонимы (`молчи`, `хватит`, `стоп`, …) стопом НЕ являются и остаются обычными командами.
- Подтверждение: «Поняла. Умолкаю.` (kind != dobbi) / «Понял. Умолкаю.» (kind == dobbi). Без `?`, без wake-токенов, без стоп-токена — иначе собственное эхо перезапустит диалог/стоп.
- Подтверждение играет только одна комната и только если было что отменять; idle-случай — тихий no-op.
- `_emergency_stop` синхронна (без await): вызывается из-под `_vad_lock`; отмена тасок — только `cancel()`, без ожидания.
- Все новые атрибуты сессии читаются через `getattr`-дефолты: тесты и живой код строят сессии через `__new__` в обход `__init__` (паттерн всего файла).
- ESP32-сателлиты (`main.py`) вне скоупа. Кухонные таймеры не отменяются. Текущий уже загруженный в камеру клип доигрывает (физика `/play_audio`).

## Review Focus

- Стоп во время звучания TTS: следующие предложения и генерация отменены, текущий клип доигрывает, подтверждение встаёт после него (`prev_end` в `_post_and_close`), follow-up окно не открывается.
- Стоп, пока LLM думает: ход отменён, apology/fallback «Простите, я задумалась» не произносится, окно не открывается.
- Одно слово, услышанное двумя комнатами одновременно: кулдаун + occurrence-матчер дают ровно одну отмену и одно подтверждение.
- Подтверждение не перебивает новый диалог: `_stop_gen` перепроверяется после fetch; детектор на время подтверждения заглушён `_stop_suppress_until`.
- Комната без Vosk-модели (openWakeWord): стоп-матчера нет, работает только транскрипт-триггер в открытых окнах.

---

### Task 1: `VoskWakeMatcher.primary_tokens`

**Files:**
- Modify: `vosk_wake.py` (конструктор `__init__`, class defaults, строка `tokens = ...` в `feed`)
- Test: `tests/test_vosk_wake.py`

**Interfaces:**
- Produces: `VoskWakeMatcher(model_path, max_secs=30.0, alt_tokens=..., alt_word=..., primary_tokens=None)`; `primary_tokens=None` → `WAKE_TOKENS` (поведение wake-матчера не меняется); `feed()` возвращает True только на первичных токенах.

- [ ] Тест: фикстура `matcher` + `m.primary_tokens = frozenset({"заткнись"})`, `fake_recognizer(("компьютер", "заткнись"))`: первый `feed(CHUNK)` — False, второй — True.
- [ ] Run: `pytest tests/test_vosk_wake.py -k primary -v` → FAIL (токены не фильтруются).
- [ ] Реализация: class-level `primary_tokens = WAKE_TOKENS`; параметр в `__init__`; в `feed`: `tokens = getattr(self, "primary_tokens", WAKE_TOKENS) | self.alt_tokens`.
- [ ] Run: тот же тест → PASS; весь `test_vosk_wake.py` → PASS.

### Task 2: Ядро отмены — реестр, `_emergency_stop`, `_emergency_stop_all`, подтверждение, ссылки на таски

**Files:**
- Modify: `camera_client.py` (константы у `_WAKE_ACK_PHRASES`; реестр у `_ARB_STATE`; `CameraConfig` поля `stop_confirm: bool = True`, `stop_barge: bool = False` около wake_ack; `__init__`: регистрация в реестре, `_stop_gen/_stop_cooldown_until/_stop_suppress_until/_stop_kind/_confirm_task/_player_task/_utt_task/_stop_feed_lock/_stop_wake=None`; `_end_utterance`: сохранить таску в `_utt_task`; `_call_backend`/`_call_nanobot`: сохранить `_player_task`, guard поколения в legacy fallback; `_nanobot_player_task`: guard поколения перед открытием follow-up и в начале цикла)
- Test: `tests/test_emergency_stop.py` (новый)

**Interfaces:**
- Produces: `_emergency_stop(self, reason: str) -> bool` (был ли активен диалог); `_emergency_stop_all(origin, reason) -> bool` (модульная); `_schedule_stop_confirmation(self)`; `_speak_stop_confirmation(self, gen: int, kind: str)`; `STOP_WORD = "заткнись"`; `_STOP_CONFIRM_PHRASE = "Поняла. Умолкаю."`, `_STOP_CONFIRM_PHRASE_DOBBI = "Понял. Умолкаю."`; `_ALL_CAMERA_SESSIONS` (WeakSet).

- [ ] Тесты: голый стоп в wake-окне без диспатча + фраза произнесена; кулдаун — второй вызов без второго fetch; `stop_confirm=False` — стоп без фразы; подтверждение пропускается при смене поколения/открытом wake; фраза не содержит wake/stop токенов.
- [ ] Run → FAIL (методов нет).
- [ ] Реализация по дизайну: бамп `_stop_gen` + `_wake_ack_gen`, отмена `_player_task`/`_utt_task` (не текущая)/`_play_tasks`, чистка буфера, укорачивание `_speaking_until`/`_tts_playing_until`, сброс `GLOBAL_TTS_UNTIL` только если выставлен этой комнатой, `_back_to_wake()` последним; подтверждение — отдельной таской с перепроверкой поколения до и после fetch.
- [ ] Run → PASS.

### Task 3: Транскрипт-триггер

**Files:**
- Modify: `camera_client.py` `_handle_wake_or_command` (strip раньше; стоп-чек до follow-up peak-гейта и до `_is_wake_word_alone`)
- Test: `tests/test_emergency_stop.py`

**Interfaces:**
- Consumes: `_emergency_stop_all` из Task 2; `_is_stop_command(cmd)` — нормализованное равенство `заткнись`.

- [ ] Тесты: «заткнись» в wake-окне; «компьютер заткнись»; в follow-up окне при низком пике (подтверждение отличает от peak-ignore); «молчи»/«хватит» диспатчатся как команды.
- [ ] Run → FAIL («заткнись» уходит в `_call_nanobot`).
- [ ] Реализация: `cmd` считается до гейта; `if _is_stop_command(cmd): _emergency_stop_all(self, "transcript"); return`.
- [ ] Run → PASS.

### Task 4: Глобальность — стоп на всех камерах

**Files:**
- Modify: `camera_client.py` (реестр WeakSet в `__init__`; `_emergency_stop_all` обходит все сессии, подтверждение — origin, иначе первая активная)
- Test: `tests/test_emergency_stop.py`

**Interfaces:**
- Consumes: Task 2/3. Produces: поведение «заткнись» в одной комнате глушит ход и окно в соседней комнате; подтверждение — только одна фраза, из origin.

- [ ] Тест: две сессии, у второй спящие `player/utt` таски и открытое окно; стоп из первой → вторая остановлена, её таски отменены, фраза только из первой.
- [ ] Run → FAIL (глобального обхода нет).
- [ ] Реализация.
- [ ] Run → PASS.

### Task 5: Стоп-матчер всегда слушает + barge-in за флагом

**Files:**
- Modify: `camera_client.py` (создание `_stop_wake` рядом с `_vosk_wake` в `_init_audio_processing` при том же `wake_vosk_model`, `primary_tokens=frozenset({STOP_WORD})`; `_feed_stop_matcher(pcm16)` + `_stop_energy_ok(matcher)`; вызов из `_vosk_wake_step` после основного feed — стоп побеждает wake в том же чанке; `_feed_audio`: мьютед-ветка при `stop_barge` кормит `_feed_stop_barge` вместо return, wake-expiry блок пропускается; `main.py`: `stop_confirm=room_or_global_bool("CAMERA_STOP_CONFIRM", "true")`, `stop_barge=room_or_global_bool("CAMERA_STOP_BARGE", "false")` в `CameraConfig(...)`)
- Test: `tests/test_emergency_stop.py`

**Interfaces:**
- Consumes: Task 1 (`primary_tokens`), Task 2 (`_emergency_stop_all`).

- [ ] Тесты: fake стоп-матчер фаерит в `_vosk_wake_step` во время «думающего» хода → отмена + подтверждение; idle-фаер → no-op без фразы; `_feed_audio` в мьюте при `stop_barge=False` матчер не кормит (существующий тест мьюта остаётся зелёным), при True — кормит и стопит.
- [ ] Run → FAIL.
- [ ] Реализация. Энерго-гейт — сегментные/оконные пики самого стоп-матчера, бар `_WAKE_MIN_LOUD_CHUNKS`. Подавление на время подтверждения — `_stop_suppress_until` внутри `_feed_stop_matcher`.
- [ ] Run → PASS. Barge-in по умолчанию выключен до спайка на дампах (отдельная задача пользователя/оператора, не этого плана).

### Task 6: Регрессия и документация

- [ ] Run: `pytest tests/test_emergency_stop.py tests/test_vosk_wake.py tests/test_two_wake_words.py -q` → PASS.
- [ ] Run: полный `pytest tests/ -q` → PASS (или честно перечислить упавшее).
- [ ] `AGENTS.md`: короткий абзац про аварийное слово в секции wake/dialogue заметок.
- [ ] Ручная проверка вне тестов: спайк barge-in на живой комнате — отдельная операторская задача, в этот план не входит.

---
