"""RTP transport for the ARI external-media bridge.

Proven live on 23.12.2026: Asterisk sends slin16 RTP to the gateway's UDP
port once the call channel and the external-media channel are added to the
bridge ONE AT A TIME. This module keeps the packet handling pure so the
socket code stays thin.
"""

import ari_media


def test_parse_rtp_strips_the_header():
    header = bytes([0x80, 11]) + b"\x00\x01" + b"\x00\x00\x00\x02" + b"\xde\xad\xbe\xef"
    payload = b"\x01\x02" * 160
    assert ari_media.parse_rtp(header + payload) == payload


def test_parse_rtp_handles_csrc_list():
    # V=2, P=0, X=0, CC=2 -> two extra 4-byte CSRC words before the payload.
    header = bytes([0x82, 11]) + b"\x00\x01" + b"\x00\x00\x00\x02" + b"\xde\xad\xbe\xef"
    csrc = b"\x11\x11\x11\x11\x22\x22\x22\x22"
    assert ari_media.parse_rtp(header + csrc + b"abc") == b"abc"


def test_parse_rtp_ignores_short_packets():
    assert ari_media.parse_rtp(b"\x80") == b""


def test_build_rtp_round_trips():
    packet = ari_media.build_rtp(b"pcm", seq=7, timestamp=1234, ssrc=99)
    assert ari_media.parse_rtp(packet) == b"pcm"
    assert packet[0] == 0x80
    assert int.from_bytes(packet[2:4], "big") == 7
