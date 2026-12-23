"""RTP helpers for the ARI external-media bridge.

Live findings (23.12.2026, Asterisk 20.21):
* externalMedia with encapsulation=rtp / transport=udp / format=slin16 is
  the supported combination (encapsulation=none answers 501);
* the call channel and the external-media channel must be added to the
  bridge ONE AT A TIME -- one request with two `channel` params added only
  one of them, and no audio flowed;
* once bridged, Asterisk streams RTP to the gateway's UDP port and accepts
  RTP back on the same socket.
"""
import struct

PAYLOAD_TYPE_L16 = 11  # static RTP payload type for L16 (slin16)


def parse_rtp(packet: bytes) -> bytes:
    """RTP payload of one packet, or b"" for a malformed/too-short one."""
    if len(packet) < 12 or (packet[0] >> 6) != 2:
        return b""
    csrc_count = packet[0] & 0x0F
    offset = 12 + 4 * csrc_count
    if packet[0] & 0x10:  # header extension
        if len(packet) < offset + 4:
            return b""
        ext_words = int.from_bytes(packet[offset + 2:offset + 4], "big")
        offset += 4 + 4 * ext_words
    if len(packet) < offset:
        return b""
    return packet[offset:]


def build_rtp(payload: bytes, seq: int, timestamp: int, ssrc: int,
              payload_type: int = PAYLOAD_TYPE_L16) -> bytes:
    """One RTP packet with the 12-byte header Asterisk expects back."""
    header = struct.pack(
        "!BBHII",
        0x80,  # version 2, no padding/extension/CSRC
        payload_type,
        seq & 0xFFFF,
        timestamp & 0xFFFFFFFF,
        ssrc & 0xFFFFFFFF,
    )
    return header + payload
