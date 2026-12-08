#!/usr/bin/env python3
"""Losslessly remux the Seed 4 browser replay MP4 to 1.5x speed (muted).

Preserves the H.264 mdat payload byte-for-byte, drops the audio track for clean
stage voiceover, and scales Track 1 mdhd timescale by 1.5x (15360 -> 23040)
while updating mvhd/tkhd/elst durations cleanly.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SRC = Path(
    r"C:\Users\24138\.gemini\antigravity\brain\61159ffe-e35f-43ec-b433-9b6f4e9ac3f0\.user_uploaded\media_1796701833675_60c9164f.mp4"
)
DEFAULT_DST = ROOT / "output" / "evaluation" / "seed4_demo_1.5x.mp4"


def iter_boxes(buf: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    pos = start
    while pos + 8 <= end:
        size, btype = struct.unpack(">I4s", buf[pos : pos + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        yield btype, buf[pos + hdr : pos + size], pos, size
        pos += size


def pack_box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def is_video_trak(trak_payload: bytes) -> bool:
    for btype, payload, _, _ in iter_boxes(trak_payload):
        if btype == b"mdia":
            for sbtype, spayload, _, _ in iter_boxes(payload):
                if sbtype == b"hdlr" and spayload[8:12] == b"vide":
                    return True
    return False


def patch_mvhd(payload: bytes, speed: float) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    if ver == 0:
        dur = struct.unpack(">I", buf[16:20])[0]
        new_dur = int(round(dur / speed))
        buf[16:20] = struct.pack(">I", new_dur)
    else:
        dur = struct.unpack(">Q", buf[24:32])[0]
        new_dur = int(round(dur / speed))
        buf[24:32] = struct.pack(">Q", new_dur)
    return bytes(buf)


def patch_tkhd(payload: bytes, speed: float) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    if ver == 0:
        dur = struct.unpack(">I", buf[20:24])[0]
        buf[20:24] = struct.pack(">I", int(round(dur / speed)))
    else:
        dur = struct.unpack(">Q", buf[28:36])[0]
        buf[28:36] = struct.pack(">Q", int(round(dur / speed)))
    return bytes(buf)


def patch_elst(payload: bytes, speed: float) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    cnt = struct.unpack(">I", buf[4:8])[0]
    off = 8
    for _ in range(cnt):
        if ver == 0:
            sd = struct.unpack(">I", buf[off : off + 4])[0]
            buf[off : off + 4] = struct.pack(">I", int(round(sd / speed)))
            off += 12
        else:
            sd = struct.unpack(">Q", buf[off : off + 8])[0]
            buf[off : off + 8] = struct.pack(">Q", int(round(sd / speed)))
            off += 20
    return bytes(buf)


def patch_edts(payload: bytes, speed: float) -> bytes:
    out = bytearray()
    for btype, child, _, _ in iter_boxes(payload):
        if btype == b"elst":
            out.extend(pack_box(btype, patch_elst(child, speed)))
        else:
            out.extend(pack_box(btype, child))
    return bytes(out)


def patch_mdhd(payload: bytes, speed: float) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    if ver == 0:
        ts = struct.unpack(">I", buf[12:16])[0]
        new_ts = int(round(ts * speed))
        buf[12:16] = struct.pack(">I", new_ts)
    else:
        ts = struct.unpack(">I", buf[20:24])[0]
        new_ts = int(round(ts * speed))
        buf[20:24] = struct.pack(">I", new_ts)
    return bytes(buf)


def patch_mdia(payload: bytes, speed: float) -> bytes:
    out = bytearray()
    for btype, child, _, _ in iter_boxes(payload):
        if btype == b"mdhd":
            out.extend(pack_box(btype, patch_mdhd(child, speed)))
        else:
            out.extend(pack_box(btype, child))
    return bytes(out)


def patch_trak(payload: bytes, speed: float) -> bytes:
    out = bytearray()
    for btype, child, _, _ in iter_boxes(payload):
        if btype == b"tkhd":
            out.extend(pack_box(btype, patch_tkhd(child, speed)))
        elif btype == b"edts":
            out.extend(pack_box(btype, patch_edts(child, speed)))
        elif btype == b"mdia":
            out.extend(pack_box(btype, patch_mdia(child, speed)))
        else:
            out.extend(pack_box(btype, child))
    return bytes(out)


def patch_moov(payload: bytes, speed: float) -> bytes:
    out = bytearray()
    for btype, child, _, _ in iter_boxes(payload):
        if btype == b"mvhd":
            out.extend(pack_box(btype, patch_mvhd(child, speed)))
        elif btype == b"trak":
            if is_video_trak(child):
                out.extend(pack_box(btype, patch_trak(child, speed)))
            # Drop audio track so the demo is cleanly muted for live voiceover.
        else:
            out.extend(pack_box(btype, child))
    return bytes(out)


def remux_speed(src: Path, dst: Path, speed: float = 1.5) -> Path:
    data = src.read_bytes()
    top = list(iter_boxes(data))
    box_order = [b for b, _, _, _ in top]
    if b"mdat" not in box_order or box_order[-1] != b"moov":
        raise RuntimeError(f"Expected mdat before trailing moov to keep stco offsets intact, got {box_order}")

    out = bytearray()
    for btype, payload, pos, size in top:
        if btype == b"moov":
            out.extend(pack_box(b"moov", patch_moov(payload, speed)))
        else:
            out.extend(data[pos : pos + size])

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(bytes(out))
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--speed", type=float, default=1.5)
    args = parser.parse_args()
    out = remux_speed(args.src, args.dst, args.speed)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
