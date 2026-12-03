"""Write a small synthetic speckle sequence, so the front end can be exercised
against real files instead of being looked at in an empty state.

Grayscale 8-bit PNG, no image library: a zlib stream of filter-0 rows. The
pattern is a sum of Gaussian blobs that shifts by a known sub-pixel amount each
frame, which is what a DIC sequence looks like and what makes the viewport's
zoom-to-1:1 worth testing.

Usage: python tools/make-speckle-sequence.py target/speckle
"""

import math
import os
import random
import struct
import sys
import zlib

WIDTH, HEIGHT, FRAMES = 640, 480, 12
BLOBS = 900


def png_gray(path, width, height, rows):
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    raw = b"".join(b"\x00" + row for row in rows)
    out = b"\x89PNG\r\n\x1a\n"
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
    out += chunk(b"IDAT", zlib.compress(raw, 6))
    out += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(out)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(20261125)

    blobs = [(rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT),
              rng.uniform(2.2, 4.6), rng.uniform(90, 255)) for _ in range(BLOBS)]

    for frame in range(FRAMES):
        dx = 0.42 * frame
        dy = -0.19 * frame

        # Only touch the pixels near a blob: a full 640x480 x 900 loop is 276M
        # evaluations per frame, and the blobs cover a small part of it.
        acc = [[0.0] * WIDTH for _ in range(HEIGHT)]
        for bx, by, sigma, amp in blobs:
            cx, cy = bx + dx, by + dy
            reach = int(sigma * 3) + 1
            x0, x1 = max(0, int(cx) - reach), min(WIDTH, int(cx) + reach + 1)
            y0, y1 = max(0, int(cy) - reach), min(HEIGHT, int(cy) + reach + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            two_sigma_sq = 2.0 * sigma * sigma
            for y in range(y0, y1):
                ddy = y + 0.5 - cy
                row = acc[y]
                for x in range(x0, x1):
                    ddx = x + 0.5 - cx
                    row[x] += amp * math.exp(-(ddx * ddx + ddy * ddy) / two_sigma_sq)

        rows = []
        for y in range(HEIGHT):
            rows.append(bytes(min(255, int(v + 8)) for v in acc[y]))

        png_gray(os.path.join(out_dir, f"frame_{frame:06d}.png"), WIDTH, HEIGHT, rows)
        print(f"frame_{frame:06d}.png  shift ({dx:.2f}, {dy:.2f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "target/speckle")
