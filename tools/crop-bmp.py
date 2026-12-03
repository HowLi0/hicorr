"""Crop a 32-bit BMP, so a screenshot can be read at its own resolution.

`grab-screen.py` can only crop what it blits from the screen; a `PrintWindow`
capture always renders the window from its own top-left into the DC it is given,
so the crop arguments move the wrong thing. Cropping afterwards is the only way
to look at one row of a window that is behind another window.

Usage:
    python tools/crop-bmp.py in.bmp out.bmp x y w h [scale]
"""

import struct
import sys


def read_bmp(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"BM":
        raise SystemExit(f"{path} is not a BMP")
    offset = struct.unpack_from("<I", data, 10)[0]
    width, height = struct.unpack_from("<ii", data, 18)
    bits = struct.unpack_from("<H", data, 28)[0]
    if bits != 32:
        raise SystemExit(f"{path} is {bits}-bit; this tool only handles 32")
    bottom_up = height > 0
    rows = abs(height)
    stride = width * 4
    pixels = []
    for row in range(rows):
        start = offset + row * stride
        pixels.append(data[start:start + stride])
    if bottom_up:
        pixels.reverse()
    return width, rows, pixels


def write_bmp(path, width, height, rows):
    stride = width * 4
    size = stride * height
    with open(path, "wb") as f:
        f.write(b"BM")
        f.write(struct.pack("<IHHI", 14 + 40 + size, 0, 0, 54))
        f.write(struct.pack("<IiiHHIIiiII", 40, width, height, 1, 32, 0, size, 2835, 2835, 0, 0))
        for row in reversed(rows):  # bottom-up, so anything can open it
            f.write(row)


def main(src, dst, x, y, w, h, scale=1):
    width, height, pixels = read_bmp(src)
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = min(w, width - x)
    h = min(h, height - y)

    rows = []
    for row in range(y, y + h):
        line = pixels[row][x * 4:(x + w) * 4]
        if scale > 1:
            # Nearest neighbour, so a 12px label stays readable instead of
            # turning into a grey smear.
            out = bytearray()
            for i in range(w):
                pixel = line[i * 4:i * 4 + 4] * scale
                out += pixel
            line = bytes(out)
            rows.extend([line] * scale)
        else:
            rows.append(line)
    write_bmp(dst, w * scale, h * scale, rows)
    print(f"cropped {w}x{h} at ({x},{y}) x{scale} -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 7:
        raise SystemExit(__doc__)
    args = [int(v) for v in sys.argv[3:7]]
    scale = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    main(sys.argv[1], sys.argv[2], *args, scale=scale)
