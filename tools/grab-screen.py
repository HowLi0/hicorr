"""Grab the desktop with GDI, so the UI can be looked at instead of guessed at.

The .NET capture route is blocked in this environment (`Add-Type` and
`Reflection.Assembly` are both refused), so this is the Win32 one: `BitBlt` the
screen into a compatible bitmap, then `GetDIBits` it into a plain BGRA buffer and
write a BMP -- no image library, no code generation.

Usage:
    python tools/grab-screen.py out.bmp                    # whole screen
    python tools/grab-screen.py out.bmp hicorr             # a window by title
    python tools/grab-screen.py out.bmp hicorr 0 0 900 600 # a window, cropped

The crop is in physical pixels relative to the window's client area. Note that
`GetClientRect` excludes the native title bar, so a capture of the whole window
starts at the menu bar -- which is why an early capture of this application
appeared to be missing its menu bar when it was in fact there.
"""

import ctypes
import ctypes.wintypes as wt
import struct
import sys
import time

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
user32.SetProcessDPIAware()

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


def find_window(substring):
    match = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if substring.lower() in buf.value.lower():
            match.append((hwnd, buf.value))
            return False
        return True

    user32.EnumWindows(visit, 0)
    return match[0] if match else (None, None)


def capture(hwnd, out_path, crop=None):
    """Capture the screen, or a window, into a BMP.

    For a window this asks `PrintWindow` first: it renders the window into a DC
    of our own, so the result does not depend on what is in front of it. Screen
    blitting is only the fallback, and it is also what made an early capture of
    this application appear to be missing its menu bar -- `GetDC(hwnd)` returns a
    *client-area* DC, and blitting from it at screen coordinates offsets the
    image by the window's own position.
    """
    flags = 0
    if hwnd:
        rect = wt.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        x, y = rect.left, rect.top
        width, height = rect.right - rect.left, rect.bottom - rect.top
    else:
        x = y = 0
        width = user32.GetSystemMetrics(0)
        height = user32.GetSystemMetrics(1)

    if crop:
        cx, cy, cw, ch = crop
        x, y, width, height = x + cx, y + cy, cw, ch

    if width <= 0 or height <= 0:
        raise SystemExit("nothing to capture")

    src = user32.GetDC(0)
    mem = gdi32.CreateCompatibleDC(src)
    bmp = gdi32.CreateCompatibleBitmap(src, width, height)
    gdi32.SelectObject(mem, bmp)

    drawn = False
    if hwnd:
        # PW_RENDERFULLCONTENT is what makes this work for a window whose client
        # area is a WebView2 child: without it the print comes back empty.
        drawn = bool(user32.PrintWindow(hwnd, mem, 0x00000002))
    if not drawn:
        gdi32.BitBlt(mem, 0, 0, width, height, src, x, y, SRCCOPY)

    header = BITMAPINFOHEADER()
    header.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    header.biWidth = width
    header.biHeight = -height  # top-down
    header.biPlanes = 1
    header.biBitCount = 32
    header.biCompression = 0

    size = width * height * 4
    pixels = ctypes.create_string_buffer(size)
    gdi32.GetDIBits(mem, bmp, 0, height, pixels, ctypes.byref(header), DIB_RGB_COLORS)

    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mem)
    user32.ReleaseDC(0, src)

    # BMP with a bottom-up positive height, so anything can open it.
    with open(out_path, "wb") as f:
        f.write(b"BM")
        f.write(struct.pack("<IHHI", 14 + 40 + size, 0, 0, 54))
        f.write(struct.pack("<IiiHHIIiiII", 40, width, height, 1, 32, 0, size, 2835, 2835, 0, 0))
        rows = [pixels.raw[i * width * 4:(i + 1) * width * 4] for i in range(height)]
        for row in reversed(rows):
            f.write(row)
    return width, height


if __name__ == "__main__":
    out = sys.argv[1]
    title = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    crop = tuple(int(v) for v in sys.argv[3:7]) if len(sys.argv) >= 7 else None
    hwnd, name = find_window(title) if title else (None, None)
    if title and not hwnd:
        raise SystemExit(f"no visible window containing {title!r}")
    w, h = capture(hwnd, out, crop)
    print(f"captured {name or 'screen'} -> {out} ({w}x{h})")
