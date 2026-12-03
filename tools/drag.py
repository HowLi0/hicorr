"""Drag the mouse between two screen points, so a resize handle can be tested.

`keybd_event` is not enough for this: the bottom dock's height is set by a
pointer drag, and there is no keyboard route to it. `mouse_event` is the Win32
call that generates the WM_MOUSEMOVE / button messages Chromium turns back into
pointer events, so a real drag and this one are the same thing to the page.

Intermediate positions are sent rather than one jump, because a drag with no
`pointermove` between down and up is a click.

Usage:
    python tools/drag.py x1 y1 x2 y2 [steps]
"""

import ctypes
import sys
import time

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()

LEFTDOWN = 0x0002
LEFTUP = 0x0004


def drag(x1, y1, x2, y2, steps=12):
    user32.SetCursorPos(x1, y1)
    time.sleep(0.08)
    user32.mouse_event(LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.08)
    for i in range(1, steps + 1):
        user32.SetCursorPos(
            round(x1 + (x2 - x1) * i / steps),
            round(y1 + (y2 - y1) * i / steps),
        )
        time.sleep(0.03)
    user32.mouse_event(LEFTUP, 0, 0, 0, 0)
    time.sleep(0.12)


if __name__ == '__main__':
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    args = [int(a) for a in sys.argv[1:5]]
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    drag(*args, steps=steps)
    print(f'dragged {tuple(args)} in {steps} steps')
