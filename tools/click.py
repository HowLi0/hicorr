"""Click at a screen point, so a menu or a button can be reached from a script.

Same Win32 route as `drag.py`: `SetCursorPos` plus `mouse_event`, which the web
view turns back into pointer events.

Usage:
    python tools/click.py x y
"""

import ctypes
import sys
import time

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()

LEFTDOWN = 0x0002
LEFTUP = 0x0004


def click(x, y):
    user32.SetCursorPos(x, y)
    time.sleep(0.12)
    user32.mouse_event(LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.06)
    user32.mouse_event(LEFTUP, 0, 0, 0, 0)
    time.sleep(0.25)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    click(int(sys.argv[1]), int(sys.argv[2]))
    print(f'clicked ({sys.argv[1]}, {sys.argv[2]})')
