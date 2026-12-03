"""Send keystrokes to a window, so the UI can be exercised without a human.

Used to press Right-Right-F9 on the hicorr window: step two frames, then run the
correlation, then let the caller take a screenshot.

`keybd_event` goes to whatever has focus, and `SetForegroundWindow` is refused
when the caller does not own the foreground. `AttachThreadInput` is what makes
the raise stick: it merges this thread's input queue with the target's, which is
the one way to take the foreground from a background process.
"""

import ctypes
import ctypes.wintypes as wt
import sys
import time

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

VK = {
    # key: (virtual key, is an extended key)
    'right': (0x27, True),
    'left': (0x25, True),
    'home': (0x24, True),
    'up': (0x26, True),
    'down': (0x28, True),
    'f9': (0x78, False),
    'f5': (0x74, False),
    'ctrl': (0x11, False),
    'shift': (0x10, False),
    'p': (0x50, False),
    'c': (0x43, False),
    'n': (0x4E, False),
    'o': (0x4F, False),
    's': (0x53, False),
    'e': (0x45, False),
    'i': (0x49, False),
    'l': (0x4C, False),
    'r': (0x52, False),
    'a': (0x41, False),
    'esc': (0x1B, False),
    '0': (0x30, False),
    '1': (0x31, False),
    '2': (0x32, False),
    '3': (0x33, False),
    'tab': (0x09, False),
    'enter': (0x0D, False),
}
EXTENDED = 0x0001
KEYUP = 0x0002


def find_window(substring):
    found = []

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
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def raise_window(hwnd):
    foreground = user32.GetForegroundWindow()
    ours = kernel32.GetCurrentThreadId()
    theirs = user32.GetWindowThreadProcessId(foreground, None)
    attached = False
    if theirs and theirs != ours:
        attached = bool(user32.AttachThreadInput(ours, theirs, True))
    user32.ShowWindow(hwnd, 5)  # SW_SHOW: a no-op on a maximised window.
    # SW_RESTORE would un-maximise it, which changes the layout the screenshot
    # is meant to be checking.
    user32.SetForegroundWindow(hwnd)
    user32.SetFocus(hwnd)
    if attached:
        user32.AttachThreadInput(ours, theirs, False)
    time.sleep(0.3)


def press(key):
    """Press and release one key.

    The scan code and the extended-key flag are not optional: a web view
    synthesises its input from the scan code, and an arrow key sent without
    `KEYEVENTF_EXTENDEDKEY` arrives as a keypad key. An arrow sent without a
    scan code arrives as a key that never goes up, and Windows' auto-repeat then
    walks the frame index to the end of the sequence while the test sleeps.
    """
    code, extended = VK[key]
    scan = user32.MapVirtualKeyW(code, 0)
    flags = EXTENDED if extended else 0
    user32.keybd_event(code, scan, flags, 0)
    time.sleep(0.05)
    user32.keybd_event(code, scan, flags | KEYUP, 0)
    time.sleep(0.30)


def chord(modifier, key):
    """Hold `modifier`, tap `key`, release.

    The modifier has to stay down across the second key, or the window sees two
    unrelated keystrokes and `Ctrl+P` arrives as a bare `p`.
    """
    code, extended = VK[modifier]
    scan = user32.MapVirtualKeyW(code, 0)
    flags = EXTENDED if extended else 0
    user32.keybd_event(code, scan, flags, 0)
    time.sleep(0.05)
    press(key)
    user32.keybd_event(code, scan, flags | KEYUP, 0)
    time.sleep(0.10)


if __name__ == '__main__':
    title = sys.argv[1]
    keys = sys.argv[2:]
    hwnd = find_window(title)
    if not hwnd:
        raise SystemExit(f'no visible window containing {title!r}')
    raise_window(hwnd)
    for key in keys:
        if '-' in key:
            modifier, rest = key.split('-', 1)
            chord(modifier, rest)
        else:
            press(key)
    print(f'sent {keys} to {title!r}')
