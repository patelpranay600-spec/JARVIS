import asyncio
import ctypes
import os
import subprocess
import time
from fastmcp import FastMCP
import pyautogui
import pygetwindow as gw
import pyperclip
import uiautomation as auto

mcp = FastMCP("Jarvis-Desktop")

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.06
MAX_OUTPUT_CHARS = 3000

_APP_ALIASES = {
    "notepad": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "explorer": "explorer",
    "file explorer": "explorer",
    "cmd": "cmd",
    "terminal": "wt",
    "powershell": "powershell",
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "brave": "brave",
    "vscode": "code",
    "vs code": "code",
    "code": "code",
    "settings": "ms-settings:",
    "task manager": "taskmgr",
}

_KEY_ALIASES = {
    "control": "ctrl",
    "windows": "win",
    "winleft": "win",
    "command": "win",
    "return": "enter",
    "escape": "esc",
    "delete": "del",
    "pageup": "pgup",
    "pagedown": "pgdn",
}

_TERMINAL_TITLES = ("powershell", "windows terminal", "command prompt", "cmd.exe")


def _cap(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + "\n\n...[TRUNCATED]"
    return text


def _active_window_title() -> str:
    try:
        win = gw.getActiveWindow()
        return (win.title or "").strip() if win else "None"
    except Exception:
        return "None"


def _force_focus_hwnd(hwnd: int) -> bool:
    """Bring a window to foreground via Win32 thread attachment (no Alt-key menu side effects)."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    else:
        user32.ShowWindow(hwnd, 5)  # SW_SHOW

    fg_hwnd = user32.GetForegroundWindow()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)
    cur_tid = kernel32.GetCurrentThreadId()

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid:
            attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))

        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        if attached_target:
            user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)

    time.sleep(0.15)
    return user32.GetForegroundWindow() == hwnd


def _bring_to_front(title_hint: str, retries: int = 16) -> tuple[bool, str]:
    """Find a matching non-terminal window (unless terminal requested) and verify focus."""
    needle = title_hint.strip().lower()
    want_terminal = any(t in needle for t in ("powershell", "terminal", "cmd"))

    for _ in range(retries):
        for win in gw.getAllWindows():
            title = (win.title or "").strip()
            low = title.lower()
            if not title or needle not in low:
                continue
            if not want_terminal and any(t in low for t in _TERMINAL_TITLES):
                continue
            try:
                focused = _force_focus_hwnd(win._hWnd)
                if focused or needle in _active_window_title().lower():
                    return True, _active_window_title()
            except Exception:
                continue
        time.sleep(0.25)

    return False, _active_window_title()


def _scan_ui_sync(max_items: int = 35) -> str:
    width, height = pyautogui.size()
    mx, my = pyautogui.position()
    active_title = _active_window_title()
    open_titles = [t.strip() for t in gw.getAllTitles() if t.strip()][:12]
    controls: list[str] = []

    with auto.UIAutomationInitializerInThread():
        root = auto.GetForegroundControl()
        if root:
            stack = [(root, 0)]
            visited = 0
            while stack and len(controls) < max_items and visited < 350:
                ctrl, depth = stack.pop()
                visited += 1
                try:
                    name = (ctrl.Name or "").strip()
                    ctype = ctrl.ControlTypeName.replace("Control", "")
                    rect = ctrl.BoundingRectangle
                    if (
                        name
                        and rect
                        and rect.width() > 0
                        and rect.height() > 0
                        and ctype in {"Button", "Edit", "Hyperlink", "MenuItem", "TabItem", "CheckBox", "ComboBox", "ListItem"}
                    ):
                        cx = (rect.left + rect.right) // 2
                        cy = (rect.top + rect.bottom) // 2
                        if 0 <= cx <= width and 0 <= cy <= height:
                            controls.append(f'[{ctype}] "{name[:45]}" -> ({cx}, {cy})')
                    if depth < 7:
                        for child in reversed(ctrl.GetChildren()):
                            stack.append((child, depth + 1))
                except Exception:
                    continue

    lines = [
        f"Screen: {width}x{height} | Mouse: ({mx}, {my})",
        f"Active Window: {active_title}",
        f"Open Windows: {', '.join(open_titles) if open_titles else 'None'}",
        "Clickable UI Elements (center coordinates):",
    ]
    lines.extend(controls if controls else ["(No standard UIA controls exposed)"])
    return _cap("\n".join(lines))


def _click_label_sync(label: str, double_click: bool = False) -> str:
    target = label.strip().lower()
    with auto.UIAutomationInitializerInThread():
        root = auto.GetForegroundControl()
        if not root:
            return "FAILED: No active foreground window found."

        stack = [(root, 0)]
        visited = 0
        best_match = None
        while stack and visited < 450:
            ctrl, depth = stack.pop()
            visited += 1
            try:
                name = (ctrl.Name or "").strip()
                rect = ctrl.BoundingRectangle
                if name and rect and rect.width() > 0 and rect.height() > 0:
                    low = name.lower()
                    if low == target or target in low:
                        cx = (rect.left + rect.right) // 2
                        cy = (rect.top + rect.bottom) // 2
                        best_match = (name, cx, cy)
                        if low == target:
                            break
                if depth < 8:
                    for child in reversed(ctrl.GetChildren()):
                        stack.append((child, depth + 1))
            except Exception:
                continue

    if not best_match:
        return f"FAILED: No visible UI control matching '{label}' in '{_active_window_title()}'."

    matched_name, cx, cy = best_match
    pyautogui.moveTo(cx, cy, duration=0.2)
    if double_click:
        pyautogui.doubleClick(cx, cy)
    else:
        pyautogui.click(cx, cy)
    time.sleep(0.25)
    return f"SUCCESS: Clicked '{matched_name}' at ({cx}, {cy}). Active window: '{_active_window_title()}'."


@mcp.tool()
async def desktop_screen_state(max_elements: int = 35) -> str:
    """[TIER 0] Read screen resolution, cursor position, active/open windows, and (x, y) coordinates of visible buttons and inputs."""
    return await asyncio.to_thread(_scan_ui_sync, max(5, min(max_elements, 50)))


@mcp.tool()
def desktop_focus_window(title_query: str) -> str:
    """[TIER 0] Bring an open desktop window to the foreground by partial title (e.g., 'Chrome', 'Notepad', 'Visual Studio Code')."""
    ok, active = _bring_to_front(title_query, retries=4)
    if ok:
        return f"SUCCESS: Focused window '{active}'."
    open_titles = [t.strip() for t in gw.getAllTitles() if t.strip()][:10]
    return f"FAILED: Could not focus '{title_query}'. Active window is '{active}'. Open windows: {open_titles}"


@mcp.tool()
def desktop_open_app(app_or_url: str) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Open a desktop app ('chrome', 'notepad', 'vscode') or a direct URL ('https://github.com') and focus it."""
    raw = app_or_url.strip()
    low = raw.lower()
    target = _APP_ALIASES.get(low, raw)
    focus_hint = "chrome" if low.startswith(("http://", "https://")) else raw

    try:
        os.startfile(target)
        ok, active = _bring_to_front(focus_hint, retries=16)
        time.sleep(0.8)  # Allow Chrome/app UI thread to become ready for keyboard input
        active = _active_window_title()
        if ok or focus_hint.lower() in active.lower():
            return f"SUCCESS: '{raw}' opened and focused. Active window: '{active}'."
        return f"WARNING: Launched '{raw}', but active window is still '{active}'. Call desktop_focus_window before typing."
    except OSError:
        pass

    pyautogui.press("win")
    time.sleep(0.4)
    pyautogui.write(raw, interval=0.02)
    time.sleep(0.45)
    pyautogui.press("enter")
    ok, active = _bring_to_front(focus_hint, retries=16)
    time.sleep(0.6)
    return f"{'SUCCESS' if ok else 'WARNING'}: Launched '{raw}' via Start Menu. Active window: '{_active_window_title()}'."


@mcp.tool()
def desktop_mouse(
    action: str,
    x: int | None = None,
    y: int | None = None,
    button: str = "left",
    scroll_amount: int = 0,
) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Control mouse: action in ('move', 'click', 'double_click', 'right_click', 'drag', 'scroll')."""
    act = action.strip().lower()
    if act == "move" and x is not None and y is not None:
        pyautogui.moveTo(x, y, duration=0.2)
        return f"SUCCESS: Moved cursor to ({x}, {y}). Active window: '{_active_window_title()}'."
    if act == "click":
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.2)
        pyautogui.click(x=x, y=y, button=button)
        return f"SUCCESS: Clicked {button} at {pyautogui.position()}. Active window: '{_active_window_title()}'."
    if act == "double_click":
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.2)
        pyautogui.doubleClick(x=x, y=y, button=button)
        return f"SUCCESS: Double-clicked at {pyautogui.position()}. Active window: '{_active_window_title()}'."
    if act == "right_click":
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.2)
        pyautogui.rightClick(x=x, y=y)
        return f"SUCCESS: Right-clicked at {pyautogui.position()}. Active window: '{_active_window_title()}'."
    if act == "drag" and x is not None and y is not None:
        pyautogui.dragTo(x, y, duration=0.35, button=button)
        return f"SUCCESS: Dragged to ({x}, {y}). Active window: '{_active_window_title()}'."
    if act == "scroll":
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.15)
        pyautogui.scroll(scroll_amount or -500)
        return f"SUCCESS: Scrolled {scroll_amount or -500}. Active window: '{_active_window_title()}'."
    return f"FAILED: Invalid mouse action '{action}' or missing (x, y)."


@mcp.tool()
async def desktop_click_label(label: str, double_click: bool = False) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Find a visible button, tab, link, or input by label, move there, and click it."""
    return await asyncio.to_thread(_click_label_sync, label, double_click)


@mcp.tool()
def desktop_type(
    text: str,
    press_enter: bool = False,
    clear_first: bool = False,
    window_title: str = "",
) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Type text into the active window (or specify window_title to focus it first)."""
    if window_title.strip():
        ok, active = _bring_to_front(window_title, retries=6)
        if not ok:
            return f"FAILED: Target window '{window_title}' is not focused (active: '{active}'). Did not type."

    before_title = _active_window_title()
    if clear_first:
        pyautogui.hotkey("ctrl", "a", interval=0.06)
        time.sleep(0.08)
        pyautogui.press("backspace")
        time.sleep(0.08)

    # Direct keystrokes for single-line ASCII avoids Windows clipboard race conditions
    if text.isascii() and "\n" not in text and len(text) <= 200:
        pyautogui.write(text, interval=0.02)
    else:
        pyperclip.copy(text)
        time.sleep(0.12)
        pyautogui.hotkey("ctrl", "v", interval=0.06)

    if press_enter:
        time.sleep(0.1)
        pyautogui.press("enter")
        time.sleep(0.8)  # Give browser/app time to update title after Enter

    after_title = _active_window_title()
    return (
        f"SUCCESS: Typed {len(text)} chars{' and pressed Enter' if press_enter else ''}. "
        f"Window before: '{before_title}' -> Window after: '{after_title}'."
    )


@mcp.tool()
def desktop_hotkey(keys: list[str], window_title: str = "") -> str:
    """[TIER 1 - REQUIRES APPROVAL] Press a key or shortcut (e.g. ['ctrl', 'l'], ['alt', 'tab']), optionally focusing window_title first."""
    if window_title.strip():
        ok, active = _bring_to_front(window_title, retries=6)
        if not ok:
            return f"FAILED: Target window '{window_title}' is not focused (active: '{active}'). Hotkey skipped."

    normalized = [_KEY_ALIASES.get(k.strip().lower(), k.strip().lower()) for k in keys if k.strip()]
    if not normalized:
        return "FAILED: No keys provided."

    if len(normalized) == 1:
        pyautogui.press(normalized[0])
    else:
        pyautogui.hotkey(*normalized, interval=0.06)

    time.sleep(0.15)
    return f"SUCCESS: Pressed {' + '.join(normalized)} in active window '{_active_window_title()}'."


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8011)