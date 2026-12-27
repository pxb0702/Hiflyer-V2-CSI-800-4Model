"""
Local Windows WeChat Desktop (Weixin 4.x / Qt + MMUI) sender for highflyer_v2.

Uses strictly documented Windows APIs (zero process injection / zero memory hooks):
  1. PrintWindow(PW_RENDERFULLCONTENT) captures the WeChat window without scraping private files.
  2. Built-in Windows WinRT OCR (zh-Hans-CN) verifies the active chat header EXACTLY matches
     the target contact name before pasting or clicking Send.
  3. Clipboard (CF_UNICODETEXT) + SendInput pastes UTF-8 text and clicks the OCR-located "发送" button.
  4. Saves/restores the user's previous clipboard text.

Requires an active, unlocked Windows desktop session with WeChat logged in.
"""

import ctypes
from ctypes import wintypes
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_DESKTOP_LOCK = threading.Lock()

# Win32 constants
SW_RESTORE = 9
PW_RENDERFULLCONTENT = 2
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_KEYUP = 0x0002

VK_CONTROL = 0x11
VK_RETURN = 0x0D
VK_BACK = 0x08
VK_A = 0x41
VK_F = 0x46
VK_V = 0x56

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def _set_dpi_aware() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _configure_win32() -> None:
    k32 = ctypes.windll.kernel32
    u32 = ctypes.windll.user32
    g32 = ctypes.windll.gdi32
    k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    k32.GlobalAlloc.restype = wintypes.HGLOBAL
    k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    k32.GlobalLock.restype = ctypes.c_void_p
    k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    k32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    u32.OpenClipboard.argtypes = [wintypes.HWND]
    u32.OpenClipboard.restype = wintypes.BOOL
    u32.GetClipboardData.argtypes = [wintypes.UINT]
    u32.GetClipboardData.restype = wintypes.HANDLE
    u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    u32.SetClipboardData.restype = wintypes.HANDLE
    u32.CloseClipboard.argtypes = []
    u32.EmptyClipboard.argtypes = []
    u32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    u32.SendInput.restype = wintypes.UINT
    u32.GetWindowDC.argtypes = [wintypes.HWND]
    u32.GetWindowDC.restype = wintypes.HDC
    u32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    u32.PrintWindow.restype = wintypes.BOOL
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u32.FindWindowW.restype = wintypes.HWND
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.ShowWindow.restype = wintypes.BOOL
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.SetForegroundWindow.argtypes = [wintypes.HWND]
    u32.SetForegroundWindow.restype = wintypes.BOOL
    u32.BringWindowToTop.argtypes = [wintypes.HWND]
    u32.BringWindowToTop.restype = wintypes.BOOL
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    u32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    u32.AttachThreadInput.restype = wintypes.BOOL
    u32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    u32.SetCursorPos.restype = wintypes.BOOL
    g32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
    ]
    g32.GetDIBits.restype = ctypes.c_int
    g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    g32.SelectObject.restype = wintypes.HGDIOBJ
    g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    g32.DeleteDC.argtypes = [wintypes.HDC]
    u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    g32.CreateCompatibleDC.restype = wintypes.HDC
    g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP


def _get_clipboard_text() -> Optional[str]:
    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    for _ in range(5):
        if u32.OpenClipboard(None):
            try:
                h = u32.GetClipboardData(CF_UNICODETEXT)
                if not h:
                    return None
                ptr = k32.GlobalLock(h)
                if not ptr:
                    return None
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    k32.GlobalUnlock(h)
            finally:
                u32.CloseClipboard()
        time.sleep(0.05)
    return None


def _set_clipboard_text(text: str) -> bool:
    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    encoded = (text + "\0").encode("utf-16-le")
    for _ in range(5):
        if u32.OpenClipboard(None):
            try:
                u32.EmptyClipboard()
                hmem = k32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
                if not hmem:
                    return False
                ptr = k32.GlobalLock(hmem)
                if not ptr:
                    k32.GlobalFree(hmem)
                    return False
                ctypes.memmove(ptr, encoded, len(encoded))
                k32.GlobalUnlock(hmem)
                if not u32.SetClipboardData(CF_UNICODETEXT, hmem):
                    k32.GlobalFree(hmem)
                    return False
                return True
            finally:
                u32.CloseClipboard()
        time.sleep(0.05)
    return False


def _send_key_combo(vks: List[int]) -> None:
    u32 = ctypes.windll.user32
    inputs = []
    for vk in vks:
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
        inputs.append(inp)
    for vk in reversed(vks):
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)
        inputs.append(inp)
    arr = (INPUT * len(inputs))(*inputs)
    u32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def _click_screen_px(x: int, y: int) -> None:
    u32 = ctypes.windll.user32
    u32.SetCursorPos(int(x), int(y))
    time.sleep(0.06)
    dn = INPUT(type=INPUT_MOUSE)
    dn.u.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTDOWN, time=0, dwExtraInfo=0)
    up = INPUT(type=INPUT_MOUSE)
    up.u.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP, time=0, dwExtraInfo=0)
    arr = (INPUT * 2)(dn, up)
    u32.SendInput(2, arr, ctypes.sizeof(INPUT))


def find_wechat_window() -> Tuple[int, Tuple[int, int, int, int]]:
    u32 = ctypes.windll.user32
    hwnd = u32.FindWindowW("Qt51514QWindowIcon", "微信")
    if not hwnd:
        hwnd = u32.FindWindowW("WeChatMainWndForPC", "微信")
    if not hwnd:
        hwnd = u32.FindWindowW("Qt51514QWindowIcon", "Weixin")
    if not hwnd:
        return 0, (0, 0, 0, 0)
    rc = RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(rc))
    return int(hwnd), (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))


def _bring_to_front(hwnd: int) -> bool:
    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    if u32.IsIconic(hwnd):
        u32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.35)
    else:
        u32.ShowWindow(hwnd, 5)  # SW_SHOW
    fg = u32.GetForegroundWindow()
    if fg == hwnd:
        return True
    cur_tid = k32.GetCurrentThreadId()
    fg_tid = u32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(u32.AttachThreadInput(fg_tid, cur_tid, True))
    try:
        u32.BringWindowToTop(hwnd)
        u32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            u32.AttachThreadInput(fg_tid, cur_tid, False)
    time.sleep(0.25)
    if u32.GetForegroundWindow() == hwnd:
        return True
    # Fallback: click safely inside neutral title bar strip
    rc = RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(rc))
    if rc.right - rc.left > 200 and rc.bottom - rc.top > 200:
        _click_screen_px(rc.left + int((rc.right - rc.left) * 0.55), rc.top + 18)
        time.sleep(0.2)
    return u32.GetForegroundWindow() == hwnd


def _capture_window_bgra(hwnd: int) -> Tuple[bytes, int, int]:
    u32 = ctypes.windll.user32
    g32 = ctypes.windll.gdi32
    rc = RECT()
    u32.GetWindowRect(hwnd, ctypes.byref(rc))
    w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid WeChat window size: {w}x{h}")
    hdc = u32.GetWindowDC(hwnd)
    mdc = g32.CreateCompatibleDC(hdc)
    hbmp = g32.CreateCompatibleBitmap(hdc, w, h)
    old = g32.SelectObject(mdc, hbmp)
    try:
        ok = u32.PrintWindow(hwnd, mdc, PW_RENDERFULLCONTENT)
        if not ok:
            raise RuntimeError("PrintWindow failed (is the screen locked or minimized?)")
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        buf = ctypes.create_string_buffer(w * h * 4)
        rows = g32.GetDIBits(mdc, hbmp, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        if rows <= 0:
            raise RuntimeError("GetDIBits failed")
        return buf.raw, w, h
    finally:
        g32.SelectObject(mdc, old)
        g32.DeleteObject(hbmp)
        g32.DeleteDC(mdc)
        u32.ReleaseDC(hwnd, hdc)


def _save_crop_bmp(bgra: bytes, w: int, h: int, box: Tuple[int, int, int, int], out_path: str) -> Tuple[int, int]:
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        raise RuntimeError(f"Invalid crop box {box} for {w}x{h}")
    row_stride = (cw * 3 + 3) & ~3
    pad = b"\x00" * (row_stride - cw * 3)
    # 24-bit bottom-up BMP (stdlib, zero Pillow dependency)
    pixel_data = bytearray()
    for y in range(y1 - 1, y0 - 1, -1):
        base = (y * w + x0) * 4
        row = bgra[base : base + cw * 4]
        rgb = bytearray(cw * 3)
        rgb[0::3] = row[0::4]  # B
        rgb[1::3] = row[1::4]  # G
        rgb[2::3] = row[2::4]  # R
        pixel_data.extend(rgb)
        pixel_data.extend(pad)
    file_size = 54 + len(pixel_data)
    header = struct.pack(
        "<2sIHHI IIIHHIIIIII",
        b"BM", file_size, 0, 0, 54,
        40, cw, ch, 1, 24, 0, len(pixel_data), 2835, 2835, 0, 0,
    )
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(pixel_data)
    return cw, ch


def _winrt_ocr_lines(bmp_path: str, lang_tag: str = "zh-Hans-CN") -> List[Dict[str, Any]]:
    ps_script = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null

$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:HF_OCR_PATH)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
try {
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $lang = [Windows.Globalization.Language]::new($env:HF_OCR_LANG)
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
    $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $out = @()
    foreach ($line in $res.Lines) {
        $ws = @($line.Words)
        if ($ws.Count -eq 0) { continue }
        $x0 = ($ws | ForEach-Object { $_.BoundingRect.X } | Measure-Object -Minimum).Minimum
        $y0 = ($ws | ForEach-Object { $_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
        $x1 = ($ws | ForEach-Object { $_.BoundingRect.X + $_.BoundingRect.Width } | Measure-Object -Maximum).Maximum
        $y1 = ($ws | ForEach-Object { $_.BoundingRect.Y + $_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
        $out += [PSCustomObject]@{
            text = $line.Text
            x0 = [double]$x0
            y0 = [double]$y0
            x1 = [double]$x1
            y1 = [double]$y1
        }
    }
    ConvertTo-Json -InputObject @($out) -Compress
} finally {
    $stream.Dispose()
}
"""
    env = os.environ.copy()
    env["HF_OCR_PATH"] = bmp_path
    env["HF_OCR_LANG"] = lang_tag
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        env=env,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"WinRT OCR failed: {proc.stderr.strip()[:200]}")
    raw = (proc.stdout or "").strip()
    if not raw:
        return []
    import json
    data = json.loads(raw)
    return data if isinstance(data, list) else [data]


def _ocr_region(bgra: bytes, w: int, h: int, rel_box: Tuple[float, float, float, float]) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    x0, y0 = int(w * rel_box[0]), int(h * rel_box[1])
    x1, y1 = int(w * rel_box[2]), int(h * rel_box[3])
    fd, tmp_path = tempfile.mkstemp(prefix="hfv2_wx_", suffix=".bmp")
    os.close(fd)
    try:
        _save_crop_bmp(bgra, w, h, (x0, y0, x1, y1), tmp_path)
        lines = _winrt_ocr_lines(tmp_path)
        for ln in lines:
            ln["wx0"] = ln["x0"] + x0
            ln["wy0"] = ln["y0"] + y0
            ln["wx1"] = ln["x1"] + x0
            ln["wy1"] = ln["y1"] + y0
        return lines, (x0, y0)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _norm_contact_text(s: str) -> str:
    return re.sub(r"[\s\u3000]+", "", str(s or "")).strip()


def _header_matches_exact(header_lines: List[Dict[str, Any]], target_name: str) -> Tuple[bool, str]:
    target_norm = _norm_contact_text(target_name)
    if not header_lines:
        return False, "(empty header)"
    # Keep only text lines (skip single-letter icon artifacts like "O")
    text_lines = sorted(header_lines, key=lambda r: (r["wx0"], r["wy0"]))
    seen = [_norm_contact_text(r["text"]) for r in text_lines if _norm_contact_text(r["text"])]
    candidates = [t for t in seen if t not in ("O", "0", "o", "…", "...")]
    if not candidates:
        return False, f"no text in header: {seen}"
    # Strict exact match on the leftmost header title (rejects groups like "Name(3)" or "Name Group")
    first = candidates[0]
    return (first == target_norm), first


def _find_send_button(bgra: bytes, w: int, h: int) -> Optional[Tuple[int, int]]:
    lines, _ = _ocr_region(bgra, w, h, (0.80, 0.87, 0.99, 0.99))
    for ln in lines:
        norm = _norm_contact_text(ln["text"])
        if norm in ("发送", "发送(S)", "Send"):
            cx = int((ln["wx0"] + ln["wx1"]) / 2)
            cy = int((ln["wy0"] + ln["wy1"]) / 2)
            return cx, cy
    return None


def format_markdown_for_wechat_text(title: str, content_md: str) -> str:
    """Convert Markdown report/trade notifications into clean plain text for WeChat chat bubbles."""
    out: List[str] = []
    if title:
        out.append(title.strip())
        out.append("")
    for raw_line in (content_md or "").splitlines():
        line = raw_line.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        # Skip Markdown table separator rows
        if re.fullmatch(r"\|[\s:\-|]+\|?", line):
            continue
        # Strip headings & bold/code markers
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = line.replace("**", "").replace("`", "")
        # Convert Markdown table row -> compact spaced row
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            line = " | ".join(cells)
        elif line.startswith("*注：") and line.endswith("*"):
            line = line.strip("*")
        out.append(line)
    # Trim trailing blank lines
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def verify_desktop_wechat_header(contact_name: str) -> Dict[str, Any]:
    """Read-only probe: capture WeChat window header and verify whether target contact is currently open."""
    if os.name != "nt":
        return {"ok": False, "detail": "Windows only"}
    _set_dpi_aware()
    _configure_win32()
    hwnd, rect = find_wechat_window()
    if not hwnd:
        return {"ok": False, "detail": "未检测到已登录的微信主窗口 (Weixin.exe)"}
    bgra, w, h = _capture_window_bgra(hwnd)
    header_lines, _ = _ocr_region(bgra, w, h, (0.33, 0.03, 0.90, 0.13))
    matched, seen_title = _header_matches_exact(header_lines, contact_name)
    send_btn = _find_send_button(bgra, w, h)
    return {
        "ok": True,
        "hwnd": hwnd,
        "rect": rect,
        "size": (w, h),
        "header_seen": seen_title,
        "header_matched": matched,
        "send_button_rel": (round(send_btn[0] / w, 3), round(send_btn[1] / h, 3)) if send_btn else None,
    }


def send_desktop_wechat_message(contact_name: str, text: str) -> Dict[str, Any]:
    """
    Send plain text via the locally logged-in Windows WeChat desktop client (4.x).
    Strictly verifies active chat header == `contact_name` via WinRT OCR before pasting/sending.
    """
    if os.name != "nt":
        return {"sent": False, "detail": "仅支持 Windows 本机微信客户端"}
    target = str(contact_name or "").strip()
    if not target:
        return {"sent": False, "detail": "联系人名称为空"}
    if not text or not text.strip():
        return {"sent": False, "detail": "发送内容为空"}

    with _DESKTOP_LOCK:
        _set_dpi_aware()
        _configure_win32()
        prev_clip: Optional[str] = None
        try:
            hwnd, _ = find_wechat_window()
            if not hwnd:
                return {"sent": False, "detail": "未找到微信主窗口（请确认本机微信已登录且未退出）"}
            if not _bring_to_front(hwnd):
                return {"sent": False, "detail": "无法前置微信窗口（可能锁屏或被系统弹窗遮挡），已中止发送"}

            _, (left, top, right, bottom) = find_wechat_window()
            w, h = right - left, bottom - top
            if w < 400 or h < 300:
                return {"sent": False, "detail": f"微信窗口尺寸异常 ({w}x{h})"}

            bgra, cw, ch = _capture_window_bgra(hwnd)
            header_lines, _ = _ocr_region(bgra, cw, ch, (0.33, 0.03, 0.90, 0.13))
            matched, seen_title = _header_matches_exact(header_lines, target)

            prev_clip = _get_clipboard_text()

            if not matched:
                # Open global search (Ctrl+F), paste exact contact name, press Enter, then re-verify header!
                _send_key_combo([VK_CONTROL, VK_F])
                time.sleep(0.30)
                _send_key_combo([VK_CONTROL, VK_A])
                time.sleep(0.08)
                _send_key_combo([VK_BACK])
                time.sleep(0.08)
                if not _set_clipboard_text(target):
                    return {"sent": False, "detail": "写入剪贴板失败（搜索联系人）"}
                _send_key_combo([VK_CONTROL, VK_V])
                time.sleep(0.75)

                # Try clicking exact contact match in search dropdown first; fallback to Enter
                bgra_s, sw, sh = _capture_window_bgra(hwnd)
                dd_lines, _ = _ocr_region(bgra_s, sw, sh, (0.04, 0.12, 0.34, 0.60))
                clicked_exact = False
                target_norm = _norm_contact_text(target)
                for ln in sorted(dd_lines, key=lambda r: r["wy0"]):
                    if _norm_contact_text(ln["text"]) == target_norm:
                        sx = left + int((ln["wx0"] + ln["wx1"]) / 2)
                        sy = top + int((ln["wy0"] + ln["wy1"]) / 2)
                        _click_screen_px(sx, sy)
                        clicked_exact = True
                        break
                if not clicked_exact:
                    _send_key_combo([VK_RETURN])
                time.sleep(0.45)

                # Refresh geometry & strictly re-verify active chat header before touching message input!
                bgra, cw, ch = _capture_window_bgra(hwnd)
                header_lines, _ = _ocr_region(bgra, cw, ch, (0.33, 0.03, 0.90, 0.13))
                matched, seen_title = _header_matches_exact(header_lines, target)
                if not matched:
                    return {
                        "sent": False,
                        "detail": f"安全拦截：聊天标题核验未通过（期望「{target}」，识别到「{seen_title}」），未发送任何消息",
                    }

            # Locate Send button before pasting so we never press Enter blindly on an unverified layout
            send_btn = _find_send_button(bgra, cw, ch)
            if not send_btn:
                return {"sent": False, "detail": "安全拦截：未在微信右下角识别到「发送」按钮，未发送消息"}

            # Ensure window is still foreground and header still valid
            u32 = ctypes.windll.user32
            if u32.GetForegroundWindow() != hwnd:
                if not _bring_to_front(hwnd):
                    return {"sent": False, "detail": "微信窗口失去焦点，已中止发送"}

            # Refresh rect right before clicking
            _, (left, top, right, bottom) = find_wechat_window()
            w, h = right - left, bottom - top
            input_x = left + int(w * 0.60)
            input_y = top + int(h * 0.84)
            _click_screen_px(input_x, input_y)
            time.sleep(0.15)

            if not _set_clipboard_text(text):
                return {"sent": False, "detail": "写入剪贴板失败（消息正文）"}
            _send_key_combo([VK_CONTROL, VK_V])
            time.sleep(0.30)

            # Click the OCR-located Send button (works regardless of Enter vs Ctrl+Enter setting)
            btn_x = left + int(send_btn[0])
            btn_y = top + int(send_btn[1])
            _click_screen_px(btn_x, btn_y)
            time.sleep(0.35)

            return {
                "sent": True,
                "detail": f"已通过本机微信发送给「{target}」（OCR核验标题=「{seen_title}」，点击发送按钮）",
            }
        except Exception as e:
            return {"sent": False, "detail": f"本机微信发送异常: {e}"}
        finally:
            if prev_clip is not None:
                try:
                    _set_clipboard_text(prev_clip)
                except Exception:
                    pass
