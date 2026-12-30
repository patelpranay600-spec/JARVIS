import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
import urllib.request

import psutil
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from src.utils.hud_state import read_hud_state
from src.voice.mute_state import is_hard_muted, toggle_hard_mute

try:
    import pynvml
except ImportError:
    pynvml = None

HUD_SIZE = 248
STAGE_STATUS_URL = "http://127.0.0.1:8013/status"
HUD_POS_FILE = Path.home() / "jarvis_workspace" / ".hud_pos.json"

THEMES = {
    "listening": {
        "primary": QColor("#38bdf8"),
        "accent": QColor("#7dd3fc"),
        "label": "LISTENING",
        "spin": 0.55,
    },
    "speaking": {
        "primary": QColor("#22d3ee"),
        "accent": QColor("#34d399"),
        "label": "SPEAKING",
        "spin": 1.35,
    },
    "thinking": {
        "primary": QColor("#fbbf24"),
        "accent": QColor("#fde68a"),
        "label": "THINKING",
        "spin": 2.9,
    },
    "sleeping": {
        "primary": QColor("#64748b"),
        "accent": QColor("#94a3b8"),
        "label": "STANDBY",
        "spin": 0.15,
    },
    "muted": {
        "primary": QColor("#fb7185"),
        "accent": QColor("#fda4af"),
        "label": "MUTED",
        "spin": 0.0,
    },
}


class TelemetryPoller:
    """Background poller for RTX 5060 NVML stats, CPU load, mute flag, and stage status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._nvml_handle = None
        self.data = {
            "gpu_name": "RTX 5060",
            "gpu_util": 0.0,
            "gpu_temp": 0,
            "vram_used_gb": 0.0,
            "vram_total_gb": 8.0,
            "vram_pct": 0.0,
            "cpu_pct": 0.0,
            "state": "listening",
            "detail": "",
            "voice_level": 0.0,
            "stage_speaking": False,
        }
        self._init_nvml()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _init_nvml(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
            short_name = name.replace("NVIDIA GeForce ", "").strip()
            self._nvml_handle = handle
            with self._lock:
                self.data["gpu_name"] = short_name or "GPU"
        except Exception:
            self._nvml_handle = None

    


    def _check_stage_speaking(self) -> bool:
        try:
            with urllib.request.urlopen(STAGE_STATUS_URL, timeout=0.2) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return bool(payload.get("speaking"))
        except Exception:
            return False



    

    def _loop(self) -> None:
        last_hw = 0.0
        psutil.cpu_percent(interval=None)

        while not self._stop.is_set():
            now = time.monotonic()

            # 1. Fast poll (~12 Hz): mute state + HUD state file + stage voice
            hard_muted = is_hard_muted()
            hud = read_hud_state()
            stage_speaking = False if hard_muted else self._check_stage_speaking()

            hud_age = time.time() - float(hud.get("ts") or 0.0)
            raw_state = str(hud.get("state") or "listening").lower()
            raw_level = float(hud.get("level") or 0.0)
            detail = str(hud.get("detail") or "")

            # Auto-decay stale 'speaking'/'thinking' flags if a process exited abruptly
            if raw_state == "speaking" and hud_age > 1.8:
                raw_state = "listening"
                raw_level = 0.0
            elif raw_state == "thinking" and hud_age > 90.0:
                raw_state = "listening"

            if hard_muted:
                resolved_state = "muted"
                resolved_level = 0.0
                detail = "ALT+SHIFT+M"
            elif stage_speaking:
                resolved_state = "speaking"
                resolved_level = 0.62
                detail = "VISUAL STAGE"
            else:
                resolved_state = raw_state if raw_state in THEMES else "listening"
                resolved_level = raw_level if resolved_state == "speaking" else 0.0

            with self._lock:
                self.data["state"] = resolved_state
                self.data["detail"] = detail
                self.data["voice_level"] = resolved_level
                self.data["stage_speaking"] = stage_speaking

            # 2. Hardware telemetry poll (1 Hz): RTX 5060 NVML + CPU
            if now - last_hw >= 1.0:
                last_hw = now
                cpu_pct = psutil.cpu_percent(interval=None)
                gpu_util = 0.0
                gpu_temp = 0
                vram_used = 0.0
                vram_total = 8.0
                vram_pct = 0.0

                if self._nvml_handle is not None:
                    try:
                        mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                        util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                        temp = pynvml.nvmlDeviceGetTemperature(
                            self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU
                        )
                        vram_used = mem.used / (1024 ** 3)
                        vram_total = max(0.1, mem.total / (1024 ** 3))
                        vram_pct = (vram_used / vram_total) * 100.0
                        gpu_util = float(util.gpu)
                        gpu_temp = int(temp)
                    except Exception:
                        pass

                with self._lock:
                    self.data["cpu_pct"] = cpu_pct
                    self.data["gpu_util"] = gpu_util
                    self.data["gpu_temp"] = gpu_temp
                    self.data["vram_used_gb"] = vram_used
                    self.data["vram_total_gb"] = vram_total
                    self.data["vram_pct"] = vram_pct

            self._stop.wait(0.08)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self.data)

    def shutdown(self) -> None:
        self._stop.set()
        if pynvml is not None and self._nvml_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


class ArcReactorHUD(QWidget):
    """Frameless, transparent, always-on-top Arc-Reactor HUD overlay."""

    def __init__(self, poller: TelemetryPoller) -> None:
        super().__init__()
        self.poller = poller
        self.click_through = False
        self._drag_offset: QPoint | None = None
        self._angle = 0.0
        self._smooth_level = 0.0
        self._t0 = time.monotonic()

        self.setFixedSize(HUD_SIZE, HUD_SIZE)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setWindowTitle("JARVIS Arc-Reactor HUD")
        self._restore_position()

        # 30 FPS smooth animation loop
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    
    def _restore_position(self) -> None:
        try:
            pos = json.loads(HUD_POS_FILE.read_text(encoding="utf-8"))
            self.move(int(pos["x"]), int(pos["y"]))
            return
        except Exception:
            pass
        self.snap_to_corner("top-right")

    def _save_position(self) -> None:
        try:
            HUD_POS_FILE.parent.mkdir(parents=True, exist_ok=True)
            HUD_POS_FILE.write_text(
                json.dumps({"x": self.x(), "y": self.y()}), encoding="utf-8"
            )
        except OSError:
            pass

    def snap_to_corner(self, corner: str = "top-right") -> None:
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geo = screen.availableGeometry()
        pad = 24
        if corner == "bottom-right":
            x = geo.right() - self.width() - pad
            y = geo.bottom() - self.height() - pad
        elif corner == "top-left":
            x = geo.left() + pad
            y = geo.top() + pad
        else:  # top-right
            x = geo.right() - self.width() - pad
            y = geo.top() + pad
        self.move(x, y)
        self._save_position()

    def set_click_through(self, enabled: bool) -> None:
        self.click_through = enabled
        pos = self.pos()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, enabled)
        self.move(pos)
        self.show()

    def _tick(self) -> None:
        snap = self.poller.snapshot()
        theme = THEMES.get(snap["state"], THEMES["listening"])
        self._angle = (self._angle + theme["spin"]) % 360.0

        # Smoothly interpolate Kokoro voice pulse
        target_lvl = snap["voice_level"]
        if snap["state"] == "speaking" and target_lvl < 0.08:
            # Gentle harmonic fallback when speaking without per-chunk RMS
            t = time.monotonic() - self._t0
            target_lvl = 0.35 + 0.28 * abs(math.sin(t * 7.5))
        self._smooth_level += (target_lvl - self._smooth_level) * 0.32
        self.update()

    def _arc_color(self, pct: float, default_color: QColor) -> QColor:
        if pct >= 92.0:
            return QColor("#fb7185")
        if pct >= 78.0:
            return QColor("#fbbf24")
        return default_color

    def paintEvent(self, _event) -> None:
        snap = self.poller.snapshot()
        state = snap["state"]
        theme = THEMES.get(state, THEMES["listening"])
        primary: QColor = theme["primary"]
        accent: QColor = theme["accent"]

        t = time.monotonic() - self._t0
        pulse = self._smooth_level if state == "speaking" else (0.12 + 0.08 * math.sin(t * 2.4))

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        # 1. Subtle dark translucent circular backdrop so arcs stay legible over white windows
        bg_grad = QRadialGradient(cx, cy, 114)
        bg_grad.setColorAt(0.0, QColor(6, 13, 28, 225))
        bg_grad.setColorAt(0.76, QColor(7, 15, 32, 185))
        bg_grad.setColorAt(1.0, QColor(7, 15, 32, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(bg_grad))
        p.drawEllipse(QPointF(cx, cy), 114, 114)

        # 2. Outer Telemetry Arcs (Left = RTX 5060 VRAM, Right = GPU Load, Bottom = CPU)
        outer_r = 100.0
        outer_rect = QRectF(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)

        track_pen = QPen(QColor(30, 41, 59, 175), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(track_pen)
        p.drawArc(outer_rect, 230 * 16, -100 * 16)  # Left VRAM track
        p.drawArc(outer_rect, -50 * 16, 100 * 16)   # Right GPU track

        # Left VRAM fill (sweeps upward from 230 deg to 130 deg)
        vram_pct = max(0.0, min(100.0, snap["vram_pct"]))
        vram_col = self._arc_color(vram_pct, QColor("#38bdf8"))
        p.setPen(QPen(vram_col, 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if vram_pct > 0.5:
            p.drawArc(outer_rect, 230 * 16, int(-(vram_pct / 100.0) * 100 * 16))

        # Right GPU fill (sweeps upward from -50 deg to +50 deg)
        gpu_pct = max(0.0, min(100.0, snap["gpu_util"]))
        gpu_col = self._arc_color(max(gpu_pct, float(snap["gpu_temp"])), QColor("#34d399"))
        p.setPen(QPen(gpu_col, 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if gpu_pct > 0.5:
            p.drawArc(outer_rect, -50 * 16, int((gpu_pct / 100.0) * 100 * 16))

        # Bottom CPU micro-arc (245 deg to 295 deg)
        cpu_rect = QRectF(cx - 89, cy - 89, 178, 178)
        p.setPen(QPen(QColor(30, 41, 59, 160), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(cpu_rect, 245 * 16, 50 * 16)
        cpu_pct = max(0.0, min(100.0, snap["cpu_pct"]))
        p.setPen(QPen(QColor("#a78bfa"), 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if cpu_pct > 0.5:
            p.drawArc(cpu_rect, 245 * 16, int((cpu_pct / 100.0) * 50 * 16))

        # 3. Rotating Stark Reactor Coils (10 segmented arcs)
        coil_r = 76.0
        coil_rect = QRectF(cx - coil_r, cy - coil_r, coil_r * 2, coil_r * 2)
        coil_col = QColor(primary)
        coil_col.setAlpha(210 if state != "sleeping" else 110)
        p.setPen(QPen(coil_col, 5.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for i in range(10):
            start_deg = (i * 36.0 + self._angle) % 360.0
            p.drawArc(coil_rect, int(start_deg * 16), 22 * 16)

        # Counter-rotating inner precision ring
        inner_ring_r = 63.0
        inner_rect = QRectF(cx - inner_ring_r, cy - inner_ring_r, inner_ring_r * 2, inner_ring_r * 2)
        dash_col = QColor(accent)
        dash_col.setAlpha(155)
        dash_pen = QPen(dash_col, 1.8)
        dash_pen.setDashPattern([6, 6])
        p.setPen(dash_pen)
        p.drawArc(inner_rect, int((-self._angle * 1.4) * 16), 360 * 16)

        # 4. Kokoro Audio-Reactive Radial Equalizer Spokes (24 bars around core)
        num_bars = 24
        base_bar_r = 46.0
        for i in range(num_bars):
            ang = math.radians(i * (360.0 / num_bars) + self._angle * 0.5)
            wave = 0.5 + 0.5 * math.sin(t * 11.0 + i * 0.9)
            if state == "speaking":
                bar_len = 4.0 + (12.0 + 10.0 * wave) * max(0.25, pulse)
            elif state == "thinking":
                bar_len = 3.0 + 6.0 * wave
            elif state == "muted":
                bar_len = 2.5
            else:
                bar_len = 2.5 + 3.5 * wave * pulse

            x1 = cx + math.cos(ang) * base_bar_r
            y1 = cy + math.sin(ang) * base_bar_r
            x2 = cx + math.cos(ang) * (base_bar_r + bar_len)
            y2 = cy + math.sin(ang) * (base_bar_r + bar_len)

            bar_col = QColor(accent if (i % 2 == 0 and state == "speaking") else primary)
            bar_col.setAlpha(230 if state == "speaking" else 145)
            p.setPen(QPen(bar_col, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 5. Glowing Arc-Reactor Core
        core_r = 40.0 + (5.5 * pulse if state == "speaking" else 1.5 * pulse)
        core_grad = QRadialGradient(cx, cy, core_r)
        c_center = QColor(accent)
        c_center.setAlpha(155 if state == "speaking" else 95)
        c_edge = QColor(primary)
        c_edge.setAlpha(15)
        core_grad.setColorAt(0.0, c_center)
        core_grad.setColorAt(0.68, QColor(primary.red(), primary.green(), primary.blue(), 65))
        core_grad.setColorAt(1.0, c_edge)
        p.setPen(QPen(primary, 1.8))
        p.setBrush(QBrush(core_grad))
        p.drawEllipse(QPointF(cx, cy), core_r, core_r)

        # 6. Crisp Center Status & Telemetry Readouts
        p.setPen(QColor("#f8fafc"))
        p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        p.drawText(QRectF(cx - 44, cy - 16, 88, 16), Qt.AlignmentFlag.AlignCenter, "J.A.R.V.I.S")

        p.setPen(accent)
        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        p.drawText(QRectF(cx - 44, cy + 1, 88, 14), Qt.AlignmentFlag.AlignCenter, theme["label"])

        # Top readout: VRAM used / total
        p.setPen(vram_col)
        p.setFont(QFont("Consolas", 7, QFont.Weight.DemiBold))
        vram_txt = f"VRAM {snap['vram_used_gb']:.1f}/{snap['vram_total_gb']:.0f}G"
        p.drawText(QRectF(cx - 56, cy - 114, 112, 16), Qt.AlignmentFlag.AlignCenter, vram_txt)

        # Bottom readout: GPU Temp + CPU %
        p.setPen(QColor("#cbd5e1"))
        bottom_txt = f"GPU {snap['gpu_temp']}°C · CPU {int(snap['cpu_pct'])}%"
        p.drawText(QRectF(cx - 64, cy + 96, 128, 16), Qt.AlignmentFlag.AlignCenter, bottom_txt)

        p.end()

    # Mouse interactions (active when Ghost Mode / Click-Through is OFF)
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self._save_position()
            event.accept()

    def mouseDoubleClickEvent(self, _event) -> None:
        toggle_hard_mute()


def _make_tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QPen(QColor("#38bdf8"), 6))
    p.setBrush(QColor("#0c4a6e"))
    p.drawEllipse(8, 8, 48, 48)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#7dd3fc"))
    p.drawEllipse(22, 22, 20, 20)
    p.end()
    return QIcon(pix)




def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    poller = TelemetryPoller()
    hud = ArcReactorHUD(poller)

    # System tray menu (always reachable even when Click-Through Ghost Mode is ON)
    tray = QSystemTrayIcon(_make_tray_icon(), app)
    tray.setToolTip("JARVIS Arc-Reactor HUD")
    menu = QMenu()

    act_ghost = QAction("Click-Through (Ghost Mode)", menu, checkable=True)
    act_ghost.toggled.connect(hud.set_click_through)
    menu.addAction(act_ghost)

    act_mute = QAction("Toggle Hard Mute (Alt+Shift+M)", menu)
    act_mute.triggered.connect(lambda: toggle_hard_mute())
    menu.addAction(act_mute)

    menu.addSeparator()
    act_tr = QAction("Snap Top-Right", menu)
    act_tr.triggered.connect(lambda: hud.snap_to_corner("top-right"))
    menu.addAction(act_tr)

    act_br = QAction("Snap Bottom-Right", menu)
    act_br.triggered.connect(lambda: hud.snap_to_corner("bottom-right"))
    menu.addAction(act_br)

    menu.addSeparator()
    act_quit = QAction("Quit JARVIS HUD", menu)
    act_quit.triggered.connect(app.quit)
    menu.addAction(act_quit)

    tray.setContextMenu(menu)
    tray.show()
    app.aboutToQuit.connect(tray.hide)

    # Also allow right-click directly on the HUD when not in Ghost Mode
    hud.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    hud.customContextMenuRequested.connect(lambda pt: menu.exec(hud.mapToGlobal(pt)))

    hud.show()
    
    try:
        sys.exit(app.exec())
    finally:
        poller.shutdown()


if __name__ == "__main__":
    main()