"""Board area calibration UI, auto-capture template builder, config I/O, and DPI helpers.

Provides:
- JSON config load/save (`config.json`) with automatic local Stockfish discovery.
- Exact Windows DPI conversion between PySide6 logical pixels and mss physical pixels
  (supporting 100%-200% scaling and multi-monitor setups via Win32 MONITORINFOEXW).
- Interactive drag-and-resize 8x8 board overlay (`CalibrationOverlay`) with live grid,
  coordinate labels, 1:1 square lock, arrow-key nudging, and automatic capture of the
  12 piece templates + 2 empty square templates into `templates/`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import mss
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QScreen,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vision import TemplateLibrary

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"


@dataclass
class AppConfig:
    """Persisted application configuration stored in config.json."""

    stockfish_path: str = ""
    board_rect: Optional[dict[str, int]] = None  # Physical pixels: left, top, width, height
    white_bottom: bool = True
    mode: str = "advisor"  # "advisor" | "coach"
    engine_threads: int = 4
    engine_hash_mb: int = 128
    stage1_time_sec: float = 0.20
    stage2_time_sec: float = 0.08
    debounce_ms: int = 200
    capture_fps: int = 20
    templates_dir: str = "templates"

    def resolved_stockfish_path(self) -> Path:
        p = Path(self.stockfish_path)
        if not p.is_absolute():
            p = BASE_DIR / p
        return p

    def resolved_templates_dir(self) -> Path:
        p = Path(self.templates_dir)
        if not p.is_absolute():
            p = BASE_DIR / p
        return p


def discover_default_stockfish(search_root: Path = BASE_DIR) -> str:
    """Search the project directory for an extracted Stockfish Windows binary."""
    preferred = (
        search_root
        / "stockfish-windows-x86-64-universal"
        / "stockfish"
        / "stockfish-windows-x86-64-universal.exe"
    )
    if preferred.is_file():
        return str(preferred.relative_to(search_root)).replace("\\", "/")

    for exe in search_root.rglob("stockfish*.exe"):
        if exe.is_file():
            try:
                return str(exe.relative_to(search_root)).replace("\\", "/")
            except ValueError:
                return str(exe)
    return ""


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load AppConfig from JSON, auto-filling stockfish_path if present locally."""
    cfg = AppConfig()
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in asdict(cfg).keys():
                    if key in raw:
                        setattr(cfg, key, raw[key])
        except Exception:
            pass

    if not cfg.stockfish_path or not cfg.resolved_stockfish_path().is_file():
        discovered = discover_default_stockfish()
        if discovered:
            cfg.stockfish_path = discovered

    if cfg.mode not in ("advisor", "coach"):
        cfg.mode = "advisor"

    return cfg


def save_config(cfg: AppConfig, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Persist AppConfig cleanly to config.json."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Windows DPI / Physical <-> Logical Coordinate Conversion
# ---------------------------------------------------------------------------

class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


def _get_win32_monitors() -> list[tuple[str, tuple[int, int, int, int]]]:
    """Return list of (device_name, (left, top, width, height)) in physical screen pixels."""
    if sys.platform != "win32":
        return []

    monitors: list[tuple[str, tuple[int, int, int, int]]] = []
    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _callback(hmon, _hdc, _lprect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            monitors.append(
                (
                    info.szDevice,
                    (int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top)),
                )
            )
        return True

    try:
        ctypes.windll.user32.EnumDisplayMonitors(
            None, None, MONITORENUMPROC(_callback), 0
        )
    except Exception:
        return []
    return monitors


def _match_screen_physical_rect(screen: QScreen) -> Optional[tuple[int, int, int, int]]:
    """Find physical monitor rectangle matching a QScreen by Win32 device name."""
    win_monitors = _get_win32_monitors()
    if not win_monitors:
        return None
    screen_name = screen.name()
    for dev_name, phys_rect in win_monitors:
        if dev_name == screen_name:
            return phys_rect
    return None


def logical_rect_to_physical(rect: QRect) -> dict[str, int]:
    """Convert a PySide6 logical-pixel QRect to physical-pixel dict for mss."""
    center = rect.center()
    screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
    if screen is None:
        return {
            "left": int(rect.x()),
            "top": int(rect.y()),
            "width": max(8, int(rect.width())),
            "height": max(8, int(rect.height())),
        }

    dpr = float(screen.devicePixelRatio())
    s_geo = screen.geometry()
    phys_mon = _match_screen_physical_rect(screen)

    if phys_mon is not None:
        mon_left, mon_top, _, _ = phys_mon
        px = int(round(mon_left + (rect.x() - s_geo.x()) * dpr))
        py = int(round(mon_top + (rect.y() - s_geo.y()) * dpr))
    else:
        px = int(round(rect.x() * dpr))
        py = int(round(rect.y() * dpr))

    pw = max(8, int(round(rect.width() * dpr)))
    ph = max(8, int(round(rect.height() * dpr)))
    return {"left": px, "top": py, "width": pw, "height": ph}


def physical_rect_to_logical(phys_rect: dict[str, int]) -> QRect:
    """Convert a physical-pixel dict (from mss/config.json) to PySide6 logical QRect."""
    px = int(phys_rect["left"])
    py = int(phys_rect["top"])
    pw = max(8, int(phys_rect["width"]))
    ph = max(8, int(phys_rect["height"]))
    cx = px + pw // 2
    cy = py + ph // 2

    win_monitors = _get_win32_monitors()
    screens = QGuiApplication.screens()

    for dev_name, (ml, mt, mw, mh) in win_monitors:
        if ml <= cx < ml + mw and mt <= cy < mt + mh:
            for scr in screens:
                if scr.name() == dev_name:
                    dpr = float(scr.devicePixelRatio())
                    s_geo = scr.geometry()
                    lx = int(round(s_geo.x() + (px - ml) / dpr))
                    ly = int(round(s_geo.y() + (py - mt) / dpr))
                    lw = max(8, int(round(pw / dpr)))
                    lh = max(8, int(round(ph / dpr)))
                    return QRect(lx, ly, lw, lh)

    primary = QGuiApplication.primaryScreen()
    dpr = float(primary.devicePixelRatio()) if primary else 1.0
    return QRect(
        int(round(px / dpr)),
        int(round(py / dpr)),
        max(8, int(round(pw / dpr))),
        max(8, int(round(ph / dpr))),
    )


def capture_board_physical(phys_rect: dict[str, int]) -> np.ndarray:
    """Capture physical board rectangle via mss and return a BGR numpy array."""
    region = {
        "left": int(phys_rect["left"]),
        "top": int(phys_rect["top"]),
        "width": max(8, int(phys_rect["width"])),
        "height": max(8, int(phys_rect["height"])),
    }
    with mss.mss() as sct:
        shot = sct.grab(region)
        frame = np.asarray(shot, dtype=np.uint8)
        # Drop alpha channel (BGRA -> BGR)
        return frame[:, :, :3].copy()


# ---------------------------------------------------------------------------
# Interactive 8x8 Calibration Window
# ---------------------------------------------------------------------------

class CalibrationOverlay(QDialog):
    """Full-screen translucent overlay for dragging & resizing the 8x8 chessboard box."""

    HANDLE_MARGIN = 12
    MIN_BOX_SIZE = 120

    def __init__(
        self,
        initial_phys_rect: Optional[dict[str, int]] = None,
        white_bottom: bool = True,
        templates_dir: Path | str = "templates",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.white_bottom = white_bottom
        self.templates_dir = Path(templates_dir)
        self.result_phys_rect: Optional[dict[str, int]] = None
        self.templates_captured: bool = False

        # Cover full virtual desktop across all monitors
        virtual_geo = self._compute_virtual_geometry()
        self.setGeometry(virtual_geo)
        self._origin = virtual_geo.topLeft()

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Dialog
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Initialize board selection box (in widget-local logical coordinates)
        if initial_phys_rect is not None:
            log_rect = physical_rect_to_logical(initial_phys_rect)
            self.box = log_rect.translated(-self._origin)
        else:
            primary = QGuiApplication.primaryScreen()
            p_geo = primary.geometry() if primary else virtual_geo
            side = min(p_geo.width(), p_geo.height()) * 55 // 100
            cx = p_geo.center().x() - self._origin.x()
            cy = p_geo.center().y() - self._origin.y()
            self.box = QRect(cx - side // 2, cy - side // 2, side, side)

        self._clamp_box()

        # Mouse drag/resize state
        self._drag_mode: Optional[str] = None
        self._drag_start_pos: QPoint = QPoint()
        self._drag_start_box: QRect = QRect()

        self._build_hud()
        self._update_hud_info()

    @staticmethod
    def _compute_virtual_geometry() -> QRect:
        screens = QGuiApplication.screens()
        if not screens:
            return QRect(0, 0, 1920, 1080)
        geo = screens[0].geometry()
        for scr in screens[1:]:
            geo = geo.united(scr.geometry())
        return geo

    def _build_hud(self) -> None:
        """Create floating control HUD positioned neatly at the top center of primary monitor."""
        self.hud = QWidget(self)
        self.hud.setStyleSheet(
            """
            QWidget {
                background-color: rgba(18, 20, 26, 235);
                color: #F3F4F6;
                border: 1px solid rgba(0, 212, 255, 160);
                border-radius: 10px;
                font-family: 'Segoe UI';
                font-size: 12px;
            }
            QLabel {
                border: none;
                background: transparent;
            }
            QCheckBox {
                border: none;
                background: transparent;
                spacing: 6px;
            }
            QPushButton {
                background-color: #2B3140;
                border: 1px solid #4B5563;
                border-radius: 6px;
                padding: 5px 12px;
                color: #F9FAFB;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #374151;
            }
            QPushButton#primaryBtn {
                background-color: #0284C7;
                border-color: #38BDF8;
            }
            QPushButton#primaryBtn:hover {
                background-color: #0369A1;
            }
            QPushButton#cancelBtn {
                background-color: #7F1D1D;
                border-color: #EF4444;
            }
            QPushButton#cancelBtn:hover {
                background-color: #991B1B;
            }
            """
        )

        layout = QVBoxLayout(self.hud)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        title = QLabel(
            "<b>Kalibrasi Papan Catur 8x8</b> — Seret kotak & sudut agar tepat menyelimuti 64 petak "
            "(Panah: geser 1px | Ctrl+Panah: ubah ukuran 1px)"
        )
        layout.addWidget(title)

        row_opts = QHBoxLayout()
        row_opts.setSpacing(14)

        self.chk_capture = QCheckBox(
            "Auto-capture template 12 bidak & 2 petak kosong (posisi awal standar)"
        )
        self.chk_capture.setChecked(True)
        row_opts.addWidget(self.chk_capture)

        self.chk_square = QCheckBox("Kunci Persegi (1:1)")
        self.chk_square.setChecked(True)
        row_opts.addWidget(self.chk_square)

        self.btn_flip = QPushButton()
        self.btn_flip.clicked.connect(self._toggle_orientation)
        row_opts.addWidget(self.btn_flip)

        layout.addLayout(row_opts)

        row_actions = QHBoxLayout()
        row_actions.setSpacing(10)

        self.lbl_coords = QLabel("")
        self.lbl_coords.setStyleSheet("color: #93C5FD; font-family: Consolas;")
        row_actions.addWidget(self.lbl_coords, stretch=1)

        btn_save = QPushButton("Simpan & Capture (Enter)")
        btn_save.setObjectName("primaryBtn")
        btn_save.clicked.connect(self._confirm_calibration)
        row_actions.addWidget(btn_save)

        btn_cancel = QPushButton("Batal (Esc)")
        btn_cancel.setObjectName("cancelBtn")
        btn_cancel.clicked.connect(self.reject)
        row_actions.addWidget(btn_cancel)

        layout.addLayout(row_actions)

        self.hud.adjustSize()
        primary = QGuiApplication.primaryScreen()
        p_geo = primary.geometry() if primary else self.geometry()
        hud_x = p_geo.center().x() - self._origin.x() - self.hud.width() // 2
        hud_y = p_geo.top() - self._origin.y() + 18
        self.hud.move(max(12, hud_x), max(12, hud_y))
        self._refresh_flip_button()

    def _refresh_flip_button(self) -> None:
        side_str = "Putih di Bawah" if self.white_bottom else "Hitam di Bawah"
        self.btn_flip.setText(f"Orientasi: {side_str}")

    def _toggle_orientation(self) -> None:
        self.white_bottom = not self.white_bottom
        self._refresh_flip_button()
        self.update()

    def _global_box(self) -> QRect:
        return self.box.translated(self._origin)

    def _update_hud_info(self) -> None:
        g_rect = self._global_box()
        phys = logical_rect_to_physical(g_rect)
        scr = QGuiApplication.screenAt(g_rect.center()) or QGuiApplication.primaryScreen()
        dpr = float(scr.devicePixelRatio()) if scr else 1.0
        self.lbl_coords.setText(
            f"Fisik: ({phys['left']}, {phys['top']}) {phys['width']}x{phys['height']} px  |  "
            f"DPI: {int(round(dpr * 100))}%"
        )

    def _clamp_box(self) -> None:
        w = max(self.MIN_BOX_SIZE, min(self.box.width(), self.width() - 4))
        h = max(self.MIN_BOX_SIZE, min(self.box.height(), self.height() - 4))
        x = max(0, min(self.box.x(), self.width() - w))
        y = max(0, min(self.box.y(), self.height() - h))
        self.box = QRect(x, y, w, h)

    def _hit_test(self, pos: QPoint) -> Optional[str]:
        m = self.HANDLE_MARGIN
        r = self.box
        on_left = abs(pos.x() - r.left()) <= m
        on_right = abs(pos.x() - r.right()) <= m
        on_top = abs(pos.y() - r.top()) <= m
        on_bottom = abs(pos.y() - r.bottom()) <= m
        in_x = r.left() - m <= pos.x() <= r.right() + m
        in_y = r.top() - m <= pos.y() <= r.bottom() + m

        if not (in_x and in_y):
            return None

        if on_top and on_left:
            return "tl"
        if on_top and on_right:
            return "tr"
        if on_bottom and on_left:
            return "bl"
        if on_bottom and on_right:
            return "br"
        if on_top:
            return "t"
        if on_bottom:
            return "b"
        if on_left:
            return "l"
        if on_right:
            return "r"
        if r.contains(pos):
            return "move"
        return None

    def _cursor_for_mode(self, mode: Optional[str]) -> Qt.CursorShape:
        if mode in ("tl", "br"):
            return Qt.CursorShape.SizeFDiagCursor
        if mode in ("tr", "bl"):
            return Qt.CursorShape.SizeBDiagCursor
        if mode in ("l", "r"):
            return Qt.CursorShape.SizeHorCursor
        if mode in ("t", "b"):
            return Qt.CursorShape.SizeVerCursor
        if mode == "move":
            return Qt.CursorShape.SizeAllCursor
        return Qt.CursorShape.ArrowCursor

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            if self.hud.geometry().contains(pos):
                super().mousePressEvent(event)
                return
            mode = self._hit_test(pos)
            if mode is not None:
                self._drag_mode = mode
                self._drag_start_pos = pos
                self._drag_start_box = QRect(self.box)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if self._drag_mode is None:
            if not self.hud.geometry().contains(pos):
                self.setCursor(self._cursor_for_mode(self._hit_test(pos)))
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            super().mouseMoveEvent(event)
            return

        dx = pos.x() - self._drag_start_pos.x()
        dy = pos.y() - self._drag_start_pos.y()
        b = QRect(self._drag_start_box)
        keep_square = self.chk_square.isChecked() or bool(
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        )

        if self._drag_mode == "move":
            b.translate(dx, dy)
        else:
            left, top, right, bottom = b.left(), b.top(), b.right(), b.bottom()
            if "l" in self._drag_mode:
                left = min(right - self.MIN_BOX_SIZE, left + dx)
            if "r" in self._drag_mode:
                right = max(left + self.MIN_BOX_SIZE, right + dx)
            if "t" in self._drag_mode:
                top = min(bottom - self.MIN_BOX_SIZE, top + dy)
            if "b" in self._drag_mode:
                bottom = max(top + self.MIN_BOX_SIZE, bottom + dy)

            if keep_square:
                w = right - left + 1
                h = bottom - top + 1
                side = max(self.MIN_BOX_SIZE, max(w, h) if len(self._drag_mode) == 2 else (w if self._drag_mode in ("l", "r") else h))
                if "l" in self._drag_mode:
                    left = right - side + 1
                else:
                    right = left + side - 1
                if "t" in self._drag_mode:
                    top = bottom - side + 1
                else:
                    bottom = top + side - 1

            b = QRect(QPoint(left, top), QPoint(right, bottom)).normalized()

        self.box = b
        self._clamp_box()
        self._update_hud_info()
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_mode is not None:
            self._drag_mode = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        step = 5 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)

        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._confirm_calibration()
            return
        if key == Qt.Key.Key_Escape:
            self.reject()
            return

        if key == Qt.Key.Key_Left:
            if ctrl:
                self.box.setWidth(max(self.MIN_BOX_SIZE, self.box.width() - step))
            else:
                self.box.translate(-step, 0)
        elif key == Qt.Key.Key_Right:
            if ctrl:
                self.box.setWidth(self.box.width() + step)
            else:
                self.box.translate(step, 0)
        elif key == Qt.Key.Key_Up:
            if ctrl:
                self.box.setHeight(max(self.MIN_BOX_SIZE, self.box.height() - step))
            else:
                self.box.translate(0, -step)
        elif key == Qt.Key.Key_Down:
            if ctrl:
                self.box.setHeight(self.box.height() + step)
            else:
                self.box.translate(0, step)
        else:
            super().keyPressEvent(event)
            return

        if ctrl and self.chk_square.isChecked():
            side = max(
                self.MIN_BOX_SIZE,
                self.box.width()
                if key in (Qt.Key.Key_Left, Qt.Key.Key_Right)
                else self.box.height(),
            )
            self.box.setWidth(side)
            self.box.setHeight(side)

        self._clamp_box()
        self._update_hud_info()
        self.update()

    def _confirm_calibration(self) -> None:
        phys_rect = logical_rect_to_physical(self._global_box())
        self.result_phys_rect = phys_rect

        if self.chk_capture.isChecked():
            # Hide overlay cleanly before capturing unobstructed chessboard pixels
            self.hide()
            QApplication.processEvents()
            time.sleep(0.18)

            try:
                board_bgr = capture_board_physical(phys_rect)
                is_valid_start, reason = TemplateLibrary.validate_starting_board(
                    board_bgr, self.white_bottom
                )
                if not is_valid_start:
                    self.show()
                    box = QMessageBox(self)
                    box.setIcon(QMessageBox.Icon.Warning)
                    box.setWindowTitle("Papan Belum di Posisi Awal Standar")
                    box.setText(
                        f"Auto-capture template dibatalkan agar template lama tidak rusak.\n\n"
                        f"Alasan: {reason}\n\n"
                        f"Untuk mengambil template baru, pastikan game berada di posisi awal "
                        f"standar (32 bidak di baris 1, 2, 7, 8 dan tengah papan kosong)."
                    )
                    btn_rect_only = box.addButton(
                        "Simpan Area Kotak Saja", QMessageBox.ButtonRole.AcceptRole
                    )
                    box.addButton(
                        "Kembali ke Kalibrasi", QMessageBox.ButtonRole.RejectRole
                    )
                    box.exec()
                    if box.clickedButton() == btn_rect_only:
                        self.templates_captured = False
                        self.accept()
                    return

                lib = TemplateLibrary(self.templates_dir)
                lib.capture_from_starting_board(board_bgr, self.white_bottom)
                self.templates_captured = True
            except Exception as exc:
                self.show()
                QMessageBox.critical(
                    self,
                    "Gagal Auto-Capture Template",
                    f"Terjadi kesalahan saat menangkap template papan:\n{exc}",
                )
                return

        self.accept()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Dim entire desktop except the transparent interior of the 8x8 box
        dim_path = QPainterPath()
        dim_path.addRect(0.0, 0.0, float(self.width()), float(self.height()))
        hole_path = QPainterPath()
        hole_path.addRect(
            float(self.box.x()),
            float(self.box.y()),
            float(self.box.width()),
            float(self.box.height()),
        )
        painter.fillPath(dim_path.subtracted(hole_path), QColor(10, 14, 22, 135))

        # Outer border of the 8x8 board
        border_pen = QPen(QColor(0, 212, 255, 240), 2.5)
        painter.setPen(border_pen)
        painter.drawRect(self.box)

        # Internal 8x8 grid lines
        grid_pen = QPen(QColor(0, 212, 255, 145), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(grid_pen)
        bx, by, bw, bh = self.box.x(), self.box.y(), self.box.width(), self.box.height()
        for i in range(1, 8):
            gx = bx + int(round(i * bw / 8.0))
            gy = by + int(round(i * bh / 8.0))
            painter.drawLine(gx, by, gx, by + bh)
            painter.drawLine(bx, gy, bx + bw, gy)

        # Coordinate labels (files a-h at bottom edge, ranks 1-8 at left edge)
        files = "abcdefgh" if self.white_bottom else "hgfedcba"
        ranks = "87654321" if self.white_bottom else "12345678"
        font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(255, 235, 130, 235))

        for i in range(8):
            cx = bx + int(round((i + 0.5) * bw / 8.0))
            cy = by + int(round((i + 0.5) * bh / 8.0))
            painter.drawText(cx - 8, by + bh + 16, files[i])
            painter.drawText(bx - 18, cy + 5, ranks[i])

        # Corner resize handles
        handle_size = 10
        half = handle_size // 2
        painter.setPen(QPen(QColor(15, 23, 42), 1.5))
        painter.setBrush(QColor(56, 189, 248))
        for corner in (
            self.box.topLeft(),
            self.box.topRight(),
            self.box.bottomLeft(),
            self.box.bottomRight(),
        ):
            painter.drawRect(corner.x() - half, corner.y() - half, handle_size, handle_size)

        painter.end()
