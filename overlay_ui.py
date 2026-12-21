"""Transparent, click-through PySide6 overlay window, classification legend, and control bar.

Features:
- Click-through & always-on-top window flags with WA_TranslucentBackground.
- Win32 `SetWindowDisplayAffinity(hwnd, 0x00000011)` (`WDA_EXCLUDEFROMCAPTURE`) to prevent
  screen-capture feedback loops with `mss`.
- Automatic physical-to-logical DPI scaling alignment with `mss`.
- Color-coded arrows & badges per move classification (Chess.com-inspired Indonesian palette):
  * Brilian (!!)       : Cyan / Teal Terang
  * Bagus (!)          : Biru
  * Terbaik (★)        : Hijau Tua
  * Sangat Baik (✓)    : Hijau Muda
  * Baik (●)           : Hijau Sage
  * Tricky (!?)        : Ungu
  * Kurang Akurat (?!) : Kuning
  * Kesalahan (?)      : Oranye
  * Blunder (??)       : Merah
- Smooth L-shaped knight arrows (2 squares along longer axis + 1 square turn with `quadTo`).
- Crisp dark rim around arrows so green/yellow arrows stay vivid on green/light boards.
- Dark semi-transparent pill badges (`rgba(24,24,28,232)`) with colored circular icon badge,
  percentage + Indonesian classification label, overlap avoidance, and board-edge clamping.
- Compact draggable floating mini control bar with toggleable color legend & hotkeys F2-F8.
"""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Optional

import chess
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from calibration import physical_rect_to_logical
from engine_analyzer import (
    CLASSIFICATION_META,
    AnalysisResult,
    CoachFeedback,
    MoveCandidate,
)
from vision import square_to_grid

# Win32 constants
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000


def apply_exclude_from_capture(widget: QWidget) -> bool:
    """Apply Win32 WDA_EXCLUDEFROMCAPTURE so `mss` never sees this overlay window."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        result = ctypes.windll.user32.SetWindowDisplayAffinity(
            hwnd, WDA_EXCLUDEFROMCAPTURE
        )
        return bool(result)
    except Exception:
        return False


def apply_win32_click_through(widget: QWidget) -> bool:
    """Reinforce click-through and no-activate styles at the Win32 HWND level."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        user32 = ctypes.windll.user32
        get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        ex_style = int(get_style(hwnd, GWL_EXSTYLE))
        new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
        set_style(hwnd, GWL_EXSTYLE, new_style)
        return True
    except Exception:
        return False


# Unified 9-class palette: (arrow_fill, accent_badge_color, icon_fg_color)
CLASSIFICATION_COLORS: dict[str, tuple[QColor, QColor, QColor]] = {
    "Brilliant": (
        QColor(26, 198, 178, 215),  # Cyan / Teal Terang
        QColor(38, 218, 196, 255),
        QColor(12, 24, 28, 255),
    ),
    "Great": (
        QColor(64, 145, 245, 215),  # Biru (Langkah Bagus!)
        QColor(88, 166, 255, 255),
        QColor(255, 255, 255, 255),
    ),
    "Best": (
        QColor(28, 138, 56, 220),  # Hijau Tua (Terbaik ★)
        QColor(34, 166, 68, 255),
        QColor(255, 255, 255, 255),
    ),
    "Excellent": (
        QColor(136, 220, 74, 210),  # Hijau Muda (Sangat Baik ✓)
        QColor(148, 232, 86, 255),
        QColor(16, 36, 12, 255),
    ),
    "Good": (
        QColor(145, 180, 122, 200),  # Hijau Sage / Zaitun (Baik)
        QColor(164, 198, 140, 255),
        QColor(18, 30, 16, 255),
    ),
    "Tricky": (
        QColor(142, 94, 250, 215),  # Ungu (Tricky !?)
        QColor(162, 120, 255, 255),
        QColor(255, 255, 255, 255),
    ),
    "Inaccuracy": (
        QColor(245, 198, 42, 212),  # Kuning (Kurang Akurat ?!)
        QColor(250, 208, 60, 255),
        QColor(28, 22, 8, 255),
    ),
    "Mistake": (
        QColor(242, 136, 36, 215),  # Oranye (Kesalahan ?)
        QColor(251, 148, 52, 255),
        QColor(255, 255, 255, 255),
    ),
    "Blunder": (
        QColor(228, 54, 50, 220),  # Merah (Blunder ??)
        QColor(244, 72, 68, 255),
        QColor(255, 255, 255, 255),
    ),
}

CLASSIFICATION_ORDER: tuple[str, ...] = (
    "Brilliant",
    "Great",
    "Best",
    "Excellent",
    "Good",
    "Tricky",
    "Inaccuracy",
    "Mistake",
    "Blunder",
)

ARROW_RIM_COLOR = QColor(14, 18, 26, 155)
PILL_BG_COLOR = QColor(22, 24, 30, 232)
PILL_TEXT_COLOR = QColor(248, 250, 252, 255)


def _draw_badge_icon(
    painter: QPainter,
    circle_rect: QRectF,
    icon_token: str,
    bg_color: QColor,
    fg_color: QColor,
) -> None:
    """Draw a crisp colored circular classification icon (vector star/check/dot or symbol)."""
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(bg_color))
    painter.drawEllipse(circle_rect)

    cx = circle_rect.center().x()
    cy = circle_rect.center().y()
    r = circle_rect.width() * 0.5

    if icon_token == "STAR":
        # Crisp 5-pointed vector star (zero Unicode font dependency)
        outer_r = r * 0.68
        inner_r = r * 0.30
        pts: list[QPointF] = []
        for i in range(10):
            angle = -math.pi / 2.0 + i * (math.pi / 5.0)
            rad = outer_r if i % 2 == 0 else inner_r
            pts.append(QPointF(cx + math.cos(angle) * rad, cy + math.sin(angle) * rad))
        painter.setBrush(QBrush(fg_color))
        painter.drawPolygon(QPolygonF(pts))
    elif icon_token == "✓":
        # Crisp vector checkmark
        path = QPainterPath()
        path.moveTo(cx - r * 0.42, cy + r * 0.04)
        path.lineTo(cx - r * 0.10, cy + r * 0.36)
        path.lineTo(cx + r * 0.46, cy - r * 0.32)
        pen = QPen(
            fg_color,
            max(1.8, r * 0.28),
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    elif icon_token == "●":
        # Crisp solid inner ring/dot for Good (Baik)
        dot_r = r * 0.34
        painter.setBrush(QBrush(fg_color))
        painter.drawEllipse(QPointF(cx, cy), dot_r, dot_r)
    else:
        # Symbolic text: !!, !, !?, ?!, ?, ??
        font_px = max(8, int(round(circle_rect.height() * (0.58 if len(icon_token) == 2 else 0.68))))
        font = QFont("Segoe UI")
        font.setPixelSize(font_px)
        font.setWeight(QFont.Weight.ExtraBold)
        painter.setFont(font)
        painter.setPen(fg_color)
        painter.drawText(circle_rect, Qt.AlignmentFlag.AlignCenter, icon_token)

    painter.restore()


class ChessOverlayWindow(QWidget):
    """Click-through transparent window aligned directly over the 8x8 chess board."""

    def __init__(self, white_bottom: bool = True) -> None:
        super().__init__(None)
        self.white_bottom = white_bottom
        self._paused = False
        self._phys_rect: Optional[dict[str, int]] = None

        self._analysis: Optional[AnalysisResult] = None
        self._coach_feedback: Optional[CoachFeedback] = None
        self._display_affinity_ok: bool = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_win32_click_through(self)
        self._display_affinity_ok = apply_exclude_from_capture(self)

    @property
    def display_affinity_ok(self) -> bool:
        return self._display_affinity_ok

    def set_board_physical_rect(self, phys_rect: dict[str, int]) -> None:
        """Align overlay geometry cleanly to physical board rect using Windows DPI scaling."""
        self._phys_rect = dict(phys_rect)
        logical_rect = physical_rect_to_logical(phys_rect)
        self.setGeometry(logical_rect)
        if self.isVisible():
            apply_win32_click_through(self)
            self._display_affinity_ok = apply_exclude_from_capture(self)
        self.update()

    def set_orientation(self, white_bottom: bool) -> None:
        self.white_bottom = white_bottom
        self.update()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self.hide()
        elif self._phys_rect is not None:
            self.show()
            apply_win32_click_through(self)
            self._display_affinity_ok = apply_exclude_from_capture(self)
        self.update()

    def set_analysis_result(self, result: Optional[AnalysisResult]) -> None:
        """Display Live Advisor arrows and classification percentage pills."""
        self._coach_feedback = None
        self._analysis = result
        self.update()

    def set_coach_feedback(self, feedback: Optional[CoachFeedback]) -> None:
        """Display Live Coach move evaluation badge and optional correction arrow."""
        self._analysis = None
        self._coach_feedback = feedback
        self.update()

    def clear_overlay(self) -> None:
        """Clear all arrows and badges while keeping the overlay aligned."""
        self._analysis = None
        self._coach_feedback = None
        self.update()

    # -----------------------------------------------------------------------
    # Geometry & color helpers
    # -----------------------------------------------------------------------

    def _square_size(self) -> tuple[float, float]:
        return self.width() / 8.0, self.height() / 8.0

    def _grid_center(self, row: int, col: int) -> QPointF:
        sq_w, sq_h = self._square_size()
        return QPointF((col + 0.5) * sq_w, (row + 0.5) * sq_h)

    def _move_grid_endpoints(
        self, move_uci: str
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        move = chess.Move.from_uci(move_uci)
        src = square_to_grid(move.from_square, self.white_bottom)
        dst = square_to_grid(move.to_square, self.white_bottom)
        return src, dst

    @staticmethod
    def _candidate_style(cand: MoveCandidate) -> tuple[QColor, QColor, QColor]:
        """Return (arrow_fill, accent_border_and_circle, icon_fg) by move classification."""
        return CLASSIFICATION_COLORS.get(cand.label, CLASSIFICATION_COLORS["Best"])

    # -----------------------------------------------------------------------
    # Drawing primitives (arrows, knight L-paths, and icon+text pill badges)
    # -----------------------------------------------------------------------

    def _draw_arrow(
        self,
        painter: QPainter,
        move_uci: str,
        fill_color: QColor,
        scale_factor: float = 1.0,
    ) -> QPointF:
        """Draw a straight or L-shaped knight arrow and return its destination center."""
        (r1, c1), (r2, c2) = self._move_grid_endpoints(move_uci)
        sq_w, sq_h = self._square_size()
        sq_min = min(sq_w, sq_h)

        start = self._grid_center(r1, c1)
        end = self._grid_center(r2, c2)

        shaft_w = max(4.5, sq_min * 0.165 * scale_factor)
        head_len = max(11.0, sq_min * 0.36 * scale_factor)
        head_half_w = max(8.5, sq_min * 0.25 * scale_factor)

        dc = c2 - c1
        dr = r2 - r1
        is_knight_jump = (abs(dc), abs(dr)) in ((1, 2), (2, 1))

        if is_knight_jump:
            self._draw_knight_arrow(
                painter,
                r1,
                c1,
                r2,
                c2,
                start,
                end,
                fill_color,
                shaft_w,
                head_len,
                head_half_w,
                sq_min,
            )
        else:
            self._draw_straight_arrow(
                painter,
                start,
                end,
                fill_color,
                shaft_w,
                head_len,
                head_half_w,
                sq_min,
            )

        return end

    def _draw_straight_arrow(
        self,
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        color: QColor,
        shaft_w: float,
        head_len: float,
        head_half_w: float,
        sq_min: float,
    ) -> None:
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return

        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux

        tail_trim = min(sq_min * 0.18, dist * 0.25)
        tail = QPointF(start.x() + ux * tail_trim, start.y() + uy * tail_trim)

        effective_head_len = min(head_len, dist * 0.55)
        base = QPointF(
            end.x() - ux * effective_head_len,
            end.y() - uy * effective_head_len,
        )
        half_shaft = shaft_w * 0.5

        poly = QPolygonF(
            [
                QPointF(tail.x() + px * half_shaft, tail.y() + py * half_shaft),
                QPointF(base.x() + px * half_shaft, base.y() + py * half_shaft),
                QPointF(base.x() + px * head_half_w, base.y() + py * head_half_w),
                end,
                QPointF(base.x() - px * head_half_w, base.y() - py * head_half_w),
                QPointF(base.x() - px * half_shaft, base.y() - py * half_shaft),
                QPointF(tail.x() - px * half_shaft, tail.y() - py * half_shaft),
            ]
        )

        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()

        painter.save()
        # Subtle dark rim keeps green/yellow arrows sharp even on green/light squares
        painter.setPen(QPen(ARROW_RIM_COLOR, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QBrush(color))
        painter.drawPath(path)
        painter.restore()

    def _draw_knight_arrow(
        self,
        painter: QPainter,
        r1: int,
        c1: int,
        r2: int,
        c2: int,
        start: QPointF,
        end: QPointF,
        color: QColor,
        shaft_w: float,
        head_len: float,
        head_half_w: float,
        sq_min: float,
    ) -> None:
        """Draw L-shaped knight arrow: 2 squares first along longer axis, then 1 square turn."""
        dc = c2 - c1
        dr = r2 - r1

        if abs(dc) == 2:
            corner = self._grid_center(r1, c2)
        else:
            corner = self._grid_center(r2, c1)

        v1x, v1y = corner.x() - start.x(), corner.y() - start.y()
        len1 = math.hypot(v1x, v1y)
        v2x, v2y = end.x() - corner.x(), end.y() - corner.y()
        len2 = math.hypot(v2x, v2y)
        if len1 < 1e-3 or len2 < 1e-3:
            return

        u1x, u1y = v1x / len1, v1y / len1
        u2x, u2y = v2x / len2, v2y / len2
        p2x, p2y = -u2y, u2x

        tail_trim = min(sq_min * 0.18, len1 * 0.25)
        tail = QPointF(start.x() + u1x * tail_trim, start.y() + u1y * tail_trim)

        effective_head_len = min(head_len, len2 * 0.45)
        head_base = QPointF(
            end.x() - u2x * effective_head_len,
            end.y() - u2y * effective_head_len,
        )

        max_rad = min(len1 - tail_trim - 2.0, len2 - effective_head_len - 2.0)
        rad = max(2.0, min(sq_min * 0.30, max_rad))

        before_corner = QPointF(corner.x() - u1x * rad, corner.y() - u1y * rad)
        after_corner = QPointF(corner.x() + u2x * rad, corner.y() + u2y * rad)

        shaft_path = QPainterPath()
        shaft_path.moveTo(tail)
        shaft_path.lineTo(before_corner)
        shaft_path.quadTo(corner, after_corner)
        shaft_path.lineTo(head_base)

        head_poly = QPolygonF(
            [
                QPointF(head_base.x() + p2x * head_half_w, head_base.y() + p2y * head_half_w),
                end,
                QPointF(head_base.x() - p2x * head_half_w, head_base.y() - p2y * head_half_w),
            ]
        )

        painter.save()
        # Subtle dark outer rim behind shaft + head for high contrast on green squares
        rim_pen = QPen(ARROW_RIM_COLOR, shaft_w + 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(rim_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(shaft_path)

        pen = QPen(color, shaft_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(shaft_path)

        painter.setPen(QPen(ARROW_RIM_COLOR, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QBrush(color))
        painter.drawPolygon(head_poly)
        painter.restore()

    def _draw_pill_badge(
        self,
        painter: QPainter,
        dest_center: QPointF,
        cand: MoveCandidate,
        accent_color: QColor,
        icon_fg: QColor,
        placed_rects: list[QRectF],
        prefix: str = "",
    ) -> None:
        """Draw dark semi-transparent pill with circular classification icon + '% Label'."""
        sq_w, sq_h = self._square_size()
        sq_min = min(sq_w, sq_h)

        label_text = cand.label_id if sq_min >= 58.0 else cand.short_label_id
        text = f"{prefix}{cand.metric_text} {label_text}"

        font_px = max(10, min(14, int(round(sq_min * 0.175))))
        font = QFont("Segoe UI")
        font.setPixelSize(font_px)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)

        fm = QFontMetricsF(font)
        text_w = fm.horizontalAdvance(text)
        text_h = fm.height()

        pad_y = max(3.0, sq_min * 0.045)
        pill_h = max(20.0, text_h + 2.0 * pad_y)
        icon_d = pill_h - 4.0
        pad_left = 3.0
        gap_icon_text = 5.0
        pad_right = max(7.0, sq_min * 0.095)
        pill_w = pad_left + icon_d + gap_icon_text + text_w + pad_right

        margin = 4.0
        max_x = max(margin, self.width() - pill_w - margin)
        max_y = max(margin, self.height() - pill_h - margin)

        offsets = [
            (sq_w * 0.28, -sq_h * 0.40),
            (-sq_w * 0.28, -sq_h * 0.40),
            (sq_w * 0.28, sq_h * 0.40),
            (-sq_w * 0.28, sq_h * 0.40),
            (0.0, -sq_h * 0.52),
            (0.0, sq_h * 0.52),
            (sq_w * 0.55, 0.0),
            (-sq_w * 0.55, 0.0),
            (0.0, -sq_h * 0.85),
            (0.0, sq_h * 0.85),
        ]

        chosen_rect: Optional[QRectF] = None
        for ox, oy in offsets:
            cx = dest_center.x() + ox
            cy = dest_center.y() + oy
            x = max(margin, min(max_x, cx - pill_w * 0.5))
            y = max(margin, min(max_y, cy - pill_h * 0.5))
            cand_rect = QRectF(x, y, pill_w, pill_h)
            if not any(cand_rect.intersects(r.adjusted(-2, -2, 2, 2)) for r in placed_rects):
                chosen_rect = cand_rect
                break

        if chosen_rect is None:
            x = max(margin, min(max_x, dest_center.x() + sq_w * 0.28 - pill_w * 0.5))
            y = max(margin, min(max_y, dest_center.y() - sq_h * 0.40 - pill_h * 0.5))
            chosen_rect = QRectF(x, y, pill_w, pill_h)

        placed_rects.append(chosen_rect)

        painter.save()
        radius = pill_h * 0.5
        painter.setBrush(QBrush(PILL_BG_COLOR))
        painter.setPen(QPen(accent_color, 1.8))
        painter.drawRoundedRect(chosen_rect, radius, radius)

        # Colored circular classification badge on the left inside the pill
        circle_rect = QRectF(
            chosen_rect.x() + pad_left,
            chosen_rect.y() + (pill_h - icon_d) * 0.5,
            icon_d,
            icon_d,
        )
        _draw_badge_icon(painter, circle_rect, cand.badge_icon, accent_color, icon_fg)

        # Percentage + Indonesian classification text
        text_rect = QRectF(
            circle_rect.right() + gap_icon_text,
            chosen_rect.y(),
            text_w + 2.0,
            pill_h,
        )
        painter.setFont(font)
        painter.setPen(PILL_TEXT_COLOR)
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )
        painter.restore()

    def _draw_square_highlight(
        self,
        painter: QPainter,
        square: chess.Square,
        accent_color: QColor,
    ) -> None:
        """Draw a framed highlight on a square (used for Live Coach played move)."""
        row, col = square_to_grid(square, self.white_bottom)
        sq_w, sq_h = self._square_size()
        rect = QRectF(col * sq_w + 2.0, row * sq_h + 2.0, sq_w - 4.0, sq_h - 4.0)

        fill = QColor(accent_color)
        fill.setAlpha(45)
        painter.save()
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(accent_color, 2.6))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.restore()

    # -----------------------------------------------------------------------
    # Qt Paint Event
    # -----------------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        if self._paused or self.width() < 16 or self.height() < 16:
            return
        if self._analysis is None and self._coach_feedback is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        placed_badges: list[QRectF] = []

        if self._analysis is not None and self._analysis.candidates:
            # Draw lower-priority arrows first so #1 is always crisply on top
            candidates = list(self._analysis.candidates)
            draw_order = sorted(
                candidates,
                key=lambda c: (0 if c.rank == 1 else (1 if c.is_tricky else c.rank)),
                reverse=True,
            )

            badge_queue: list[tuple[QPointF, MoveCandidate, QColor, QColor]] = []
            for cand in draw_order:
                fill_color, accent_color, icon_fg = self._candidate_style(cand)
                scale = 1.08 if cand.rank == 1 else (0.95 if cand.rank == 2 else 0.88)
                dest_pt = self._draw_arrow(painter, cand.move_uci, fill_color, scale_factor=scale)
                badge_queue.append((dest_pt, cand, accent_color, icon_fg))

            # Draw badges front-to-back (so #1 claims prime position first)
            for dest_pt, cand, accent_color, icon_fg in reversed(badge_queue):
                self._draw_pill_badge(painter, dest_pt, cand, accent_color, icon_fg, placed_badges)

        elif self._coach_feedback is not None:
            fb = self._coach_feedback
            played = fb.played_move
            played_fill, played_accent, played_fg = self._candidate_style(played)

            played_move_obj = chess.Move.from_uci(played.move_uci)
            self._draw_square_highlight(painter, played_move_obj.to_square, played_accent)
            played_dest = self._draw_arrow(painter, played.move_uci, played_fill, scale_factor=0.92)

            correction_dest: Optional[QPointF] = None
            corr_accent, corr_fg = played_accent, played_fg
            if fb.show_correction and fb.best_move is not None:
                corr_fill, corr_accent, corr_fg = self._candidate_style(fb.best_move)
                correction_dest = self._draw_arrow(
                    painter, fb.best_move.move_uci, corr_fill, scale_factor=1.08
                )

            self._draw_pill_badge(
                painter,
                played_dest,
                played,
                played_accent,
                played_fg,
                placed_badges,
            )
            if correction_dest is not None and fb.best_move is not None:
                self._draw_pill_badge(
                    painter,
                    correction_dest,
                    fb.best_move,
                    corr_accent,
                    corr_fg,
                    placed_badges,
                )

        painter.end()


# ---------------------------------------------------------------------------
# Compact Floating Color Legend Popup
# ---------------------------------------------------------------------------

class _LegendDotWidget(QWidget):
    """Renders a single circular classification badge inside the legend popup."""

    def __init__(self, icon_token: str, bg: QColor, fg: QColor, size: int = 20) -> None:
        super().__init__()
        self._token = icon_token
        self._bg = bg
        self._fg = fg
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        _draw_badge_icon(
            painter,
            QRectF(1.0, 1.0, float(self.width() - 2), float(self.height() - 2)),
            self._token,
            self._bg,
            self._fg,
        )
        painter.end()


class LegendPopupWidget(QWidget):
    """Toggleable color legend explaining all 9 arrow & badge classifications."""

    DESCRIPTIONS: dict[str, str] = {
        "Brilliant": "Pengorbanan tepat (EP loss <= 2%)",
        "Great": "Satu-satunya langkah unggul jauh",
        "Best": "Langkah terbaik engine (0% loss)",
        "Excellent": "Hampir setara terbaik (<= 2% loss)",
        "Good": "Langkah solid (<= 5% loss)",
        "Tricky": "Langkah jebakan (lawan mudah salah)",
        "Inaccuracy": "Kurang akurat (<= 10% loss)",
        "Mistake": "Kesalahan cukup besar (<= 20% loss)",
        "Blunder": "Blunder fatal (> 20% loss)",
    }

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._build_ui()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_exclude_from_capture(self)

    def _build_ui(self) -> None:
        card = QWidget(self)
        card.setObjectName("legendCard")
        card.setStyleSheet(
            """
            QWidget#legendCard {
                background-color: rgba(20, 22, 28, 242);
                border: 1px solid rgba(100, 116, 139, 175);
                border-radius: 10px;
            }
            QLabel {
                color: #E2E8F0;
                font-family: 'Segoe UI';
                font-size: 11px;
                background: transparent;
                border: none;
            }
            """
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(card)

        root = QVBoxLayout(card)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        title = QLabel("<b>Indikator Warna Panah & Langkah</b>")
        title.setStyleSheet("color: #F8FAFC; font-size: 12px;")
        root.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)

        for row_idx, key in enumerate(CLASSIFICATION_ORDER):
            full_id, _, token = CLASSIFICATION_META[key]
            _, accent, fg = CLASSIFICATION_COLORS[key]
            dot = _LegendDotWidget(token, accent, fg, size=20)

            lbl_name = QLabel(f"<b>{full_id}</b>")
            lbl_name.setStyleSheet(f"color: {accent.name()}; font-weight: 700;")

            lbl_desc = QLabel(self.DESCRIPTIONS[key])
            lbl_desc.setStyleSheet("color: #CBD5E1;")

            grid.addWidget(dot, row_idx, 0)
            grid.addWidget(lbl_name, row_idx, 1)
            grid.addWidget(lbl_desc, row_idx, 2)

        root.addLayout(grid)
        self.adjustSize()


# ---------------------------------------------------------------------------
# Mini Floating Control Bar (F2 - F8 + Legend + Status)
# ---------------------------------------------------------------------------

class ControlBarWidget(QWidget):
    """Compact draggable floating HUD mirroring hotkeys F2-F8 without stealing focus."""

    flip_requested = Signal()
    mode_toggle_requested = Signal()
    calibrate_requested = Signal()
    reset_requested = Signal()
    pause_toggle_requested = Signal()
    quit_requested = Signal()

    def __init__(self) -> None:
        super().__init__(None)
        self._drag_offset: Optional[QPoint] = None
        self._legend = LegendPopupWidget()

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._build_ui()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_exclude_from_capture(self)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._legend.hide()

    def closeEvent(self, event) -> None:
        self._legend.close()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        container = QWidget(self)
        container.setObjectName("barContainer")
        container.setStyleSheet(
            """
            QWidget#barContainer {
                background-color: rgba(20, 22, 28, 234);
                border: 1px solid rgba(56, 189, 248, 150);
                border-radius: 10px;
            }
            QLabel {
                color: #E2E8F0;
                font-family: 'Segoe UI';
                font-size: 11px;
                background: transparent;
                border: none;
            }
            QPushButton {
                background-color: rgba(42, 47, 60, 220);
                color: #F8FAFC;
                border: 1px solid rgba(100, 116, 139, 140);
                border-radius: 6px;
                padding: 4px 8px;
                font-family: 'Segoe UI';
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(56, 189, 248, 90);
                border-color: #38BDF8;
            }
            QPushButton#quitBtn {
                background-color: rgba(127, 29, 29, 200);
                border-color: rgba(239, 68, 68, 170);
                padding: 4px 7px;
            }
            QPushButton#quitBtn:hover {
                background-color: rgba(185, 28, 28, 230);
            }
            """
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(container)

        layout = QHBoxLayout(container)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(6)

        self.lbl_status = QLabel("Advisor | Putih | Aktif")
        self.lbl_status.setMinimumWidth(165)
        layout.addWidget(self.lbl_status)

        btn_flip = QPushButton("F2 Flip")
        btn_flip.setToolTip("Balik orientasi papan (Putih / Hitam di bawah)")
        btn_flip.clicked.connect(self.flip_requested.emit)
        layout.addWidget(btn_flip)

        btn_mode = QPushButton("F3 Mode")
        btn_mode.setToolTip("Ganti Live Advisor / Live Coach")
        btn_mode.clicked.connect(self.mode_toggle_requested.emit)
        layout.addWidget(btn_mode)

        btn_cal = QPushButton("F4 Kalib")
        btn_cal.setToolTip("Kalibrasi ulang kotak papan & template bidak")
        btn_cal.clicked.connect(self.calibrate_requested.emit)
        layout.addWidget(btn_cal)

        btn_reset = QPushButton("F5 Reset")
        btn_reset.setToolTip("Reset permainan ke posisi awal baru")
        btn_reset.clicked.connect(self.reset_requested.emit)
        layout.addWidget(btn_reset)

        self.btn_pause = QPushButton("F6 Pause")
        self.btn_pause.setToolTip("Pause / sembunyikan overlay")
        self.btn_pause.clicked.connect(self.pause_toggle_requested.emit)
        layout.addWidget(self.btn_pause)

        btn_legend = QPushButton("Warna")
        btn_legend.setToolTip("Tampilkan / sembunyikan legenda 9 warna klasifikasi langkah")
        btn_legend.clicked.connect(self._toggle_legend)
        layout.addWidget(btn_legend)

        btn_quit = QPushButton("✕ Keluar")
        btn_quit.setObjectName("quitBtn")
        btn_quit.setToolTip("Matikan engine Stockfish & keluar dari aplikasi (F8)")
        btn_quit.clicked.connect(self.quit_requested.emit)
        layout.addWidget(btn_quit)

        self.adjustSize()

    def _toggle_legend(self) -> None:
        if self._legend.isVisible():
            self._legend.hide()
            return
        self._legend.adjustSize()
        lx = self.x() + max(0, self.width() - self._legend.width())
        ly = self.y() + self.height() + 6
        self._legend.move(max(8, lx), max(8, ly))
        self._legend.show()
        self._legend.raise_()

    def update_status(
        self,
        mode: str,
        white_bottom: bool,
        paused: bool,
        note: str = "",
    ) -> None:
        mode_str = "Advisor" if mode == "advisor" else "Coach"
        side_str = "Putih" if white_bottom else "Hitam"
        state_str = "Paused" if paused else "Aktif"
        extra = f" · {note}" if note else ""
        self.lbl_status.setText(f"<b>{mode_str}</b> | {side_str} | {state_str}{extra}")
        self.btn_pause.setText("F6 Resume" if paused else "F6 Pause")
        self.adjustSize()

    def position_near_board(self, phys_rect: dict[str, int]) -> None:
        """Place the mini control bar neatly just above (or below) the calibrated board."""
        logical_board = physical_rect_to_logical(phys_rect)
        self.adjustSize()
        x = logical_board.x() + (logical_board.width() - self.width()) // 2
        y = logical_board.y() - self.height() - 10
        if y < 8:
            y = logical_board.bottom() + 10
        self.move(max(8, x), max(8, y))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
        super().mouseReleaseEvent(event)
