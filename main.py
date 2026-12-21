"""Entry point for the Windows Real-Time Chess Engine Overlay application.

Coordinates:
- `config.json` loading and first-run Stockfish binary file picker.
- Global hotkeys (`F2`-`F6`) via `pynput` bridged safely to the PySide6 main thread.
- `VisionWorker` (screen capture + OpenCV + python-chess tracker) and
  `AnalysisWorker` (Stockfish 2-stage progressive analysis & Live Coach grading).
- `ChessOverlayWindow` (click-through transparent arrow/badge renderer) and
  `ControlBarWidget` (compact draggable floating toolbar).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

import chess
from pynput import keyboard
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMenu,
    QMessageBox,
    QStyle,
    QSystemTrayIcon,
)

from calibration import (
    BASE_DIR,
    AppConfig,
    CalibrationOverlay,
    load_config,
    save_config,
)
from engine_analyzer import AnalysisResult, CoachFeedback
from overlay_ui import ChessOverlayWindow, ControlBarWidget
from vision import TemplateLibrary
from worker import AnalysisWorker, VisionWorker

LOG_FILE = BASE_DIR / "overlay.log"
ICON_FILE = BASE_DIR / "assets" / "chess_overlay.ico"


def _configure_logging() -> logging.Logger:
    """Configure file (+ optional console) logging safe for pythonw.exe without stdout/stderr."""
    logger = logging.getLogger("chess_overlay")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    try:
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:
        pass

    if sys.stderr is not None:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    return logger


logger = _configure_logging()


class HotkeyBridge(QObject):
    """Listens for global F2-F6 & F8 hotkeys via pynput and forwards them as Qt signals."""

    f2_pressed = Signal()
    f3_pressed = Signal()
    f4_pressed = Signal()
    f5_pressed = Signal()
    f6_pressed = Signal()
    f8_pressed = Signal()

    DEBOUNCE_SEC = 0.25

    def __init__(self) -> None:
        super().__init__()
        self._listener: Optional[keyboard.Listener] = None
        self._last_fired: dict[object, float] = {}

    def start(self) -> None:
        if self._listener is not None:
            return
        self._listener = keyboard.Listener(on_press=self._on_key_press)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    def _on_key_press(self, key: object) -> None:
        signal_map = {
            keyboard.Key.f2: self.f2_pressed,
            keyboard.Key.f3: self.f3_pressed,
            keyboard.Key.f4: self.f4_pressed,
            keyboard.Key.f5: self.f5_pressed,
            keyboard.Key.f6: self.f6_pressed,
            keyboard.Key.f8: self.f8_pressed,
        }
        sig = signal_map.get(key)
        if sig is None:
            return

        now = time.monotonic()
        last = self._last_fired.get(key, 0.0)
        if (now - last) < self.DEBOUNCE_SEC:
            return
        self._last_fired[key] = now
        sig.emit()


class SingleInstanceGuard:
    """Win32 named mutex preventing duplicate stacked overlay & Stockfish processes."""

    ERROR_ALREADY_EXISTS = 183

    def __init__(self, name: str = "Local\\RealTimeChessEngineOverlay_SingleInstance") -> None:
        self._name = name
        self._handle: Optional[int] = None

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return True
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, self._name)
        if not handle:
            return True
        last_err = kernel32.GetLastError()
        if last_err == self.ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = int(handle)
        return True

    def release(self) -> None:
        if self._handle and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


class ChessOverlayController(QObject):
    """Main application controller wiring UI, hotkeys, vision worker, and engine worker."""

    def __init__(self, app: QApplication, config: AppConfig) -> None:
        super().__init__()
        self.app = app
        self.cfg = config

        self._paused: bool = False
        self._calibrating: bool = False
        self._shutting_down: bool = False
        self._current_fen: str = chess.STARTING_FEN
        self._last_move_uci: Optional[str] = None
        self._status_note: str = "Menunggu..."

        # UI components
        self.overlay = ChessOverlayWindow(white_bottom=self.cfg.white_bottom)
        self.control_bar = ControlBarWidget()
        self.tray_icon: Optional[QSystemTrayIcon] = None
        self._setup_system_tray()

        # Background threads
        self.vision_worker = VisionWorker(
            templates_dir=self.cfg.resolved_templates_dir(),
            board_rect=self.cfg.board_rect,
            white_bottom=self.cfg.white_bottom,
            debounce_ms=self.cfg.debounce_ms,
            capture_fps=self.cfg.capture_fps,
        )
        self.analysis_worker = AnalysisWorker(
            stockfish_path=self.cfg.resolved_stockfish_path(),
            threads=self.cfg.engine_threads,
            hash_mb=self.cfg.engine_hash_mb,
            stage1_time=self.cfg.stage1_time_sec,
            stage2_time=self.cfg.stage2_time_sec,
        )

        # Global hotkeys
        self.hotkeys = HotkeyBridge()

        self._connect_signals()

    def _connect_signals(self) -> None:
        # Global hotkeys F2-F6 & F8 (Quit)
        self.hotkeys.f2_pressed.connect(self.on_flip_orientation)
        self.hotkeys.f3_pressed.connect(self.on_toggle_mode)
        self.hotkeys.f4_pressed.connect(self.on_recalibrate)
        self.hotkeys.f5_pressed.connect(self.on_reset_game)
        self.hotkeys.f6_pressed.connect(self.on_toggle_pause)
        self.hotkeys.f8_pressed.connect(self.request_quit)

        # Floating control bar buttons
        self.control_bar.flip_requested.connect(self.on_flip_orientation)
        self.control_bar.mode_toggle_requested.connect(self.on_toggle_mode)
        self.control_bar.calibrate_requested.connect(self.on_recalibrate)
        self.control_bar.reset_requested.connect(self.on_reset_game)
        self.control_bar.pause_toggle_requested.connect(self.on_toggle_pause)
        self.control_bar.quit_requested.connect(self.request_quit)

        # Vision worker signals
        self.vision_worker.position_changed.connect(self._on_position_changed)
        self.vision_worker.status_changed.connect(self._on_status_note)
        self.vision_worker.error_occurred.connect(self._on_worker_error)

        # Engine worker signals
        self.analysis_worker.stage1_ready.connect(self._on_analysis_ready)
        self.analysis_worker.stage2_ready.connect(self._on_analysis_ready)
        self.analysis_worker.coach_feedback_ready.connect(self._on_coach_feedback_ready)
        self.analysis_worker.engine_error.connect(self._on_worker_error)

        # Graceful shutdown
        self.app.aboutToQuit.connect(self.shutdown)

    def start(self) -> None:
        """Start workers, hotkeys, and UI; auto-open calibration if unconfigured."""
        self.analysis_worker.start()
        self.vision_worker.start()
        self.hotkeys.start()

        tmpl_lib = TemplateLibrary(self.cfg.resolved_templates_dir())
        templates_ok = tmpl_lib.load() and tmpl_lib.is_healthy()
        if self.cfg.board_rect is not None and templates_ok:
            self.overlay.set_board_physical_rect(self.cfg.board_rect)
            self.overlay.show()
            self.control_bar.position_near_board(self.cfg.board_rect)
            self.control_bar.show()
            self._refresh_status_bar("Siap")
            self._trigger_position_analysis()
        else:
            self.control_bar.move(24, 24)
            self.control_bar.show()
            self._refresh_status_bar("Kalibrasi awal...")
            QTimer.singleShot(150, self.on_recalibrate)

    def _setup_system_tray(self) -> None:
        """Create Windows System Tray icon with quick actions and guaranteed Quit."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        icon = (
            QIcon(str(ICON_FILE))
            if ICON_FILE.is_file()
            else self.app.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        )
        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip("Real-Time Chess Engine Overlay (F8 untuk Keluar)")

        menu = QMenu()

        act_show = QAction("Tampilkan Control Bar", menu)
        act_show.triggered.connect(self._bring_control_bar_to_front)
        menu.addAction(act_show)

        menu.addSeparator()

        act_flip = QAction("Balik Orientasi (F2)", menu)
        act_flip.triggered.connect(self.on_flip_orientation)
        menu.addAction(act_flip)

        act_mode = QAction("Ganti Mode Advisor / Coach (F3)", menu)
        act_mode.triggered.connect(self.on_toggle_mode)
        menu.addAction(act_mode)

        act_cal = QAction("Kalibrasi Ulang (F4)", menu)
        act_cal.triggered.connect(self.on_recalibrate)
        menu.addAction(act_cal)

        act_reset = QAction("Reset Permainan (F5)", menu)
        act_reset.triggered.connect(self.on_reset_game)
        menu.addAction(act_reset)

        act_pause = QAction("Pause / Resume Overlay (F6)", menu)
        act_pause.triggered.connect(self.on_toggle_pause)
        menu.addAction(act_pause)

        menu.addSeparator()

        act_quit = QAction("Matikan Engine && Keluar (F8)", menu)
        act_quit.triggered.connect(self.request_quit)
        menu.addAction(act_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self.tray_icon = tray

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._bring_control_bar_to_front()

    def _bring_control_bar_to_front(self) -> None:
        if self.cfg.board_rect is not None:
            self.control_bar.position_near_board(self.cfg.board_rect)
        self.control_bar.show()
        self.control_bar.raise_()

    def request_quit(self) -> None:
        """Immediately hide UI, stop Stockfish + threads, and exit the application cleanly."""
        if self._shutting_down:
            return
        logger.info("Quit requested — shutting down engine and overlay.")
        self.shutdown()
        self.app.quit()

        # Hard watchdog in case a native hook thread delays interpreter shutdown
        def _force_exit_watchdog() -> None:
            time.sleep(2.5)
            os._exit(0)

        threading.Thread(target=_force_exit_watchdog, daemon=True).start()

    def shutdown(self) -> None:
        """Stop listeners, background threads, and Stockfish cleanly (idempotent)."""
        if self._shutting_down:
            return
        self._shutting_down = True

        # Hide UI immediately for instant responsiveness
        self.overlay.hide()
        self.control_bar.hide()
        if self.tray_icon is not None:
            self.tray_icon.hide()

        self.hotkeys.stop()
        self.vision_worker.stop()
        self.analysis_worker.stop()
        self.overlay.close()
        self.control_bar.close()
        logger.info("Shutdown complete.")

    @property
    def player_color(self) -> chess.Color:
        return chess.WHITE if self.cfg.white_bottom else chess.BLACK

    def _refresh_status_bar(self, note: Optional[str] = None) -> None:
        if note is not None:
            self._status_note = note
        self.control_bar.update_status(
            mode=self.cfg.mode,
            white_bottom=self.cfg.white_bottom,
            paused=self._paused,
            note=self._status_note,
        )

    def _trigger_position_analysis(self) -> None:
        """Dispatch engine analysis for the current position based on mode & turn."""
        if self._paused or self._calibrating or self.cfg.board_rect is None:
            return

        board = chess.Board(self._current_fen)
        if board.is_game_over():
            self.overlay.clear_overlay()
            self._refresh_status_bar("Game selesai")
            return

        is_player_turn = board.turn == self.player_color
        turn_label = "Giliran Kita" if is_player_turn else "Giliran Lawan"

        if self.cfg.mode == "advisor":
            if is_player_turn:
                self._refresh_status_bar(f"{turn_label} · Analisis...")
                self.analysis_worker.request_analysis(
                    fen=self._current_fen,
                    last_move_uci=self._last_move_uci,
                    emit_overlay=True,
                    run_stage2=True,
                )
            else:
                self.analysis_worker.cancel_current()
                self.overlay.clear_overlay()
                self._refresh_status_bar(turn_label)
        else:
            # Live Coach mode: keep board clean during player's turn, silently pre-eval
            if is_player_turn:
                self.overlay.clear_overlay()
                self._refresh_status_bar(f"{turn_label} · Papan bersih")
                self.analysis_worker.request_analysis(
                    fen=self._current_fen,
                    last_move_uci=self._last_move_uci,
                    emit_overlay=False,
                    run_stage2=True,
                )
            else:
                self._refresh_status_bar(turn_label)

    # -----------------------------------------------------------------------
    # Hotkey & Control Bar Handlers (F2 - F6)
    # -----------------------------------------------------------------------

    def on_flip_orientation(self) -> None:
        """F2: Toggle board orientation (White at bottom / Black at bottom)."""
        if self._calibrating:
            return
        self.cfg.white_bottom = not self.cfg.white_bottom
        save_config(self.cfg)

        self.overlay.set_orientation(self.cfg.white_bottom)
        self.vision_worker.set_orientation(self.cfg.white_bottom)
        self.overlay.clear_overlay()
        self.analysis_worker.cancel_current()

        side_txt = "Putih di bawah" if self.cfg.white_bottom else "Hitam di bawah"
        self._refresh_status_bar(side_txt)
        self._trigger_position_analysis()

    def on_toggle_mode(self) -> None:
        """F3: Switch between Live Advisor and Live Coach."""
        if self._calibrating:
            return
        self.cfg.mode = "coach" if self.cfg.mode == "advisor" else "advisor"
        save_config(self.cfg)

        self.analysis_worker.cancel_current()
        self.overlay.clear_overlay()
        mode_txt = "Live Advisor" if self.cfg.mode == "advisor" else "Live Coach"
        self._refresh_status_bar(mode_txt)
        self._trigger_position_analysis()

    def on_recalibrate(self) -> None:
        """F4: Open interactive 8x8 board calibration & auto-capture template tool."""
        if self._calibrating:
            return

        self._calibrating = True
        self.vision_worker.set_paused(True)
        self.analysis_worker.cancel_current()
        self.overlay.hide()
        self.control_bar.hide()

        dialog = CalibrationOverlay(
            initial_phys_rect=self.cfg.board_rect,
            white_bottom=self.cfg.white_bottom,
            templates_dir=self.cfg.resolved_templates_dir(),
        )
        accepted = dialog.exec() == CalibrationOverlay.DialogCode.Accepted

        self._calibrating = False

        if accepted and dialog.result_phys_rect is not None:
            self.cfg.board_rect = dialog.result_phys_rect
            self.cfg.white_bottom = dialog.white_bottom
            save_config(self.cfg)

            self.overlay.set_orientation(self.cfg.white_bottom)
            self.overlay.set_board_physical_rect(self.cfg.board_rect)
            self.control_bar.position_near_board(self.cfg.board_rect)

            self.vision_worker.set_orientation(self.cfg.white_bottom)
            self.vision_worker.set_board_rect(self.cfg.board_rect)
            self.vision_worker.request_reload_templates()

            if dialog.templates_captured:
                self._current_fen = chess.STARTING_FEN
                self._last_move_uci = None
                self.vision_worker.request_reset()
                self._refresh_status_bar("Kalibrasi & template tersimpan")
            else:
                self._refresh_status_bar("Area papan diperbarui")
        else:
            self._refresh_status_bar("Kalibrasi dibatalkan")

        self.control_bar.show()
        if not self._paused and self.cfg.board_rect is not None:
            self.overlay.show()
            self.vision_worker.set_paused(False)
            if not (accepted and dialog.templates_captured):
                self._trigger_position_analysis()
        else:
            self.vision_worker.set_paused(self._paused)

    def on_reset_game(self) -> None:
        """F5: Reset chess game tracking to a fresh starting position."""
        if self._calibrating:
            return
        self._current_fen = chess.STARTING_FEN
        self._last_move_uci = None
        self.analysis_worker.cancel_current()
        self.overlay.clear_overlay()
        self.vision_worker.request_reset()
        self._refresh_status_bar("Permainan di-reset")

    def on_toggle_pause(self) -> None:
        """F6: Pause or resume vision capture and hide/show the overlay."""
        if self._calibrating:
            return
        self._paused = not self._paused
        self.vision_worker.set_paused(self._paused)
        self.overlay.set_paused(self._paused)

        if self._paused:
            self.analysis_worker.cancel_current()
            self._refresh_status_bar("Overlay disembunyikan")
        else:
            self._refresh_status_bar("Dilanjutkan")
            self._trigger_position_analysis()

    # -----------------------------------------------------------------------
    # Worker Signal Slots
    # -----------------------------------------------------------------------

    def _on_position_changed(
        self,
        fen_before: str,
        fen_after: str,
        moves_applied: list,
        was_reset: bool,
    ) -> None:
        self._current_fen = fen_after
        self._last_move_uci = moves_applied[-1] if moves_applied else None

        if self._paused or self._calibrating:
            return

        if was_reset or not moves_applied:
            self.overlay.clear_overlay()
            self._trigger_position_analysis()
            return

        if self.cfg.mode == "coach":
            board_before = chess.Board(fen_before)
            board_after = chess.Board(fen_after)

            # Case 1: Player just made their move (normal 1-ply)
            if len(moves_applied) == 1 and board_before.turn == self.player_color:
                played_uci = moves_applied[0]
                self._refresh_status_bar(f"Evaluasi {played_uci}...")
                self.analysis_worker.request_coach_evaluation(
                    fen_before=fen_before,
                    played_move_uci=played_uci,
                )
                return

            # Case 2: Player moved and offline bot replied instantaneously (2-ply catch-up)
            if len(moves_applied) == 2 and board_before.turn == self.player_color:
                played_uci = moves_applied[0]
                self._refresh_status_bar(f"Evaluasi {played_uci}...")
                self.analysis_worker.request_coach_evaluation(
                    fen_before=fen_before,
                    played_move_uci=played_uci,
                    followup_pre_eval_fen=fen_after if board_after.turn == self.player_color else None,
                )
                return

            # Case 3: Opponent just moved -> back to player's turn -> clear board & pre-eval
            self._trigger_position_analysis()
            return

        # Live Advisor mode
        self._trigger_position_analysis()

    def _on_analysis_ready(self, result: AnalysisResult) -> None:
        if self._paused or self._calibrating or self.cfg.mode != "advisor":
            return
        if result.fen != self._current_fen:
            return

        self.overlay.set_analysis_result(result)
        if result.candidates:
            top = result.candidates[0]
            tricky_tag = " + Tricky" if result.stage == 2 else ""
            self._refresh_status_bar(f"{top.san} ({top.advisor_badge_text}){tricky_tag}")

    def _on_coach_feedback_ready(self, feedback: CoachFeedback) -> None:
        if self._paused or self._calibrating or self.cfg.mode != "coach":
            return
        self.overlay.set_coach_feedback(feedback)
        pm = feedback.played_move
        self._refresh_status_bar(f"Langkahmu: {pm.san} ({pm.coach_badge_text})")

    def _on_status_note(self, note: str) -> None:
        self._refresh_status_bar(note)

    def _on_worker_error(self, message: str) -> None:
        logger.error(message)
        self._refresh_status_bar("Error (cek overlay.log)")


def ensure_stockfish_path(cfg: AppConfig) -> bool:
    """Verify configured Stockfish .exe or open a file picker on first launch."""
    if cfg.stockfish_path and cfg.resolved_stockfish_path().is_file():
        return True

    selected, _ = QFileDialog.getOpenFileName(
        None,
        "Pilih Binary Stockfish (.exe)",
        str(Path(__file__).resolve().parent),
        "Stockfish Executable (*.exe);;All Files (*)",
    )
    if not selected:
        QMessageBox.warning(
            None,
            "Stockfish Diperlukan",
            "Aplikasi membutuhkan file Stockfish (.exe) untuk menganalisis posisi catur.",
        )
        return False

    cfg.stockfish_path = selected
    save_config(cfg)
    return True


def main() -> int:
    # Ensure exact fractional Windows DPI scaling (125%, 150%, 175%) without rounding drift
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Real-Time Chess Engine Overlay")

    if ICON_FILE.is_file():
        app.setWindowIcon(QIcon(str(ICON_FILE)))

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Uncaught exception:\n%s", details)
        QMessageBox.critical(
            None,
            "Real-Time Chess Overlay Error",
            f"Terjadi kesalahan tak terduga (detail disimpan di overlay.log):\n\n{exc_value}",
        )

    sys.excepthook = _excepthook

    guard = SingleInstanceGuard()
    if not guard.acquire():
        QMessageBox.information(
            None,
            "Real-Time Chess Overlay Sudah Berjalan",
            "Aplikasi sudah aktif di latar belakang.\n\n"
            "• Klik ikon catur di System Tray (pojok kanan bawah) untuk mengatur/keluar.\n"
            "• Atau tekan F8 kapan saja untuk mematikan engine & menutup overlay.",
        )
        return 0

    cfg = load_config()
    if not ensure_stockfish_path(cfg):
        guard.release()
        return 1

    # Save initial config.json if it did not exist yet
    save_config(cfg)

    logger.info("Starting Real-Time Chess Engine Overlay (mode=%s)", cfg.mode)
    controller = ChessOverlayController(app, cfg)
    controller.start()
    try:
        return app.exec()
    finally:
        controller.shutdown()
        guard.release()


if __name__ == "__main__":
    raise SystemExit(main())
