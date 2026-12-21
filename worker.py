"""Background QThread workers keeping screen capture, OpenCV, and Stockfish off the UI thread.

- `VisionWorker`: owns its own `mss` capture context (Windows GDI thread-safe) and
  `BoardVisionTracker`, emitting `position_changed` whenever a legal move (or reset) settles.
- `AnalysisWorker`: owns a single `StockfishAnalyzer` instance with latest-wins job
  scheduling and instant Stage 2 cancellation, supporting progressive rendering
  (Stage 1 -> Stage 2 Tricky) and Live Coach move evaluation.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chess
import mss
import numpy as np
from PySide6.QtCore import QThread, Signal

from engine_analyzer import AnalysisResult, CoachFeedback, StockfishAnalyzer
from vision import BoardVisionTracker, TemplateLibrary

VK_LBUTTON = 0x01


def _is_left_mouse_down() -> bool:
    """Return True while the primary mouse button is physically held down (piece drag guard)."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
    except Exception:
        return False


class VisionWorker(QThread):
    """Continuously captures the calibrated 8x8 board region and tracks chess moves."""

    # (fen_before, fen_after, moves_applied_uci, was_reset)
    position_changed = Signal(str, str, list, bool)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        templates_dir: Path | str,
        board_rect: Optional[dict[str, int]] = None,
        white_bottom: bool = True,
        debounce_ms: int = 200,
        capture_fps: int = 20,
    ) -> None:
        super().__init__()
        self._templates_dir = Path(templates_dir)
        self._board_rect: Optional[dict[str, int]] = dict(board_rect) if board_rect else None
        self._white_bottom = white_bottom
        self._debounce_ms = max(50, int(debounce_ms))
        self._frame_interval = 1.0 / max(5, min(60, int(capture_fps)))

        self._lock = threading.Lock()
        self._running = True
        self._paused = False
        self._pending_reset = False
        self._pending_reload = True
        self._pending_orientation_update = False
        self._current_fen = chess.STARTING_FEN

    def set_board_rect(self, board_rect: Optional[dict[str, int]]) -> None:
        with self._lock:
            self._board_rect = dict(board_rect) if board_rect else None
            self._pending_reload = True

    def set_orientation(self, white_bottom: bool) -> None:
        with self._lock:
            self._white_bottom = white_bottom
            self._pending_orientation_update = True

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused

    def request_reset(self) -> None:
        with self._lock:
            self._pending_reset = True

    def request_reload_templates(self) -> None:
        with self._lock:
            self._pending_reload = True

    def get_current_fen(self) -> str:
        with self._lock:
            return self._current_fen

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self.wait(3000)

    def run(self) -> None:
        templates = TemplateLibrary(self._templates_dir)
        tracker = BoardVisionTracker(
            template_library=templates,
            white_bottom=self._white_bottom,
            debounce_ms=self._debounce_ms,
        )

        # Create mss capture instance inside this worker thread (Windows GDI safety)
        sct = mss.mss()
        in_capture_error = False
        last_error_emit = 0.0

        try:
            while True:
                loop_start = time.monotonic()

                with self._lock:
                    if not self._running:
                        break
                    paused = self._paused
                    board_rect = dict(self._board_rect) if self._board_rect else None
                    do_reload = self._pending_reload
                    do_reset = self._pending_reset
                    do_orient = self._pending_orientation_update
                    white_bottom = self._white_bottom

                    self._pending_reload = False
                    self._pending_reset = False
                    self._pending_orientation_update = False

                if do_orient:
                    tracker.set_orientation(white_bottom)

                if do_reload:
                    loaded = templates.load()
                    tracker.clear_frame_cache()
                    if loaded and templates.is_healthy():
                        self.status_changed.emit("Template siap")
                    elif loaded:
                        self.status_changed.emit("Template rusak! F4 di posisi awal")
                        self.error_occurred.emit(
                            "Template bidak/petak kosong tidak valid (kemungkinan ter-capture di tengah game). "
                            "Tekan F4 pada posisi awal standar untuk kalibrasi ulang."
                        )
                    else:
                        self.status_changed.emit("Perlu kalibrasi (F4)")

                if do_reset:
                    old_fen = tracker.board.fen()
                    tracker.reset_game()
                    new_fen = tracker.board.fen()
                    with self._lock:
                        self._current_fen = new_fen
                    self.position_changed.emit(old_fen, new_fen, [], True)

                if paused or board_rect is None or not templates.is_loaded():
                    time.sleep(0.05)
                    continue

                try:
                    region = {
                        "left": int(board_rect["left"]),
                        "top": int(board_rect["top"]),
                        "width": max(8, int(board_rect["width"])),
                        "height": max(8, int(board_rect["height"])),
                    }
                    shot = sct.grab(region)
                    frame_bgr = np.asarray(shot, dtype=np.uint8)[:, :, :3]

                    if in_capture_error:
                        in_capture_error = False
                        tracker.clear_frame_cache()
                        self.status_changed.emit("Capture pulih")

                    update = tracker.process_frame(
                        frame_bgr,
                        now=loop_start,
                        pointer_busy=_is_left_mouse_down(),
                    )
                    if update is not None:
                        with self._lock:
                            self._current_fen = update.fen_after
                        self.position_changed.emit(
                            update.fen_before,
                            update.fen_after,
                            list(update.moves_applied),
                            update.was_reset,
                        )
                except Exception as exc:
                    # Recreate mss GDI handle so recovery works cleanly after Windows lock/sleep/UAC
                    try:
                        sct.close()
                    except Exception:
                        pass
                    try:
                        sct = mss.mss()
                    except Exception:
                        pass

                    now_err = time.monotonic()
                    if (not in_capture_error) or (now_err - last_error_emit >= 30.0):
                        in_capture_error = True
                        last_error_emit = now_err
                        self.error_occurred.emit(f"Vision error: {exc}")
                    time.sleep(0.50)
                    continue

                elapsed = time.monotonic() - loop_start
                sleep_time = self._frame_interval - elapsed
                if sleep_time > 0.002:
                    time.sleep(sleep_time)
        finally:
            try:
                sct.close()
            except Exception:
                pass


@dataclass
class _EngineJob:
    generation: int
    kind: str  # "analyze" | "coach_eval"
    fen: str
    last_move_uci: Optional[str] = None
    played_move_uci: Optional[str] = None
    emit_overlay: bool = True
    run_stage2: bool = True
    followup_pre_eval_fen: Optional[str] = None


class AnalysisWorker(QThread):
    """Dedicated Stockfish UCI worker supporting progressive 2-stage rendering & Coach mode."""

    stage1_ready = Signal(object)  # AnalysisResult
    stage2_ready = Signal(object)  # AnalysisResult
    coach_feedback_ready = Signal(object)  # CoachFeedback
    engine_error = Signal(str)

    def __init__(
        self,
        stockfish_path: Path | str,
        threads: int = 4,
        hash_mb: int = 128,
        stage1_time: float = 0.20,
        stage2_time: float = 0.08,
    ) -> None:
        super().__init__()
        self._analyzer = StockfishAnalyzer(
            stockfish_path=stockfish_path,
            threads=threads,
            hash_mb=hash_mb,
            stage1_time=stage1_time,
            stage2_time=stage2_time,
        )

        self._cond = threading.Condition()
        self._running = True
        self._generation = 0
        self._pending_job: Optional[_EngineJob] = None
        self._cancel_event = threading.Event()
        self._cached_pre_eval: Optional[AnalysisResult] = None

    def request_analysis(
        self,
        fen: str,
        last_move_uci: Optional[str] = None,
        emit_overlay: bool = True,
        run_stage2: bool = True,
    ) -> None:
        """Schedule a latest-wins position analysis, cancelling any in-flight Stage 2 work."""
        with self._cond:
            self._generation += 1
            self._cancel_event.set()
            self._pending_job = _EngineJob(
                generation=self._generation,
                kind="analyze",
                fen=fen,
                last_move_uci=last_move_uci,
                emit_overlay=emit_overlay,
                run_stage2=run_stage2,
            )
            self._cond.notify_all()

    def request_coach_evaluation(
        self,
        fen_before: str,
        played_move_uci: str,
        followup_pre_eval_fen: Optional[str] = None,
    ) -> None:
        """Evaluate the user's played move in Live Coach mode and optionally cache next FEN."""
        with self._cond:
            self._generation += 1
            self._cancel_event.set()
            self._pending_job = _EngineJob(
                generation=self._generation,
                kind="coach_eval",
                fen=fen_before,
                played_move_uci=played_move_uci,
                followup_pre_eval_fen=followup_pre_eval_fen,
            )
            self._cond.notify_all()

    def cancel_current(self) -> None:
        """Cancel pending and in-progress background analysis without stopping the worker."""
        with self._cond:
            self._generation += 1
            self._cancel_event.set()
            self._pending_job = None
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._generation += 1
            self._cancel_event.set()
            self._pending_job = None
            self._cond.notify_all()

        if not self.wait(1500):
            # Unblock any in-flight Stockfish search and guarantee process exit
            self._analyzer.force_terminate()
            self.wait(1500)
        else:
            self._analyzer.force_terminate()

    def _is_stale(self, generation: int) -> bool:
        with self._cond:
            return (not self._running) or (generation != self._generation)

    def run(self) -> None:
        try:
            self._analyzer.start()
        except Exception as exc:
            self.engine_error.emit(f"Gagal memulai Stockfish: {exc}")
            return

        try:
            while True:
                with self._cond:
                    while self._running and self._pending_job is None:
                        self._cond.wait(timeout=0.25)

                    if not self._running:
                        break

                    job = self._pending_job
                    self._pending_job = None
                    self._cancel_event.clear()

                if job is None:
                    continue

                try:
                    if job.kind == "analyze":
                        self._execute_analyze_job(job)
                    elif job.kind == "coach_eval":
                        self._execute_coach_job(job)
                except Exception as exc:
                    self.engine_error.emit(f"Stockfish error: {exc}")
        finally:
            self._analyzer.close()

    def _execute_analyze_job(self, job: _EngineJob) -> None:
        board = chess.Board(job.fen)
        if board.is_game_over():
            return

        # Stage 1 (Fast, ~0.20s, MultiPV=5)
        stage1 = self._analyzer.analyze_stage1(board)
        if stage1 is None or self._is_stale(job.generation):
            return

        self._cached_pre_eval = stage1
        if job.emit_overlay:
            self.stage1_ready.emit(stage1)

        if not job.run_stage2 or self._is_stale(job.generation):
            return

        # Stage 2 (Background, non-blocking): Tricky (!?) detection
        stage2 = self._analyzer.analyze_stage2_tricky(
            board=board,
            stage1_result=stage1,
            last_move_uci=job.last_move_uci,
            cancel_event=self._cancel_event,
        )
        if stage2 is not None and not self._is_stale(job.generation):
            self._cached_pre_eval = stage2
            if job.emit_overlay:
                self.stage2_ready.emit(stage2)

    def _execute_coach_job(self, job: _EngineJob) -> None:
        if not job.played_move_uci:
            return

        board_before = chess.Board(job.fen)
        feedback = self._analyzer.evaluate_played_move(
            board_before=board_before,
            played_move_uci=job.played_move_uci,
            pre_eval=self._cached_pre_eval,
        )
        if feedback is not None and not self._is_stale(job.generation):
            self.coach_feedback_ready.emit(feedback)

        # If opponent replied instantly (2-ply catch-up), quietly pre-evaluate the resulting turn
        if job.followup_pre_eval_fen and not self._is_stale(job.generation):
            next_board = chess.Board(job.followup_pre_eval_fen)
            if not next_board.is_game_over():
                pre = self._analyzer.analyze_stage1(next_board)
                if pre is not None and not self._is_stale(job.generation):
                    self._cached_pre_eval = pre
