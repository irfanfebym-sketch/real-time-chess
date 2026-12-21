"""Stockfish UCI integration with UCI_ShowWDL and two-stage progressive classification.

Implements:
- Expected Points (EP) extracted via WDL (0.00 - 1.00, displayed as 0% - 100%).
- Stage 1 (fast, ~0.20s, MultiPV=5): Top 3 recommendations with 2-layer classification:
  * Layer 1 (Base): Best (0.00), Excellent (<=0.02), Good (<=0.05),
    Inaccuracy (<=0.10), Mistake (<=0.20), Blunder (>0.20).
  * Layer 2 (Promotion): Brilliant (!!) and Great (!).
- Stage 2 (background, non-blocking): Tricky (!?) detection for non-#1 moves with
  0.02 < ep_loss <= 0.10 that are not simple recaptures, simulating the move and
  analyzing opponent responses with MultiPV=2 (~0.08s).
- Live Coach evaluation for grading the user's played move and computing correction arrows.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import chess
import chess.engine

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


# Indonesian display labels & badge symbols for all 9 move classifications
CLASSIFICATION_META: dict[str, tuple[str, str, str]] = {
    # internal_label: (indonesian_full, indonesian_compact, icon_symbol)
    "Brilliant": ("Brilian", "Brilian", "!!"),
    "Great": ("Bagus", "Bagus", "!"),
    "Best": ("Terbaik", "Terbaik", "STAR"),
    "Excellent": ("Sangat Baik", "S.Baik", "✓"),
    "Good": ("Baik", "Baik", "●"),
    "Tricky": ("Tricky", "Tricky", "!?"),
    "Inaccuracy": ("Kurang Akurat", "K.Akurat", "?!"),
    "Mistake": ("Kesalahan", "Salah", "?"),
    "Blunder": ("Blunder", "Blunder", "??"),
}


@dataclass
class MoveCandidate:
    """Single analyzed candidate move with Expected Points and classification."""

    rank: int
    move_uci: str
    san: str
    ep: float
    ep_percent: int
    ep_loss: float
    base_label: str
    label: str
    symbol: str
    score_cp: Optional[int] = None
    mate_in: Optional[int] = None  # +N = winning mate in N, -N = getting mated in N
    is_brilliant: bool = False
    is_great: bool = False
    is_tricky: bool = False
    tricky_opp_gap: float = 0.0
    pv_uci: list[str] = field(default_factory=list)
    role: str = "rank1"  # Kept for backwards compatibility; visual style uses `label`

    @property
    def label_id(self) -> str:
        """Full Indonesian classification label (e.g. 'Brilian', 'Bagus', 'Terbaik')."""
        return CLASSIFICATION_META.get(self.label, (self.label, self.label, ""))[0]

    @property
    def short_label_id(self) -> str:
        """Compact Indonesian label for smaller boards (e.g. 'S.Baik', 'K.Akurat')."""
        return CLASSIFICATION_META.get(self.label, (self.label, self.label, ""))[1]

    @property
    def badge_icon(self) -> str:
        """Badge icon token ('!!', '!', 'STAR', '✓', '●', '!?', '?!', '?', '??')."""
        return CLASSIFICATION_META.get(self.label, (self.label, self.label, ""))[2]

    @property
    def metric_text(self) -> str:
        """Primary numeric indicator: '56%' normally, or 'M2'/'-M3'/'-5.4' when EP saturates."""
        if self.mate_in is not None:
            if self.mate_in > 0:
                return f"M{self.mate_in}"
            return f"-M{abs(self.mate_in)}"
        if self.ep_percent == 0 and self.score_cp is not None and self.score_cp < 0:
            return f"{self.score_cp / 100.0:.1f}"
        return f"{self.ep_percent}%"

    @property
    def advisor_badge_text(self) -> str:
        """Formatted text for Live Advisor overlay (e.g. '79% Brilian', '-M5 Terbaik')."""
        return f"{self.metric_text} {self.label_id}"

    @property
    def coach_badge_text(self) -> str:
        """Formatted text for Live Coach grading (e.g. '-M1 Blunder', '84% Bagus')."""
        return f"{self.metric_text} {self.label_id}"


@dataclass
class AnalysisResult:
    """Complete Stage 1 or Stage 2 engine analysis result for a board position."""

    fen: str
    turn: bool
    stage: int
    candidates: list[MoveCandidate]
    all_candidates: list[MoveCandidate]
    best_ep: float
    second_ep: float


@dataclass
class CoachFeedback:
    """Evaluation feedback shown in Live Coach mode right after the user moves."""

    fen_before: str
    fen_after: str
    played_move: MoveCandidate
    best_move: Optional[MoveCandidate]
    show_correction: bool


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Return signed material balance (own - opponent) in standard piece points."""
    own = 0
    opp = 0
    for piece_type, value in PIECE_VALUES.items():
        if value == 0:
            continue
        own += len(board.pieces(piece_type, color)) * value
        opp += len(board.pieces(piece_type, not color)) * value
    return own - opp


def classify_base_label(ep_loss: float, is_rank1: bool = False) -> tuple[str, str]:
    """Layer 1 base classification from Expected Points loss (only #1 is Best)."""
    if is_rank1:
        return "Best", ""
    if ep_loss <= 0.02:
        return "Excellent", ""
    if ep_loss <= 0.05:
        return "Good", ""
    if ep_loss <= 0.10:
        return "Inaccuracy", "?!"
    if ep_loss <= 0.20:
        return "Mistake", "?"
    return "Blunder", "??"


def extract_score_details(
    info: chess.engine.InfoDict,
    turn: chess.Color,
) -> tuple[Optional[int], Optional[int]]:
    """Extract (score_cp, mate_in) from `turn`'s POV."""
    score = info.get("score")
    if score is None:
        return None, None
    pov = score.pov(turn)
    mate = pov.mate()
    if mate is not None:
        return None, int(mate)
    cp = pov.score()
    return (int(cp) if cp is not None else None), None


def score_sort_key(
    score_cp: Optional[int],
    mate_in: Optional[int],
    ep: float,
) -> tuple[int, int, float]:
    """Strict total ordering so #1 is always strongest even when WDL saturates at 0%/100%."""
    if mate_in is not None:
        if mate_in > 0:
            # Faster winning mate (+M1 > +M2 > +M10)
            return (2, -mate_in, ep)
        # Slower getting mated (-M10 > -M2 > -M1)
        return (0, abs(mate_in), ep)
    cp_val = score_cp if score_cp is not None else 0
    return (1, cp_val, ep)


def compute_effective_ep_loss(
    best_ep: float,
    cand_ep: float,
    best_cp: Optional[int],
    best_mate: Optional[int],
    cand_cp: Optional[int],
    cand_mate: Optional[int],
) -> float:
    """Compute EP loss with centipawn & mate-distance tiebreaking when WDL saturates.

    Prevents losing positions (0% vs 0%) or crushing positions (100% vs 100%) from
    falsely marking every move — including mate-in-1 blunders — as 0.00 loss.
    """
    raw_ep_loss = max(0.0, best_ep - cand_ep)

    # Only engage centipawn/mate tiebreaking when WDL is near saturation (<=4% or >=96%)
    if 0.04 < best_ep < 0.96:
        return raw_ep_loss

    tiebreak_loss = 0.0

    # Case 1: Best move is a forced winning mate (+M_best)
    if best_mate is not None and best_mate > 0:
        if cand_mate is not None and cand_mate > 0:
            # Slower forced mate
            mate_delay = max(0, cand_mate - best_mate)
            tiebreak_loss = min(0.12, mate_delay * 0.025)
        elif cand_mate is not None and cand_mate < 0:
            # Turned a winning mate into getting mated!
            tiebreak_loss = 0.50
        else:
            # Missed forced mate completely
            c_cp = cand_cp if cand_cp is not None else 0
            if c_cp >= 500:
                tiebreak_loss = 0.08  # Inaccuracy
            elif c_cp >= 200:
                tiebreak_loss = 0.15  # Mistake
            else:
                tiebreak_loss = 0.28  # Blunder

    # Case 2: Best move is getting mated (-M_best), trying to prolong resistance
    elif best_mate is not None and best_mate < 0:
        if cand_mate is not None and cand_mate < 0:
            best_dist = abs(best_mate)
            cand_dist = abs(cand_mate)
            if cand_dist < best_dist:
                if cand_dist == 1 and best_dist >= 3:
                    tiebreak_loss = 0.25  # Walking straight into M1 -> Blunder
                else:
                    tiebreak_loss = min(0.25, (best_dist - cand_dist) * 0.045)

    # Case 3: Best move is non-mate (crushing or losing centipawn score)
    else:
        if cand_mate is not None and cand_mate < 0:
            # Alive in best line, but candidate walks into forced mate!
            cand_dist = abs(cand_mate)
            tiebreak_loss = 0.28 if cand_dist <= 3 else 0.16
        elif best_cp is not None and cand_cp is not None:
            b_cp = max(-2500, min(2500, best_cp))
            c_cp = max(-2500, min(2500, cand_cp))
            cp_diff = max(0, b_cp - c_cp)
            # Smooth centipawn scale: <=36cp Excellent, <=90cp Good, <=180cp Inacc, <=360cp Mistake, >360cp Blunder
            tiebreak_loss = min(0.50, cp_diff / 1800.0)

    return max(raw_ep_loss, tiebreak_loss)


def extract_ep(info: chess.engine.InfoDict, turn: chess.Color) -> float:
    """Extract Expected Points (0.00 - 1.00) from Stockfish WDL/score info."""
    score = info.get("score")
    wdl = info.get("wdl")

    if wdl is not None:
        try:
            ep = float(wdl.pov(turn).expectation())
            return max(0.0, min(1.0, ep))
        except Exception:
            pass

    if score is not None:
        try:
            ep = float(score.pov(turn).wdl().expectation())
            return max(0.0, min(1.0, ep))
        except Exception:
            pass

    return 0.5


def is_piece_or_exchange_sacrifice(
    board: chess.Board,
    move: chess.Move,
    pv: list[chess.Move],
    turn: chess.Color,
) -> bool:
    """Check whether playing `move` sacrifices >= 2 material points after 1-2 ply best replies.

    Verifies that after opponent's best reply (1 ply) the player's material balance drops by
    at least 2 points relative to before the move and stays down >= 2 after immediate recapture
    (2 ply), or drops by >= 2 after an intermezzo 2nd opponent reply (3-4 half-moves).
    """
    sim = board.copy(stack=False)
    if move not in sim.legal_moves:
        return False

    mat_before = material_balance(sim, turn)

    # Ensure pv starts with the candidate move
    line: list[chess.Move] = list(pv) if pv and pv[0] == move else [move]
    sim.push(line[0])

    # If the PV only has 1 ply, check if opponent has an immediate winning capture
    if len(line) < 2:
        best_opp_drop = 0
        for opp_move in sim.legal_moves:
            if sim.is_capture(opp_move):
                sim.push(opp_move)
                drop = mat_before - material_balance(sim, turn)
                sim.pop()
                if drop > best_opp_drop:
                    best_opp_drop = drop
        return best_opp_drop >= 2

    # Ply 1: Opponent's best reply
    if line[1] not in sim.legal_moves:
        return False
    sim.push(line[1])
    drop_after_opp1 = mat_before - material_balance(sim, turn)

    # Ply 2: Our best continuation (prevents normal trades/recaptures from looking like sacrifices)
    drop_after_own2 = drop_after_opp1
    if len(line) >= 3 and line[2] in sim.legal_moves:
        sim.push(line[2])
        drop_after_own2 = mat_before - material_balance(sim, turn)

        # Ply 3: Opponent's 2nd best reply (2 opponent plies into the sacrifice line)
        if len(line) >= 4 and line[3] in sim.legal_moves:
            sim.push(line[3])
            drop_after_opp2 = mat_before - material_balance(sim, turn)
            if drop_after_opp1 >= 2 and drop_after_own2 >= 2:
                return True
            if drop_after_opp2 >= 2:
                # Check if we don't immediately recapture back to parity on ply 4
                if len(line) >= 5 and line[4] in sim.legal_moves:
                    sim.push(line[4])
                    drop_after_own3 = mat_before - material_balance(sim, turn)
                    return drop_after_own3 >= 2
                return True
            return False

    return drop_after_opp1 >= 2 and drop_after_own2 >= 2


def is_simple_recapture(
    board: chess.Board,
    move: chess.Move,
    last_move_uci: Optional[str] = None,
) -> bool:
    """Return True if `move` is merely a simple recapture on the last-moved square."""
    if not board.is_capture(move):
        return False

    # Case 1: Captures directly on the square where the opponent just moved/captured
    if last_move_uci:
        try:
            prev_move = chess.Move.from_uci(last_move_uci)
            if move.to_square == prev_move.to_square:
                return True
        except ValueError:
            pass

    if board.move_stack:
        if move.to_square == board.peek().to_square:
            return True

    # Case 2: Capturing a completely undefended non-pawn piece is trivial, not a trap
    captured = board.piece_at(move.to_square)
    if captured is not None and PIECE_VALUES.get(captured.piece_type, 0) >= 3:
        if not board.is_attacked_by(not board.turn, move.to_square):
            return True

    return False


class StockfishAnalyzer:
    """Thread-safe wrapper around a local Stockfish UCI engine binary."""

    def __init__(
        self,
        stockfish_path: str | Path,
        threads: int = 4,
        hash_mb: int = 128,
        stage1_time: float = 0.20,
        stage2_time: float = 0.08,
    ) -> None:
        self.stockfish_path = Path(stockfish_path)
        self.threads = max(1, int(threads))
        self.hash_mb = max(16, int(hash_mb))
        self.stage1_time = max(0.05, float(stage1_time))
        self.stage2_time = max(0.03, float(stage2_time))

        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._pid: Optional[int] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the Stockfish process and enable UCI_ShowWDL."""
        with self._lock:
            if self._engine is not None:
                return
            if not self.stockfish_path.is_file():
                raise FileNotFoundError(
                    f"Stockfish binary tidak ditemukan: {self.stockfish_path}"
                )

            popen_kwargs: dict = {}
            if sys.platform == "win32":
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = subprocess.SW_HIDE
                popen_kwargs["startupinfo"] = si

            engine = chess.engine.SimpleEngine.popen_uci(
                str(self.stockfish_path),
                **popen_kwargs,
            )

            options_to_set: dict[str, object] = {}
            available = engine.options

            if "UCI_ShowWDL" in available:
                options_to_set["UCI_ShowWDL"] = True
            if "Threads" in available:
                max_threads = min(self.threads, os.cpu_count() or 1)
                options_to_set["Threads"] = max(1, max_threads)
            if "Hash" in available:
                options_to_set["Hash"] = self.hash_mb

            if options_to_set:
                engine.configure(options_to_set)

            self._engine = engine
            try:
                transport = getattr(engine.protocol, "transport", None)
                self._pid = int(transport.get_pid()) if transport is not None else None
            except Exception:
                self._pid = None

    @staticmethod
    def _kill_pid(pid: Optional[int]) -> None:
        """Force-terminate a Stockfish child process by PID if it is still alive."""
        if not pid:
            return
        if sys.platform == "win32":
            PROCESS_TERMINATE = 0x0001
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
            if handle:
                try:
                    ctypes.windll.kernel32.TerminateProcess(handle, 0)
                finally:
                    ctypes.windll.kernel32.CloseHandle(handle)
        else:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass

    def force_terminate(self) -> None:
        """Immediately terminate the Stockfish child process without waiting for lock."""
        pid = self._pid
        self._pid = None
        self._kill_pid(pid)

    def close(self) -> None:
        """Gracefully shut down the Stockfish process, force-killing if needed."""
        with self._lock:
            engine = self._engine
            pid = self._pid
            self._engine = None
            self._pid = None

        if engine is not None:
            try:
                engine.quit()
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass

        # Ensure zero orphaned stockfish.exe processes remain
        self._kill_pid(pid)

    def is_running(self) -> bool:
        return self._engine is not None

    def _ensure_started(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self.start()
        assert self._engine is not None
        return self._engine

    def analyze_stage1(self, board: chess.Board) -> Optional[AnalysisResult]:
        """Run fast Stage 1 MultiPV=5 analysis (~0.20s) and apply Layer 1 + Layer 2 labels."""
        if board.is_game_over():
            return None

        legal_count = board.legal_moves.count()
        if legal_count == 0:
            return None

        multipv = min(5, legal_count)
        turn = board.turn

        with self._lock:
            engine = self._ensure_started()
            raw_infos = engine.analyse(
                board,
                chess.engine.Limit(time=self.stage1_time),
                multipv=multipv,
            )

        if isinstance(raw_infos, dict):
            raw_infos = [raw_infos]

        # Extract valid PV entries with exact centipawn/mate scores alongside WDL EP
        parsed: list[
            tuple[chess.Move, list[chess.Move], float, Optional[int], Optional[int]]
        ] = []
        seen_moves: set[chess.Move] = set()
        for info in raw_infos:
            pv = info.get("pv")
            if not pv:
                continue
            move = pv[0]
            if move in seen_moves or move not in board.legal_moves:
                continue
            seen_moves.add(move)
            ep = extract_ep(info, turn)
            s_cp, s_mate = extract_score_details(info, turn)
            parsed.append((move, list(pv), ep, s_cp, s_mate))

        if not parsed:
            return None

        # Sort strictly by (mate/centipawn score, EP) so losing/winning moves rank accurately
        parsed.sort(
            key=lambda item: score_sort_key(item[3], item[4], item[2]),
            reverse=True,
        )

        best_ep = parsed[0][2]
        best_cp = parsed[0][3]
        best_mate = parsed[0][4]
        second_ep = parsed[1][2] if len(parsed) >= 2 else 0.0
        has_multiple = len(parsed) >= 2

        all_candidates: list[MoveCandidate] = []
        for idx, (move, pv, ep, s_cp, s_mate) in enumerate(parsed, start=1):
            ep_loss = (
                0.0
                if idx == 1
                else compute_effective_ep_loss(
                    best_ep=best_ep,
                    cand_ep=ep,
                    best_cp=best_cp,
                    best_mate=best_mate,
                    cand_cp=s_cp,
                    cand_mate=s_mate,
                )
            )
            ep_percent = int(round(ep * 100))
            base_label, base_symbol = classify_base_label(ep_loss, is_rank1=(idx == 1))

            label = base_label
            symbol = base_symbol
            is_brilliant = False
            is_great = False

            # Layer 2 Promotion: Brilliant (!!)
            if (
                has_multiple
                and ep_loss <= 0.02
                and ep >= 0.45
                and second_ep < 0.85
                and is_piece_or_exchange_sacrifice(board, move, pv, turn)
            ):
                is_brilliant = True
                label = "Brilliant"
                symbol = "!!"

            # Layer 2 Promotion: Great (!) — candidate #1 far ahead of #2
            if idx == 1 and has_multiple and (best_ep - second_ep) >= 0.18:
                is_great = True
                if not is_brilliant:
                    label = "Great"
                    symbol = "!"

            # Visual styling role for overlay
            if idx == 1:
                if is_brilliant:
                    role = "brilliant"
                elif is_great:
                    role = "great"
                else:
                    role = "rank1"
            elif idx == 2:
                role = "brilliant" if is_brilliant else "rank2"
            elif idx == 3:
                role = "brilliant" if is_brilliant else "rank3"
            else:
                role = "rank3"

            all_candidates.append(
                MoveCandidate(
                    rank=idx,
                    move_uci=move.uci(),
                    san=board.san(move),
                    ep=ep,
                    ep_percent=ep_percent,
                    ep_loss=ep_loss,
                    base_label=base_label,
                    label=label,
                    symbol=symbol,
                    score_cp=s_cp,
                    mate_in=s_mate,
                    is_brilliant=is_brilliant,
                    is_great=is_great,
                    pv_uci=[m.uci() for m in pv[:8]],
                    role=role,
                )
            )

        return AnalysisResult(
            fen=board.fen(),
            turn=turn,
            stage=1,
            candidates=list(all_candidates[:3]),
            all_candidates=all_candidates,
            best_ep=best_ep,
            second_ep=second_ep,
        )

    def analyze_stage2_tricky(
        self,
        board: chess.Board,
        stage1_result: AnalysisResult,
        last_move_uci: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[AnalysisResult]:
        """Run non-blocking Stage 2 Tricky (!?) analysis on qualifying non-#1 candidates."""
        qualifying = [
            cand
            for cand in stage1_result.all_candidates
            if cand.rank > 1
            and 0.02 < cand.ep_loss <= 0.10
            and not cand.is_brilliant
        ]
        if not qualifying:
            return None

        best_tricky: Optional[MoveCandidate] = None
        best_tricky_gap = 0.0

        for cand in qualifying:
            if cancel_event is not None and cancel_event.is_set():
                return None

            move = chess.Move.from_uci(cand.move_uci)
            if move not in board.legal_moves:
                continue
            if is_simple_recapture(board, move, last_move_uci=last_move_uci):
                continue

            sim_board = board.copy(stack=False)
            sim_board.push(move)

            if sim_board.is_game_over():
                continue
            opp_legal_count = sim_board.legal_moves.count()
            if opp_legal_count < 2:
                # Forced single reply is not a trap/tricky choice
                continue

            opp_turn = sim_board.turn
            with self._lock:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                engine = self._ensure_started()
                opp_infos = engine.analyse(
                    sim_board,
                    chess.engine.Limit(time=self.stage2_time),
                    multipv=2,
                )

            if isinstance(opp_infos, dict):
                opp_infos = [opp_infos]

            opp_eps: list[float] = []
            for info in opp_infos:
                if info.get("pv"):
                    opp_eps.append(extract_ep(info, opp_turn))

            if len(opp_eps) < 2:
                continue

            opp_eps.sort(reverse=True)
            opp_gap = opp_eps[0] - opp_eps[1]

            if opp_gap >= 0.22 and opp_gap > best_tricky_gap:
                best_tricky_gap = opp_gap
                best_tricky = cand

        if best_tricky is None:
            return None

        if cancel_event is not None and cancel_event.is_set():
            return None

        # Clone candidates and mark the discovered Tricky move
        updated_all: list[MoveCandidate] = []
        tricky_copy: Optional[MoveCandidate] = None
        for cand in stage1_result.all_candidates:
            clone = MoveCandidate(
                rank=cand.rank,
                move_uci=cand.move_uci,
                san=cand.san,
                ep=cand.ep,
                ep_percent=cand.ep_percent,
                ep_loss=cand.ep_loss,
                base_label=cand.base_label,
                label=cand.label,
                symbol=cand.symbol,
                score_cp=cand.score_cp,
                mate_in=cand.mate_in,
                is_brilliant=cand.is_brilliant,
                is_great=cand.is_great,
                is_tricky=cand.is_tricky,
                tricky_opp_gap=cand.tricky_opp_gap,
                pv_uci=list(cand.pv_uci),
                role=cand.role,
            )
            if clone.move_uci == best_tricky.move_uci:
                clone.is_tricky = True
                clone.label = "Tricky"
                clone.symbol = "!?"
                clone.tricky_opp_gap = best_tricky_gap
                clone.role = "tricky"
                tricky_copy = clone
            updated_all.append(clone)

        display_list = list(updated_all[:3])
        if tricky_copy is not None and all(
            c.move_uci != tricky_copy.move_uci for c in display_list
        ):
            display_list.append(tricky_copy)

        return AnalysisResult(
            fen=stage1_result.fen,
            turn=stage1_result.turn,
            stage=2,
            candidates=display_list,
            all_candidates=updated_all,
            best_ep=stage1_result.best_ep,
            second_ep=stage1_result.second_ep,
        )

    def evaluate_played_move(
        self,
        board_before: chess.Board,
        played_move_uci: str,
        pre_eval: Optional[AnalysisResult] = None,
    ) -> Optional[CoachFeedback]:
        """Evaluate a move played by the user for Live Coach mode."""
        try:
            played_move = chess.Move.from_uci(played_move_uci)
        except ValueError:
            return None

        if played_move not in board_before.legal_moves:
            return None

        if pre_eval is None or pre_eval.fen != board_before.fen():
            pre_eval = self.analyze_stage1(board_before)
        if pre_eval is None or not pre_eval.all_candidates:
            return None

        best_candidate = pre_eval.all_candidates[0]
        board_after = board_before.copy(stack=False)
        board_after.push(played_move)

        # Check if played move was already analyzed in pre_eval's MultiPV=5
        matched: Optional[MoveCandidate] = None
        for cand in pre_eval.all_candidates:
            if cand.move_uci == played_move_uci:
                matched = cand
                break

        if matched is None:
            # Evaluate resulting position from opponent's POV and invert EP / score
            played_cp: Optional[int] = None
            played_mate: Optional[int] = None
            if board_after.is_checkmate():
                played_ep = 1.0
                played_mate = 1
            elif board_after.is_game_over():
                played_ep = 0.5
                played_cp = 0
            else:
                with self._lock:
                    engine = self._ensure_started()
                    opp_info = engine.analyse(
                        board_after,
                        chess.engine.Limit(time=max(0.12, self.stage1_time * 0.75)),
                    )
                opp_ep = extract_ep(opp_info, board_after.turn)
                played_ep = max(0.0, min(1.0, 1.0 - opp_ep))
                opp_cp, opp_mate = extract_score_details(opp_info, board_after.turn)
                if opp_cp is not None:
                    played_cp = -opp_cp
                if opp_mate is not None:
                    played_mate = -opp_mate

            ep_loss = compute_effective_ep_loss(
                best_ep=pre_eval.best_ep,
                cand_ep=played_ep,
                best_cp=best_candidate.score_cp,
                best_mate=best_candidate.mate_in,
                cand_cp=played_cp,
                cand_mate=played_mate,
            )
            base_label, base_symbol = classify_base_label(ep_loss, is_rank1=False)
            matched = MoveCandidate(
                rank=6,
                move_uci=played_move_uci,
                san=board_before.san(played_move),
                ep=played_ep,
                ep_percent=int(round(played_ep * 100)),
                ep_loss=ep_loss,
                base_label=base_label,
                label=base_label,
                symbol=base_symbol,
                score_cp=played_cp,
                mate_in=played_mate,
                role="rank3",
            )

        show_correction = (
            matched.move_uci != best_candidate.move_uci and matched.ep_loss > 0.02
        )

        return CoachFeedback(
            fen_before=board_before.fen(),
            fen_after=board_after.fen(),
            played_move=matched,
            best_move=best_candidate if show_correction else None,
            show_correction=show_correction,
        )
