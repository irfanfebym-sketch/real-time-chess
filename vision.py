"""Computer vision pipeline and python-chess legal-move board tracker.

Responsibilities:
- Slice captured board image into an accurate 8x8 square grid.
- Fast frame diffing + 200 ms debounce + mouse-drag suppression to ignore piece
  sliding animations and undecided drag hovers.
- Highlight- and shift-resistant template matching using grayscale + 15% inner
  margin crop, combining shift-tolerant `cv2.matchTemplate(TM_CCOEFF_NORMED)`
  (+-4 px window) on grayscale and Sobel edges with calibrated empty-square
  variance/gradient detection.
- State tracking backed by `python-chess`, validating detected changes against
  `board.legal_moves` (handling turn tracking, castling, en passant, promotions,
  fast 2-ply bot replies, window-occlusion guard, automatic undo/rollback, and
  self-healing board resync).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import chess
import cv2
import numpy as np

INNER_MARGIN_RATIO: float = 0.15
TEMPLATE_SIZE: tuple[int, int] = (48, 48)
MATCH_SHIFT_PAD: int = 4  # +-4 px translation tolerance inside 48x48 patch
DIFF_BOARD_SIZE: int = 256  # 8 x 32 px per square for fast frame diffing

PIECE_LABELS: tuple[str, ...] = (
    "wP",
    "wN",
    "wB",
    "wR",
    "wQ",
    "wK",
    "bP",
    "bN",
    "bB",
    "bR",
    "bQ",
    "bK",
)
EMPTY_LABELS: tuple[str, ...] = ("empty_light", "empty_dark")
EMPTY_KEY: str = "empty"

LABEL_TO_PIECE: dict[str, chess.Piece] = {
    "wP": chess.Piece(chess.PAWN, chess.WHITE),
    "wN": chess.Piece(chess.KNIGHT, chess.WHITE),
    "wB": chess.Piece(chess.BISHOP, chess.WHITE),
    "wR": chess.Piece(chess.ROOK, chess.WHITE),
    "wQ": chess.Piece(chess.QUEEN, chess.WHITE),
    "wK": chess.Piece(chess.KING, chess.WHITE),
    "bP": chess.Piece(chess.PAWN, chess.BLACK),
    "bN": chess.Piece(chess.KNIGHT, chess.BLACK),
    "bB": chess.Piece(chess.BISHOP, chess.BLACK),
    "bR": chess.Piece(chess.ROOK, chess.BLACK),
    "bQ": chess.Piece(chess.QUEEN, chess.BLACK),
    "bK": chess.Piece(chess.KING, chess.BLACK),
}

STARTPOS_PRIMARY_SQUARES: dict[str, chess.Square] = {
    "wP": chess.D2,
    "wN": chess.B1,
    "wB": chess.C1,
    "wR": chess.A1,
    "wQ": chess.D1,
    "wK": chess.E1,
    "bP": chess.D7,
    "bN": chess.B8,
    "bB": chess.C8,
    "bR": chess.A8,
    "bQ": chess.D8,
    "bK": chess.E8,
}

STARTPOS_VARIANT_SQUARES: dict[str, chess.Square] = {
    "wP": chess.E2,
    "wN": chess.G1,
    "wB": chess.F1,
    "wR": chess.H1,
    "bP": chess.E7,
    "bN": chess.G8,
    "bB": chess.F8,
    "bR": chess.H8,
}

STARTPOS_EMPTY_LIGHT_SQUARES: tuple[chess.Square, ...] = (
    chess.C4,
    chess.E4,
    chess.D5,
    chess.F5,
)
STARTPOS_EMPTY_DARK_SQUARES: tuple[chess.Square, ...] = (
    chess.D4,
    chess.F4,
    chess.C5,
    chess.E5,
)


@dataclass
class BoardUpdate:
    """Represents a verified board transition produced by BoardVisionTracker."""

    fen_before: str
    fen_after: str
    moves_applied: list[str] = field(default_factory=list)
    was_reset: bool = False
    confidence: float = 0.0


def square_to_grid(square: chess.Square, white_bottom: bool) -> tuple[int, int]:
    """Convert python-chess square index (0..63) to visual (row, col) in 0..7."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    if white_bottom:
        return 7 - rank_idx, file_idx
    return rank_idx, 7 - file_idx


def grid_to_square(row: int, col: int, white_bottom: bool) -> chess.Square:
    """Convert visual (row, col) in 0..7 to python-chess square index (0..63)."""
    if white_bottom:
        rank_idx = 7 - row
        file_idx = col
    else:
        rank_idx = row
        file_idx = 7 - col
    return chess.square(file_idx, rank_idx)


def piece_to_label(piece: Optional[chess.Piece]) -> str:
    """Map python-chess Piece (or None) to template label ('wP'..'bK' or 'empty')."""
    if piece is None:
        return EMPTY_KEY
    prefix = "w" if piece.color == chess.WHITE else "b"
    return f"{prefix}{piece.symbol().upper()}"


def split_board_to_cells(board_img: np.ndarray) -> list[list[np.ndarray]]:
    """Slice a board image cleanly into an 8x8 matrix of square cell arrays."""
    h, w = board_img.shape[:2]
    ys = np.round(np.linspace(0, h, 9)).astype(int)
    xs = np.round(np.linspace(0, w, 9)).astype(int)

    grid: list[list[np.ndarray]] = []
    for r in range(8):
        row_cells: list[np.ndarray] = []
        y0, y1 = int(ys[r]), max(int(ys[r]) + 1, int(ys[r + 1]))
        for c in range(8):
            x0, x1 = int(xs[c]), max(int(xs[c]) + 1, int(xs[c + 1]))
            row_cells.append(board_img[y0:y1, x0:x1])
        grid.append(row_cells)
    return grid


def crop_inner_gray(
    cell: np.ndarray,
    margin_ratio: float = INNER_MARGIN_RATIO,
    target_size: tuple[int, int] = TEMPLATE_SIZE,
) -> np.ndarray:
    """Crop inner region (removing 15% margin on all 4 sides), convert to grayscale, and resize."""
    ch, cw = cell.shape[:2]
    my = int(round(ch * margin_ratio))
    mx = int(round(cw * margin_ratio))
    y0 = min(my, max(0, ch - 2))
    y1 = max(y0 + 1, ch - my)
    x0 = min(mx, max(0, cw - 2))
    x1 = max(x0 + 1, cw - mx)

    inner = cell[y0:y1, x0:x1]
    if inner.ndim == 3:
        if inner.shape[2] == 4:
            gray = cv2.cvtColor(inner, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    else:
        gray = inner

    if gray.shape[1] != target_size[0] or gray.shape[0] != target_size[1]:
        gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)

    return gray.astype(np.uint8, copy=False)


def compute_edge_map(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude map for background-invariant shape matching."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _save_png_unicode(path: Path, img: np.ndarray) -> None:
    """Save image reliably on Windows even when paths contain spaces or non-ASCII chars."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"Gagal mengkodekan gambar PNG: {path}")
    path.write_bytes(buf.tobytes())


def _load_gray_unicode(path: Path) -> Optional[np.ndarray]:
    """Load grayscale image reliably on Windows regardless of path encoding."""
    if not path.is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape[1] != TEMPLATE_SIZE[0] or img.shape[0] != TEMPLATE_SIZE[1]:
        img = cv2.resize(img, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
    return img


def _board_changed_squares(board: chess.Board, move: chess.Move) -> list[chess.Square]:
    """Return all board squares whose occupant changes when `move` is played."""
    squares: list[chess.Square] = [move.from_square, move.to_square]

    if board.is_en_passant(move):
        cap_sq = chess.square(
            chess.square_file(move.to_square),
            chess.square_rank(move.from_square),
        )
        squares.append(cap_sq)
    elif board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            squares.extend([chess.square(7, rank), chess.square(5, rank)])
        else:
            squares.extend([chess.square(0, rank), chess.square(3, rank)])

    return squares


class TemplateLibrary:
    """Stores, captures, and matches the 12 piece templates + 2 empty square templates."""

    def __init__(self, templates_dir: str | Path = "templates") -> None:
        self.templates_dir = Path(templates_dir)
        # Each variant stores: (full_gray, full_edge, inner_gray, inner_edge)
        self.piece_templates: dict[
            str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = {}
        self.empty_templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        self._empty_std_ref: float = 5.0
        self._piece_std_ref: float = 35.0
        self._empty_edge_ref: float = 10.0
        self._piece_edge_ref: float = 80.0
        self._healthy: bool = False

    def is_loaded(self) -> bool:
        """Return True if all 12 pieces and both empty templates are loaded."""
        return len(self.piece_templates) == len(PIECE_LABELS) and len(
            self.empty_templates
        ) == len(EMPTY_LABELS)

    def is_healthy(self) -> bool:
        """Return True if loaded templates cleanly separate empty squares from pieces."""
        return self.is_loaded() and self._healthy

    @staticmethod
    def validate_starting_board(
        board_img: np.ndarray,
        white_bottom: bool,
    ) -> tuple[bool, str]:
        """Verify that `board_img` actually shows the standard chess starting position.

        Checks that all 32 middle squares (ranks 3-6) are empty and all 32 starting
        squares (ranks 1, 2, 7, 8) contain pieces, preventing accidental mid-game
        template corruption when recalibrating with F4.
        """
        cells = split_board_to_cells(board_img)
        mid_stds: list[tuple[str, float]] = []
        mid_edges: list[tuple[str, float]] = []
        occ_stds: list[tuple[str, float]] = []
        occ_edges: list[tuple[str, float]] = []

        for sq in chess.SQUARES:
            r, c = square_to_grid(sq, white_bottom)
            patch = crop_inner_gray(cells[r][c])
            std_val = float(np.std(patch))
            edge_val = float(np.mean(compute_edge_map(patch)))
            rank = chess.square_rank(sq)  # 0..7 -> ranks 1..8
            name = chess.square_name(sq)
            if rank in (0, 1, 6, 7):
                occ_stds.append((name, std_val))
                occ_edges.append((name, edge_val))
            else:
                mid_stds.append((name, std_val))
                mid_edges.append((name, edge_val))

        occ_med_std = float(np.median([v for _, v in occ_stds]))
        occ_med_edge = float(np.median([v for _, v in occ_edges]))
        mid_med_std = float(np.median([v for _, v in mid_stds]))
        mid_med_edge = float(np.median([v for _, v in mid_edges]))

        if occ_med_std < 12.0 or occ_med_edge < 22.0:
            return (
                False,
                "Bidak tidak terdeteksi jelas di kotak kalibrasi — pastikan kotak pas di atas papan catur.",
            )

        if mid_med_std >= occ_med_std * 0.55 or mid_med_edge >= occ_med_edge * 0.55:
            return (
                False,
                "Area tengah papan (baris 3–6) tidak kosong — pastikan papan berada di posisi awal standar.",
            )

        # Detect any missing piece on starting ranks (1, 2, 7, 8)
        std_thresh = mid_med_std + 0.35 * (occ_med_std - mid_med_std)
        edge_thresh = mid_med_edge + 0.35 * (occ_med_edge - mid_med_edge)

        missing_pieces = [
            name
            for (name, sv), (_, ev) in zip(occ_stds, occ_edges)
            if sv < std_thresh and ev < edge_thresh
        ]
        if missing_pieces:
            sample = ", ".join(missing_pieces[:5])
            return (
                False,
                f"Petak awal terdeteksi kosong ({sample}) — papan sudah bukan posisi awal standar.",
            )

        # Detect any piece sitting on the empty middle ranks (3, 4, 5, 6)
        occupied_middle = [
            name
            for (name, sv), (_, ev) in zip(mid_stds, mid_edges)
            if sv > std_thresh or ev > edge_thresh
        ]
        if occupied_middle:
            sample = ", ".join(occupied_middle[:5])
            return (
                False,
                f"Terdeteksi bidak/objek di petak tengah ({sample}) — papan belum di posisi awal standar.",
            )

        return True, "OK"

    @staticmethod
    def _build_variant_entry(
        gray: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        edge = compute_edge_map(gray)
        pad = min(MATCH_SHIFT_PAD, min(gray.shape[:2]) // 6)
        inner_g = np.ascontiguousarray(gray[pad:-pad, pad:-pad], dtype=np.uint8)
        inner_e = np.ascontiguousarray(edge[pad:-pad, pad:-pad], dtype=np.float32)
        return gray, edge, inner_g, inner_e

    def load(self) -> bool:
        """Load templates from disk; returns True if complete set is available."""
        self.piece_templates.clear()
        self.empty_templates.clear()

        if not self.templates_dir.is_dir():
            return False

        variants_dir = self.templates_dir / "variants"

        for label in PIECE_LABELS:
            primary = _load_gray_unicode(self.templates_dir / f"{label}.png")
            if primary is None:
                return False
            entries = [self._build_variant_entry(primary)]

            alt = _load_gray_unicode(variants_dir / f"{label}_alt.png")
            if alt is not None:
                entries.append(self._build_variant_entry(alt))

            self.piece_templates[label] = entries

        for empty_label in EMPTY_LABELS:
            img = _load_gray_unicode(self.templates_dir / f"{empty_label}.png")
            if img is None:
                return False
            self.empty_templates[empty_label] = (img, compute_edge_map(img))

        self._calibrate_reference_stats()
        return True

    def _calibrate_reference_stats(self) -> None:
        """Measure baseline contrast & edge energy of empty squares vs piece templates."""
        empty_stds = [float(np.std(g)) for g, _ in self.empty_templates.values()]
        empty_edges = [float(np.mean(e)) for _, e in self.empty_templates.values()]

        piece_stds: list[float] = []
        piece_edges: list[float] = []
        for variants in self.piece_templates.values():
            for gray, edge, _, _ in variants:
                piece_stds.append(float(np.std(gray)))
                piece_edges.append(float(np.mean(edge)))

        self._empty_std_ref = max(empty_stds) if empty_stds else 4.0
        self._empty_edge_ref = max(empty_edges) if empty_edges else 8.0
        raw_min_piece_std = min(piece_stds) if piece_stds else 30.0
        raw_min_piece_edge = min(piece_edges) if piece_edges else 60.0

        # Healthy templates must have clearly lower variance/edges on empty squares than on pieces
        self._healthy = (
            raw_min_piece_std >= 10.0
            and raw_min_piece_edge >= 18.0
            and self._empty_std_ref < raw_min_piece_std * 0.70
            and self._empty_edge_ref < raw_min_piece_edge * 0.70
        )

        self._piece_std_ref = raw_min_piece_std
        self._piece_edge_ref = raw_min_piece_edge

        if self._piece_std_ref <= self._empty_std_ref + 4.0:
            self._piece_std_ref = self._empty_std_ref + 15.0
        if self._piece_edge_ref <= self._empty_edge_ref + 8.0:
            self._piece_edge_ref = self._empty_edge_ref + 30.0

    def capture_from_starting_board(
        self,
        board_img: np.ndarray,
        white_bottom: bool,
    ) -> None:
        """Auto-capture 12 piece templates + 2 empty templates from a standard startpos frame."""
        cells = split_board_to_cells(board_img)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        variants_dir = self.templates_dir / "variants"
        variants_dir.mkdir(parents=True, exist_ok=True)

        for label, sq in STARTPOS_PRIMARY_SQUARES.items():
            r, c = square_to_grid(sq, white_bottom)
            patch = crop_inner_gray(cells[r][c])
            _save_png_unicode(self.templates_dir / f"{label}.png", patch)

        for label, sq in STARTPOS_VARIANT_SQUARES.items():
            r, c = square_to_grid(sq, white_bottom)
            patch = crop_inner_gray(cells[r][c])
            _save_png_unicode(variants_dir / f"{label}_alt.png", patch)

        light_patches = [
            crop_inner_gray(cells[r][c])
            for r, c in (
                square_to_grid(sq, white_bottom) for sq in STARTPOS_EMPTY_LIGHT_SQUARES
            )
        ]
        dark_patches = [
            crop_inner_gray(cells[r][c])
            for r, c in (
                square_to_grid(sq, white_bottom) for sq in STARTPOS_EMPTY_DARK_SQUARES
            )
        ]

        empty_light = np.median(np.stack(light_patches, axis=0), axis=0).astype(np.uint8)
        empty_dark = np.median(np.stack(dark_patches, axis=0), axis=0).astype(np.uint8)

        _save_png_unicode(self.templates_dir / "empty_light.png", empty_light)
        _save_png_unicode(self.templates_dir / "empty_dark.png", empty_dark)

        self.load()

    def score_cell(self, cell_img: np.ndarray) -> dict[str, float]:
        """Return shift- and highlight-resistant similarity scores in [0.0, 1.0]."""
        gray = crop_inner_gray(cell_img)
        edge = compute_edge_map(gray)

        cell_std = float(np.std(gray))
        cell_edge_mean = float(np.mean(edge))

        # Calibrated piece-presence score in [0, 1] (immune to flat highlights & legal-move dots)
        std_margin = self._empty_std_ref + 0.18 * (
            self._piece_std_ref - self._empty_std_ref
        )
        edge_margin = self._empty_edge_ref + 0.18 * (
            self._piece_edge_ref - self._empty_edge_ref
        )

        std_ratio = (cell_std - std_margin) / max(
            1.0, self._piece_std_ref - std_margin
        )
        edge_ratio = (cell_edge_mean - edge_margin) / max(
            1.0, self._piece_edge_ref - edge_margin
        )
        std_ratio = max(0.0, min(1.0, std_ratio))
        edge_ratio = max(0.0, min(1.0, edge_ratio))

        piece_presence = 0.55 * edge_ratio + 0.45 * std_ratio
        if edge_ratio > 0.65 or std_ratio > 0.65:
            piece_presence = max(piece_presence, 0.90)

        empty_score = max(0.0, min(1.0, 1.0 - piece_presence))
        scores: dict[str, float] = {EMPTY_KEY: empty_score}

        # Fast-path: clearly empty squares skip template matching completely
        if piece_presence < 0.08:
            for label in PIECE_LABELS:
                scores[label] = 0.0
            return scores

        # Shift-tolerant (+-4 px) TM_CCOEFF_NORMED on both grayscale and Sobel edges
        for label, variants in self.piece_templates.items():
            best_sim = 0.0
            for _, _, inner_g, inner_e in variants:
                res_g = cv2.matchTemplate(gray, inner_g, cv2.TM_CCOEFF_NORMED)
                res_e = cv2.matchTemplate(edge, inner_e, cv2.TM_CCOEFF_NORMED)
                blended = float(np.max(0.65 * res_g + 0.35 * res_e))
                if blended > best_sim:
                    best_sim = blended

            scores[label] = piece_presence * max(0.0, min(1.0, best_sim))

        return scores

    def score_board(
        self,
        board_img: np.ndarray,
        white_bottom: bool,
    ) -> dict[chess.Square, dict[str, float]]:
        """Score all 64 squares of a captured board image."""
        cells = split_board_to_cells(board_img)
        result: dict[chess.Square, dict[str, float]] = {}
        for r in range(8):
            for c in range(8):
                sq = grid_to_square(r, c, white_bottom)
                result[sq] = self.score_cell(cells[r][c])
        return result


class BoardVisionTracker:
    """Combines frame diffing, 200ms debounce, template matching, and python-chess validation."""

    def __init__(
        self,
        template_library: TemplateLibrary,
        white_bottom: bool = True,
        debounce_ms: int = 200,
        motion_threshold: float = 5.5,
        change_threshold: float = 4.5,
        min_move_delta: float = 0.55,
    ) -> None:
        self.templates = template_library
        self.white_bottom = white_bottom
        self.debounce_sec = max(0.05, debounce_ms / 1000.0)
        self.motion_threshold = motion_threshold
        self.change_threshold = change_threshold
        self.min_move_delta = min_move_delta

        self.board = chess.Board()
        self._prev_small_gray: Optional[np.ndarray] = None
        self._last_settled_gray: Optional[np.ndarray] = None
        self._pending_stable: bool = False
        self._last_motion_time: float = 0.0
        self._last_resync_signature: Optional[str] = None

    def reset_game(self, fen: Optional[str] = None) -> None:
        """Reset tracked chess game state to starting position (or explicit FEN)."""
        self.board = chess.Board(fen) if fen else chess.Board()
        self._prev_small_gray = None
        self._last_settled_gray = None
        self._pending_stable = False
        self._last_motion_time = 0.0
        self._last_resync_signature = None

    def set_orientation(self, white_bottom: bool) -> None:
        """Update board orientation (White at bottom vs Black at bottom)."""
        if self.white_bottom != white_bottom:
            self.white_bottom = white_bottom
            self.clear_frame_cache()

    def clear_frame_cache(self) -> None:
        """Force re-evaluation on next settled frame (e.g. after recalibration)."""
        self._prev_small_gray = None
        self._last_settled_gray = None
        self._pending_stable = False
        self._last_resync_signature = None

    @staticmethod
    def _to_diff_gray(board_img: np.ndarray) -> np.ndarray:
        if board_img.ndim == 3:
            if board_img.shape[2] == 4:
                gray = cv2.cvtColor(board_img, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(board_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = board_img
        return cv2.resize(
            gray,
            (DIFF_BOARD_SIZE, DIFF_BOARD_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _max_cell_mad(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
        """Return maximum per-square mean absolute difference across the 8x8 board."""
        diff = cv2.absdiff(frame_a, frame_b).astype(np.float32)
        cell_means = diff.reshape(8, 32, 8, 32).mean(axis=(1, 3))
        return float(np.max(cell_means))

    def process_frame(
        self,
        board_img: np.ndarray,
        now: Optional[float] = None,
        pointer_busy: bool = False,
    ) -> Optional[BoardUpdate]:
        """Ingest a live captured board frame with diffing, drag guard, & 200ms debounce."""
        if not self.templates.is_loaded():
            return None

        timestamp = time.monotonic() if now is None else now
        small_gray = self._to_diff_gray(board_img)

        # Never commit a move while the user is actively holding down the left mouse button
        if pointer_busy:
            self._prev_small_gray = small_gray
            self._last_motion_time = timestamp
            self._pending_stable = True
            return None

        if self._prev_small_gray is None:
            self._prev_small_gray = small_gray
            self._last_settled_gray = small_gray
            self._pending_stable = False
            self._last_motion_time = timestamp
            return self.detect_move_from_frame(board_img)

        frame_motion = self._max_cell_mad(small_gray, self._prev_small_gray)
        self._prev_small_gray = small_gray

        if frame_motion > self.motion_threshold:
            self._last_motion_time = timestamp
            self._pending_stable = True
            return None

        if not self._pending_stable:
            return None

        if (timestamp - self._last_motion_time) < self.debounce_sec:
            return None

        self._pending_stable = False
        if self._last_settled_gray is not None:
            settled_diff = self._max_cell_mad(small_gray, self._last_settled_gray)
            if settled_diff < self.change_threshold:
                return None

        self._last_settled_gray = small_gray
        return self.detect_move_from_frame(board_img)

    @staticmethod
    def _board_total_score(
        board: chess.Board,
        score_matrix: dict[chess.Square, dict[str, float]],
    ) -> float:
        total = 0.0
        for sq in chess.SQUARES:
            lbl = piece_to_label(board.piece_at(sq))
            total += score_matrix[sq].get(lbl, 0.0)
        return total

    @staticmethod
    def _move_delta_score(
        board: chess.Board,
        move: chess.Move,
        score_matrix: dict[chess.Square, dict[str, float]],
    ) -> float:
        """Compute exact total-board score gain `score(after) - score(before)` for one move."""
        changed = _board_changed_squares(board, move)
        before_sum = 0.0
        for sq in changed:
            before_sum += score_matrix[sq].get(piece_to_label(board.piece_at(sq)), 0.0)

        board.push(move)
        after_sum = 0.0
        for sq in changed:
            after_sum += score_matrix[sq].get(piece_to_label(board.piece_at(sq)), 0.0)
        board.pop()

        return after_sum - before_sum

    @staticmethod
    def _count_mismatched_squares(
        board: chess.Board,
        score_matrix: dict[chess.Square, dict[str, float]],
    ) -> int:
        mismatches = 0
        for sq in chess.SQUARES:
            expected_lbl = piece_to_label(board.piece_at(sq))
            expected_score = score_matrix[sq].get(expected_lbl, 0.0)
            best_score = max(score_matrix[sq].values())
            if (best_score - expected_score) > 0.25:
                mismatches += 1
        return mismatches

    @staticmethod
    def _board_visibility_stats(
        score_matrix: dict[chess.Square, dict[str, float]],
    ) -> tuple[int, float]:
        """Return (confident_square_count, avg_best_score) to detect window occlusion."""
        best_scores = [max(score_matrix[sq].values()) for sq in chess.SQUARES]
        confident = sum(1 for sc in best_scores if sc >= 0.55)
        avg_best = float(sum(best_scores) / 64.0)
        return confident, avg_best

    def _try_self_heal_resync(
        self,
        score_matrix: dict[chess.Square, dict[str, float]],
        fen_before: str,
    ) -> Optional[BoardUpdate]:
        """Reconstruct board state cleanly if tracking ever drifts out of sync on a clear board."""
        best_labels: dict[chess.Square, str] = {}
        best_scores: list[float] = []
        for sq in chess.SQUARES:
            lbl, sc = max(score_matrix[sq].items(), key=lambda kv: kv[1])
            best_labels[sq] = lbl
            best_scores.append(sc)

        min_sc = min(best_scores)
        avg_sc = float(sum(best_scores) / 64.0)
        if avg_sc < 0.80 or min_sc < 0.50:
            self._last_resync_signature = None
            return None

        reconstructed = chess.Board.empty()
        w_kings = 0
        b_kings = 0
        for sq, lbl in best_labels.items():
            if lbl == EMPTY_KEY:
                continue
            piece = LABEL_TO_PIECE[lbl]
            # Pawns cannot exist on rank 1 or rank 8
            rank = chess.square_rank(sq)
            if piece.piece_type == chess.PAWN and rank in (0, 7):
                return None
            if piece.piece_type == chess.KING:
                if piece.color == chess.WHITE:
                    w_kings += 1
                else:
                    b_kings += 1
            reconstructed.set_piece_at(sq, piece)

        if w_kings != 1 or b_kings != 1:
            return None

        # Infer turn by checking which side's pieces changed since last known board
        w_changed = 0
        b_changed = 0
        for sq in chess.SQUARES:
            old_p = self.board.piece_at(sq)
            new_p = reconstructed.piece_at(sq)
            if old_p != new_p:
                if (old_p and old_p.color == chess.WHITE) or (
                    new_p and new_p.color == chess.WHITE
                ):
                    w_changed += 1
                if (old_p and old_p.color == chess.BLACK) or (
                    new_p and new_p.color == chess.BLACK
                ):
                    b_changed += 1

        if w_changed > b_changed:
            inferred_turn = chess.BLACK
        elif b_changed > w_changed:
            inferred_turn = chess.WHITE
        else:
            inferred_turn = self.board.turn

        reconstructed.turn = inferred_turn

        # Restore castling rights whenever King and Rook occupy their home squares
        castling_mask = 0
        if (
            reconstructed.piece_at(chess.E1) == LABEL_TO_PIECE["wK"]
            and reconstructed.piece_at(chess.H1) == LABEL_TO_PIECE["wR"]
        ):
            castling_mask |= chess.BB_H1
        if (
            reconstructed.piece_at(chess.E1) == LABEL_TO_PIECE["wK"]
            and reconstructed.piece_at(chess.A1) == LABEL_TO_PIECE["wR"]
        ):
            castling_mask |= chess.BB_A1
        if (
            reconstructed.piece_at(chess.E8) == LABEL_TO_PIECE["bK"]
            and reconstructed.piece_at(chess.H8) == LABEL_TO_PIECE["bR"]
        ):
            castling_mask |= chess.BB_H8
        if (
            reconstructed.piece_at(chess.E8) == LABEL_TO_PIECE["bK"]
            and reconstructed.piece_at(chess.A8) == LABEL_TO_PIECE["bR"]
        ):
            castling_mask |= chess.BB_A8
        reconstructed.castling_rights = castling_mask
        reconstructed.fullmove_number = self.board.fullmove_number

        # Validate legality (e.g. side not to move cannot be in check)
        if not reconstructed.is_valid():
            reconstructed.turn = not reconstructed.turn
            if not reconstructed.is_valid():
                return None

        sig = reconstructed.board_fen()
        if avg_sc < 0.86 and self._last_resync_signature != sig:
            self._last_resync_signature = sig
            return None

        self._last_resync_signature = None
        self.board = reconstructed
        return BoardUpdate(
            fen_before=fen_before,
            fen_after=self.board.fen(),
            moves_applied=[],
            was_reset=True,
            confidence=avg_sc,
        )

    def detect_move_from_frame(self, board_img: np.ndarray) -> Optional[BoardUpdate]:
        """Match a settled board frame against legal moves, occlusion guard, undo, & resync."""
        if not self.templates.is_loaded():
            return None

        score_matrix = self.templates.score_board(board_img, self.white_bottom)
        confident_squares, avg_best = self._board_visibility_stats(score_matrix)

        # Occlusion guard: ignore frames covered by File Explorer, popups, or Alt-Tab windows
        if confident_squares < 56 or avg_best < 0.62:
            return None

        fen_before = self.board.fen()
        current_score = self._board_total_score(self.board, score_matrix)
        current_mismatches = self._count_mismatched_squares(self.board, score_matrix)

        if current_mismatches == 0:
            self._last_resync_signature = None
            return None

        # 1. Check automatic new-game reset (board returned to starting position)
        if self.board.board_fen() != chess.STARTING_BOARD_FEN:
            start_board = chess.Board()
            start_mismatches = self._count_mismatched_squares(start_board, score_matrix)
            if start_mismatches <= 2:
                start_delta = (
                    self._board_total_score(start_board, score_matrix) - current_score
                )
                if start_delta > 1.2:
                    self.board = start_board
                    self._last_resync_signature = None
                    return BoardUpdate(
                        fen_before=fen_before,
                        fen_after=self.board.fen(),
                        moves_applied=[],
                        was_reset=True,
                        confidence=min(1.0, start_delta / 4.0),
                    )

        # 2. Evaluate all legal 1-ply forward moves
        legal_moves = list(self.board.legal_moves)
        scored_1ply: list[tuple[float, int, chess.Move]] = []
        for move in legal_moves:
            delta = self._move_delta_score(self.board, move, score_matrix)
            scored_1ply.append((delta, 99, move))

        scored_1ply.sort(key=lambda item: item[0], reverse=True)

        # Compute exact mismatch count for top-5 1-ply candidates
        best_1ply_delta = -999.0
        best_1ply_mismatches = 99
        best_1ply_move: Optional[chess.Move] = None

        for delta, _, move in scored_1ply[:6]:
            self.board.push(move)
            mm = self._count_mismatched_squares(self.board, score_matrix)
            self.board.pop()
            if (mm < best_1ply_mismatches) or (
                mm == best_1ply_mismatches and delta > best_1ply_delta
            ):
                best_1ply_mismatches = mm
                best_1ply_delta = delta
                best_1ply_move = move

        # Fast-path: clean 1-ply legal move explaining virtually the entire board
        if (
            best_1ply_move is not None
            and best_1ply_delta >= self.min_move_delta
            and best_1ply_mismatches <= 1
        ):
            self.board.push(best_1ply_move)
            self._last_resync_signature = None
            return BoardUpdate(
                fen_before=fen_before,
                fen_after=self.board.fen(),
                moves_applied=[best_1ply_move.uci()],
                was_reset=False,
                confidence=min(1.0, best_1ply_delta / 2.0),
            )

        # 3. Check 2-ply catch-up (e.g. instant bot reply inside debounce window)
        best_2ply_delta = -999.0
        best_2ply_mismatches = 99
        best_2ply_pair: Optional[tuple[chess.Move, chess.Move]] = None

        if scored_1ply and (best_1ply_mismatches >= 2 or best_1ply_delta < self.min_move_delta):
            candidate_firsts: list[chess.Move] = []
            seen_firsts: set[chess.Move] = set()
            for _, _, m in scored_1ply[:10]:
                candidate_firsts.append(m)
                seen_firsts.add(m)

            for _, _, m in scored_1ply[10:]:
                from_lbl = piece_to_label(self.board.piece_at(m.from_square))
                if (
                    score_matrix[m.from_square][EMPTY_KEY]
                    > score_matrix[m.from_square].get(from_lbl, 0.0) + 0.15
                ):
                    if m not in seen_firsts:
                        candidate_firsts.append(m)
                        seen_firsts.add(m)
                if len(candidate_firsts) >= 24:
                    break

            for m1 in candidate_firsts:
                d1 = self._move_delta_score(self.board, m1, score_matrix)
                self.board.push(m1)
                for m2 in self.board.legal_moves:
                    d2 = self._move_delta_score(self.board, m2, score_matrix)
                    total_d = d1 + d2
                    if total_d > best_2ply_delta:
                        best_2ply_delta = total_d
                        best_2ply_pair = (m1, m2)
                self.board.pop()

            if best_2ply_pair is not None:
                self.board.push(best_2ply_pair[0])
                self.board.push(best_2ply_pair[1])
                best_2ply_mismatches = self._count_mismatched_squares(
                    self.board, score_matrix
                )
                self.board.pop()
                self.board.pop()

        if (
            best_2ply_pair is not None
            and best_2ply_mismatches <= 2
            and best_2ply_delta >= self.min_move_delta * 1.7
            and (
                best_2ply_mismatches < best_1ply_mismatches
                or best_2ply_delta > best_1ply_delta + 0.65
            )
        ):
            m1, m2 = best_2ply_pair
            self.board.push(m1)
            self.board.push(m2)
            self._last_resync_signature = None
            return BoardUpdate(
                fen_before=fen_before,
                fen_after=self.board.fen(),
                moves_applied=[m1.uci(), m2.uci()],
                was_reset=False,
                confidence=min(1.0, best_2ply_delta / 4.0),
            )

        # 4. Check Undo / Cancelled-Drag Rollback & Last-Move Replacement
        if len(self.board.move_stack) >= 1 and current_mismatches >= 2:
            last_move = self.board.pop()
            prev1_score = self._board_total_score(self.board, score_matrix)
            prev1_mm = self._count_mismatched_squares(self.board, score_matrix)

            # 4a. Board reverted to exact position before last move (e.g. cancelled drag / undo)
            if prev1_mm <= 1 and prev1_score > current_score + 0.60:
                self._last_resync_signature = None
                return BoardUpdate(
                    fen_before=fen_before,
                    fen_after=self.board.fen(),
                    moves_applied=[],
                    was_reset=True,
                    confidence=min(1.0, (prev1_score - current_score) / 2.0),
                )

            # 4b. Replace wrong last move with actual legal move from previous position
            best_alt_delta = -999.0
            best_alt_move: Optional[chess.Move] = None
            for alt in self.board.legal_moves:
                if alt == last_move:
                    continue
                d = self._move_delta_score(self.board, alt, score_matrix)
                if d > best_alt_delta:
                    best_alt_delta = d
                    best_alt_move = alt

            if best_alt_move is not None:
                self.board.push(best_alt_move)
                alt_score = self._board_total_score(self.board, score_matrix)
                alt_mm = self._count_mismatched_squares(self.board, score_matrix)
                if alt_mm <= 1 and alt_score > current_score + 0.80:
                    self._last_resync_signature = None
                    return BoardUpdate(
                        fen_before=fen_before,
                        fen_after=self.board.fen(),
                        moves_applied=[best_alt_move.uci()],
                        was_reset=True,
                        confidence=min(1.0, (alt_score - current_score) / 2.0),
                    )
                self.board.pop()

            # 4c. 2-ply Takeback (user clicked Takeback against a bot)
            if len(self.board.move_stack) >= 1:
                prev_move2 = self.board.pop()
                prev2_score = self._board_total_score(self.board, score_matrix)
                prev2_mm = self._count_mismatched_squares(self.board, score_matrix)
                if prev2_mm <= 1 and prev2_score > current_score + 1.20:
                    self._last_resync_signature = None
                    return BoardUpdate(
                        fen_before=fen_before,
                        fen_after=self.board.fen(),
                        moves_applied=[],
                        was_reset=True,
                        confidence=min(1.0, (prev2_score - current_score) / 4.0),
                    )
                self.board.push(prev_move2)

            self.board.push(last_move)

        # 5. Accept 1-ply legal move with 2-3 mismatches (e.g., cursor partially covering 1 square)
        if (
            best_1ply_move is not None
            and best_1ply_delta >= self.min_move_delta
            and best_1ply_mismatches <= 3
            and best_1ply_mismatches < current_mismatches
        ):
            self.board.push(best_1ply_move)
            self._last_resync_signature = None
            return BoardUpdate(
                fen_before=fen_before,
                fen_after=self.board.fen(),
                moves_applied=[best_1ply_move.uci()],
                was_reset=False,
                confidence=min(1.0, best_1ply_delta / 2.0),
            )

        # 6. Self-healing board resync fallback if completely out of sync on a clear board
        if current_mismatches >= 3 and confident_squares >= 60:
            return self._try_self_heal_resync(score_matrix, fen_before)

        return None
