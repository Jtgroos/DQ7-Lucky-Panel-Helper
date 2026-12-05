from __future__ import annotations

import threading
import tkinter as tk
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk


APP_TITLE = "Lucky Panel Solver - V0.2"
MAX_PREVIEW_SIZE = (1080, 680)
CAPTURE_INTERVAL_MS = 33
WATCH_INTERVAL_MS = 33
MAX_TRACK_FRAMES = 240
MIN_TRACKED_POINTS = 4
BACK_GRID_THRESHOLD = 0.65
MAX_FINAL_FACE_UP_CARDS = 1
PAIR_MATCH_THRESHOLD = 0.35
CARD_MATCH_THRESHOLD = 0.42
CARD_MATCH_MARGIN = 0.08
CARD_DESCRIPTOR_WEIGHT = 0.70
CARD_IMAGE_WEIGHT = 0.30
SPECIAL_MATCH_THRESHOLD = 0.35
EXPECTED_SWAPS_PER_ROUND = (2, 3, 5, 7)
STABLE_FRAME_COUNT = 24
TILE_CHANGE_THRESHOLD = 4.0
MAX_CACHED_TILE_CLASSIFICATIONS = 512
CARD_CONTENT_MARGIN = 0.12

GRID_PRESETS = {
    "Round 1 - 4 x 3": (3, 4),
    "Round 2 - 4 x 4": (4, 4),
    "Round 3 - 5 x 4": (4, 5),
    "Round 4 - 6 x 4": (4, 6),
}
SPECIAL_LABELS = ("Silver Slime", "Gold Star", "Reshuffle Demon")
SPECIAL_TEMPLATE_KEYS = {
    "Silver Slime": "silver_slime",
    "Gold Star": "gold_star",
    "Reshuffle Demon": "reshuffle_demon",
}
SPECIAL_TEMPLATE_PATH = (
    Path.home() / "AppData" / "Local" / "LuckyPanelSolver" / "special_templates.npz"
)
_SIFT = cv2.SIFT_create(nfeatures=160)
_SIFT_MATCHER = cv2.BFMatcher(cv2.NORM_L2)


@dataclass(frozen=True)
class TrackResult:
    destinations: tuple[int, ...]
    confidences: tuple[float, ...]
    final_frame: np.ndarray
    tracking_start: int


@dataclass(frozen=True)
class SwapDecision:
    candidate_swaps: tuple[tuple[int, int], ...]
    pending_confirmations: tuple[tuple[int, int, int], ...]
    confirmed_swaps: tuple[tuple[int, int], ...]
    tracked_labels: tuple[str, ...]


@dataclass(frozen=True)
class SwapReviewStep:
    frame_index: int
    visible_labels: tuple[str | None, ...]
    match_scores: tuple[float | None, ...]
    match_sources: tuple[str, ...]
    decision: SwapDecision


def grid_centers(rows: int, columns: int, width: int, height: int) -> np.ndarray:
    cell_width = width / columns
    cell_height = height / rows
    return np.array(
        [
            ((column + 0.5) * cell_width, (row + 0.5) * cell_height)
            for row in range(rows)
            for column in range(columns)
        ],
        dtype=np.float32,
    )


def blue_back_mask(
    frame: np.ndarray, rows: int, columns: int
) -> tuple[bool, ...]:
    """Return which grid cells appear to show the game's blue card back."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    detected: list[bool] = []

    for row in range(rows):
        y1 = int((row + 0.18) * height / rows)
        y2 = int((row + 0.82) * height / rows)
        for column in range(columns):
            x1 = int((column + 0.18) * width / columns)
            x2 = int((column + 0.82) * width / columns)
            tile = hsv[y1:y2, x1:x2]
            if tile.size == 0:
                detected.append(False)
                continue
            blue = (
                (tile[:, :, 0] >= 85)
                & (tile[:, :, 0] <= 135)
                & (tile[:, :, 1] >= 70)
                & (tile[:, :, 2] >= 45)
            )
            detected.append(float(np.mean(blue)) >= 0.16)

    return tuple(detected)


def blue_back_fraction(frame: np.ndarray, rows: int, columns: int) -> float:
    """Estimate how many grid cells show the game's blue card back."""
    mask = blue_back_mask(frame, rows, columns)
    return sum(mask) / len(mask)


def card_presence_fraction(frame: np.ndarray, rows: int, columns: int) -> float:
    """Reject gameplay frames where matches have already been removed."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    detected = 0
    total = rows * columns

    for row in range(rows):
        y1 = int((row + 0.18) * height / rows)
        y2 = int((row + 0.82) * height / rows)
        for column in range(columns):
            x1 = int((column + 0.18) * width / columns)
            x2 = int((column + 0.82) * width / columns)
            tile = hsv[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            present = (tile[:, :, 2] >= 125) & (
                (tile[:, :, 1] >= 45) | (tile[:, :, 2] >= 175)
            )
            if float(np.mean(present)) >= 0.18:
                detected += 1

    return detected / total


def frame_difference(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        return float("inf")
    return float(np.mean(cv2.absdiff(first, second)))


def extract_card_tiles(board: np.ndarray, rows: int, columns: int) -> list[np.ndarray]:
    height, width = board.shape[:2]
    return [
        board[
            int(row * height / rows) : int((row + 1) * height / rows),
            int(column * width / columns) : int((column + 1) * width / columns),
        ].copy()
        for row in range(rows)
        for column in range(columns)
    ]


def _card_descriptors(tile: np.ndarray) -> np.ndarray | None:
    height, width = tile.shape[:2]
    if height < 16 or width < 16:
        return None
    content = card_content_region(tile)
    resized = cv2.resize(content, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, descriptors = _SIFT.detectAndCompute(gray, None)
    return descriptors


def crop_card_region(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if height < 32 or width < 32:
        return image

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 110)).astype(np.uint8) * 255
    kernel_size = max(3, int(min(height, width) * 0.02))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[tuple[int, int, int, int, float]] = []
    for contour in contours:
        x, y, card_width, card_height = cv2.boundingRect(contour)
        ratio = card_width / card_height
        area_fraction = (card_width * card_height) / (width * height)
        if 0.65 <= ratio <= 1.6 and area_fraction >= 0.45:
            candidates.append((x, y, card_width, card_height, area_fraction))
    if not candidates:
        return image

    x, y, card_width, card_height, _area = max(
        candidates, key=lambda candidate: candidate[4]
    )
    if card_width >= width * 0.95 or card_height >= height * 0.95:
        return image
    return image[y : y + card_height, x : x + card_width].copy()


def card_content_region(image: np.ndarray) -> np.ndarray:
    image = crop_card_region(image)
    height, width = image.shape[:2]
    margin_y = int(height * CARD_CONTENT_MARGIN)
    margin_x = int(width * CARD_CONTENT_MARGIN)
    return image[margin_y : height - margin_y, margin_x : width - margin_x]


def _card_match_score(
    first: np.ndarray | None, second: np.ndarray | None
) -> float:
    if first is None or second is None or len(first) < 2 or len(second) < 2:
        return 0.0
    matches = _SIFT_MATCHER.knnMatch(first, second, k=2)
    good_matches = sum(
        1
        for pair in matches
        if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
    )
    return good_matches / min(len(first), len(second))


def _card_image_similarity_features(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    content = card_content_region(image)
    if content.size == 0:
        return None
    content = cv2.resize(content, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
    histogram = cv2.calcHist(
        [content], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]
    )
    cv2.normalize(histogram, histogram, norm_type=cv2.NORM_L1)
    return gray, histogram


def _card_image_similarity_from_features(
    first: tuple[np.ndarray, np.ndarray] | None,
    second: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    if first is None or second is None:
        return 0.0
    first_gray, first_histogram = first
    second_gray, second_histogram = second
    correlation = float(
        cv2.matchTemplate(
            first_gray,
            second_gray,
            cv2.TM_CCOEFF_NORMED,
        )[0, 0]
    )
    if not np.isfinite(correlation):
        structure_score = 0.0
    else:
        structure_score = float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))

    color_distance = float(
        cv2.compareHist(
            first_histogram,
            second_histogram,
            cv2.HISTCMP_BHATTACHARYYA,
        )
    )
    color_score = float(np.clip(1.0 - color_distance, 0.0, 1.0))
    return 0.35 * structure_score + 0.65 * color_score


def card_image_similarity_score(first: np.ndarray, second: np.ndarray) -> float:
    return _card_image_similarity_from_features(
        _card_image_similarity_features(first),
        _card_image_similarity_features(second),
    )


def _confident_card_match(
    scores: list[float], labels: list[str]
) -> tuple[str | None, float]:
    """Return a card label only when its artwork match is distinct from other labels."""
    best_by_label: dict[str, float] = {}
    label_names: dict[str, str] = {}
    for label, score in zip(labels, scores):
        key = label.casefold()
        best_by_label[key] = max(score, best_by_label.get(key, float("-inf")))
        label_names.setdefault(key, label)

    ranked = sorted(best_by_label.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return None, 0.0
    best_key, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if (
        best_score < CARD_MATCH_THRESHOLD
        or best_score - second_score < CARD_MATCH_MARGIN
    ):
        return None, best_score
    return label_names[best_key], best_score


def is_solo_allowed_card(label: str) -> bool:
    key = " ".join(label.split()).casefold()
    return (
        "silver slime" in key
        or "metal slime" in key
        or "star" in key
        or "reshuffle" in key
        or "demon" in key
    )


def unpaired_normal_card_labels(labels: list[str]) -> dict[str, str]:
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for label in labels:
        key = " ".join(label.split()).casefold()
        counts[key] = counts.get(key, 0) + 1
        names.setdefault(key, " ".join(label.split()))
    return {
        key: names[key]
        for key, count in counts.items()
        if count % 2 and not is_solo_allowed_card(names[key])
    }


def infer_shuffle_swaps(
    observations: list[tuple[str | None, ...]],
    initial_labels: list[str],
    rows: int,
    columns: int,
    confirmation_frames: int = 3,
    round_index: int | None = None,
    decision_log: list[SwapDecision] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Infer stable pairwise exchanges from per-cell artwork observations."""
    if rows < 1 or columns < 1:
        raise ValueError("The card grid dimensions must be positive.")
    card_count = rows * columns
    if len(initial_labels) != card_count:
        raise ValueError("The initial card labels do not match the grid size.")
    if any(not label.strip() for label in initial_labels):
        raise ValueError("Every card needs a label before swap detection.")
    if confirmation_frames < 1:
        raise ValueError("Swap confirmation requires at least one frame.")

    state = [label.strip().casefold() for label in initial_labels]
    pending: dict[tuple[int, int], int] = {}
    moves: list[tuple[int, int]] = []
    expected_moves: int | None = None
    if round_index is not None:
        if round_index < 0 or round_index >= len(EXPECTED_SWAPS_PER_ROUND):
            raise ValueError("The round index must be between 0 and 3.")
        expected_moves = EXPECTED_SWAPS_PER_ROUND[round_index]

    for observation in observations:
        if len(observation) != card_count:
            raise ValueError("A card observation does not match the grid size.")
        visible = [
            label.strip().casefold() if label is not None else None
            for label in observation
        ]
        if expected_moves is not None and len(moves) >= expected_moves:
            if decision_log is not None:
                decision_log.append(
                    SwapDecision((), (), (), tuple(state))
                )
            continue
        candidates = {
            (first, second)
            for first in range(card_count)
            for second in range(first + 1, card_count)
            if state[first] != state[second]
            and visible[first] == state[second]
            and visible[second] == state[first]
        }
        pending = {
            pair: count
            for pair, count in pending.items()
            if pair in candidates
        }
        for pair in candidates:
            pending[pair] = pending.get(pair, 0) + 1

        confirmed = [
            pair for pair, count in pending.items() if count >= confirmation_frames
        ]
        if confirmed and expected_moves is not None:
            confirmed = confirmed[: max(0, expected_moves - len(moves))]
        if confirmed:
            used_cells: set[int] = set()
            for first, second in confirmed:
                if first in used_cells or second in used_cells:
                    raise ValueError("Overlapping simultaneous card swaps are ambiguous.")
                used_cells.update((first, second))
            for first, second in sorted(confirmed):
                state[first], state[second] = state[second], state[first]
                moves.append((first, second))
                if expected_moves is not None and len(moves) >= expected_moves:
                    break
            pending.clear()
        if decision_log is not None:
            decision_log.append(
                SwapDecision(
                    candidate_swaps=tuple(sorted(candidates)),
                    pending_confirmations=tuple(
                        (first, second, count)
                        for (first, second), count in sorted(pending.items())
                    ),
                    confirmed_swaps=tuple(sorted(confirmed)),
                    tracked_labels=tuple(state),
                )
            )

    return tuple(moves)


def destinations_from_swaps(
    card_count: int, moves: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    """Convert cell-to-cell swaps into original-card destination indices."""
    if card_count < 1:
        raise ValueError("The card count must be positive.")
    cards_at_cells = list(range(card_count))
    for first, second in moves:
        if (
            first < 0
            or second < 0
            or first >= card_count
            or second >= card_count
            or first == second
        ):
            raise ValueError("A swap contains an invalid pair of card positions.")
        cards_at_cells[first], cards_at_cells[second] = (
            cards_at_cells[second],
            cards_at_cells[first],
        )
    destinations = [0] * card_count
    for cell, card in enumerate(cards_at_cells):
        destinations[card] = cell
    return tuple(destinations)


def detect_shuffle_swaps(
    frames: list[np.ndarray | bytes],
    rows: int,
    columns: int,
    grid_bounds: tuple[int, int, int, int] | None = None,
    initial_labels: list[str] | None = None,
    round_index: int | None = None,
    review_steps: list[SwapReviewStep] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Detect repeated, face-up card-pair exchanges in the captured grid."""
    if review_steps is not None:
        review_steps.clear()
    if rows < 1 or columns < 1:
        raise ValueError("The card grid dimensions must be positive.")
    if len(frames) < 3:
        return ()

    def decode_frame(frame: np.ndarray | bytes) -> np.ndarray:
        if isinstance(frame, bytes):
            decoded = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("A buffered shuffle frame could not be decoded.")
            return decoded
        return frame

    first_frame = decode_frame(frames[0])
    height, width = first_frame.shape[:2]
    if grid_bounds is None:
        grid_bounds = (0, 0, width, height)
    grid_x1, grid_y1, grid_x2, grid_y2 = grid_bounds
    if (
        grid_x1 < 0
        or grid_y1 < 0
        or grid_x2 > width
        or grid_y2 > height
        or grid_x2 <= grid_x1
        or grid_y2 <= grid_y1
    ):
        raise ValueError("The tracked grid bounds are outside the captured frames.")

    first_grid = first_frame[grid_y1:grid_y2, grid_x1:grid_x2]
    initial_tiles = extract_card_tiles(first_grid, rows, columns)
    labels = (
        initial_labels
        if initial_labels is not None
        else identify_card_labels(first_grid, rows, columns)
    )
    if len(labels) != rows * columns:
        raise ValueError("The initial card labels do not match the grid size.")
    template_descriptors = [_card_descriptors(tile) for tile in initial_tiles]
    if any(descriptors is None for descriptors in template_descriptors):
        raise ValueError(
            "Could not read artwork from every card in the initial face-up frame."
        )

    def tile_preview(tile: np.ndarray) -> np.ndarray:
        height, width = tile.shape[:2]
        content = tile[
            int(height * 0.08) : int(height * 0.92),
            int(width * 0.08) : int(width * 0.92),
        ]
        return cv2.resize(content, (48, 48), interpolation=cv2.INTER_AREA)

    def tile_cache_key(preview: np.ndarray) -> bytes:
        return cv2.resize(
            preview, (64, 64), interpolation=cv2.INTER_CUBIC
        ).tobytes()

    previous_previews = [tile_preview(tile) for tile in initial_tiles]
    previous_visible: list[str | None] = list(labels)
    classification_cache: dict[bytes, tuple[str, float | None]] = {}
    for preview, label in zip(previous_previews, labels):
        classification_cache.setdefault(tile_cache_key(preview), (label, None))

    if review_steps is not None:
        review_steps.append(
            SwapReviewStep(
                frame_index=0,
                visible_labels=tuple(labels),
                match_scores=tuple(None for _ in labels),
                match_sources=tuple("starting face-up label" for _ in labels),
                decision=SwapDecision((), (), (), tuple(labels)),
            )
        )

    observations: list[tuple[str | None, ...]] = []
    match_scores_by_frame: list[tuple[float | None, ...]] = []
    match_sources_by_frame: list[tuple[str, ...]] = []
    for captured_frame in frames[1:]:
        frame = decode_frame(captured_frame)
        if frame.shape[:2] != (height, width):
            raise ValueError("Captured frames changed size; restart the capture.")
        board = frame[grid_y1:grid_y2, grid_x1:grid_x2]
        visible: list[str | None] = []
        match_scores: list[float | None] = []
        match_sources: list[str] = []
        for index, tile in enumerate(extract_card_tiles(board, rows, columns)):
            preview = tile_preview(tile)
            difference = cv2.absdiff(preview, previous_previews[index])
            if float(np.mean(difference)) < TILE_CHANGE_THRESHOLD:
                visible.append(previous_visible[index])
                match_scores.append(None)
                match_sources.append("unchanged; reused prior label")
                continue

            cache_key = tile_cache_key(preview)
            if cache_key in classification_cache:
                label, score = classification_cache[cache_key]
                source = "reused cached artwork match"
            else:
                descriptors = _card_descriptors(tile)
                scores = [
                    CARD_DESCRIPTOR_WEIGHT * _card_match_score(template, descriptors)
                    + CARD_IMAGE_WEIGHT
                    * card_image_similarity_score(tile, initial_tiles[template_index])
                    for template_index, template in enumerate(template_descriptors)
                ]
                label, score = _confident_card_match(scores, labels)
                best_index = max(range(len(scores)), key=scores.__getitem__)
                source = f"matched {label}" if label is not None else (
                    "ambiguous artwork match; best candidate "
                    f"{labels[best_index]}"
                    if score >= CARD_MATCH_THRESHOLD
                    else f"unmatched; best candidate {labels[best_index]}"
                )
                if (
                    label is not None
                    and len(classification_cache) < MAX_CACHED_TILE_CLASSIFICATIONS
                ):
                    classification_cache[cache_key] = (label, score)
            previous_previews[index] = preview
            previous_visible[index] = label
            visible.append(label)
            match_scores.append(score)
            match_sources.append(source)
        observations.append(tuple(visible))
        match_scores_by_frame.append(tuple(match_scores))
        match_sources_by_frame.append(tuple(match_sources))

    confirmation_frames = 3
    if round_index is not None:
        if round_index < 0 or round_index >= len(EXPECTED_SWAPS_PER_ROUND):
            raise ValueError("The round index must be between 0 and 3.")
        confirmation_frames = 2 if round_index >= 2 else 3
    decision_log: list[SwapDecision] | None = [] if review_steps is not None else None
    moves = infer_shuffle_swaps(
        observations,
        labels,
        rows,
        columns,
        confirmation_frames=confirmation_frames,
        round_index=round_index,
        decision_log=decision_log,
    )
    if review_steps is not None and decision_log is not None:
        review_steps.extend(
            SwapReviewStep(
                frame_index=index,
                visible_labels=observation,
                match_scores=match_scores,
                match_sources=match_sources,
                decision=decision,
            )
            for index, (
                observation,
                match_scores,
                match_sources,
                decision,
            ) in enumerate(
                zip(
                    observations,
                    match_scores_by_frame,
                    match_sources_by_frame,
                    decision_log,
                ),
                start=1,
            )
        )
    return moves


def identify_card_labels(
    board: np.ndarray,
    rows: int,
    columns: int,
    special_templates: dict[str, np.ndarray] | None = None,
) -> list[str]:
    """Group visually matching artwork and apply calibrated special-card labels."""
    tiles = extract_card_tiles(board, rows, columns)
    descriptors = [_card_descriptors(tile) for tile in tiles]
    labels = [""] * len(tiles)
    templates = special_templates or {}

    template_descriptors = {
        label: _card_descriptors(tile)
        for label, tile in templates.items()
        if label in SPECIAL_LABELS
    }
    special_indices: set[int] = set()
    for index, card_descriptor in enumerate(descriptors):
        scores = [
            (_card_match_score(card_descriptor, template), label)
            for label, template in template_descriptors.items()
        ]
        if not scores:
            continue
        best_score, best_label = max(scores)
        if best_score >= SPECIAL_MATCH_THRESHOLD:
            labels[index] = best_label
            special_indices.add(index)

    pair_candidates = [
        (_card_match_score(descriptors[first], descriptors[second]), first, second)
        for first in range(len(tiles))
        for second in range(first + 1, len(tiles))
        if first not in special_indices and second not in special_indices
    ]
    paired_indices: set[int] = set()
    pair_number = 1
    for score, first, second in sorted(pair_candidates, reverse=True):
        if score < PAIR_MATCH_THRESHOLD:
            break
        if first in paired_indices or second in paired_indices:
            continue
        labels[first] = labels[second] = f"Pair {pair_number}"
        paired_indices.update((first, second))
        pair_number += 1

    for index, label in enumerate(labels):
        if not label:
            labels[index] = f"Unmatched card {index + 1}"
    return labels


def load_special_templates(path: Path = SPECIAL_TEMPLATE_PATH) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as saved:
        return {
            label: saved[key].copy()
            for label, key in SPECIAL_TEMPLATE_KEYS.items()
            if key in saved.files
        }


def _features_for_card(
    gray: np.ndarray, center: np.ndarray, cell_width: float, cell_height: float
) -> np.ndarray:
    x, y = center
    half_width = max(8, int(cell_width * 0.37))
    half_height = max(8, int(cell_height * 0.37))
    x1, x2 = max(0, int(x) - half_width), min(gray.shape[1], int(x) + half_width)
    y1, y2 = max(0, int(y) - half_height), min(gray.shape[0], int(y) + half_height)
    mask = np.zeros_like(gray)
    mask[y1:y2, x1:x2] = 255
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=36,
        qualityLevel=0.008,
        minDistance=4,
        mask=mask,
        blockSize=5,
    )
    if points is None:
        return np.empty((0, 1, 2), dtype=np.float32)
    return points.astype(np.float32)


def _hungarian(cost: np.ndarray) -> np.ndarray:
    """Return the minimum-cost one-to-one column assignment for a square matrix."""
    size = cost.shape[0]
    u = np.zeros(size + 1, dtype=np.float64)
    v = np.zeros(size + 1, dtype=np.float64)
    p = np.zeros(size + 1, dtype=np.int32)
    way = np.zeros(size + 1, dtype=np.int32)

    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        min_values = np.full(size + 1, np.inf, dtype=np.float64)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = np.inf
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = cost[row0 - 1, column - 1] - u[row0] - v[column]
                if current < min_values[column]:
                    min_values[column] = current
                    way[column] = column0
                if min_values[column] < delta:
                    delta = min_values[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    min_values[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    result = np.empty(size, dtype=np.int32)
    for column in range(1, size + 1):
        result[p[column] - 1] = column - 1
    return result


def track_shuffle(
    frames: list[np.ndarray],
    rows: int,
    columns: int,
    grid_bounds: tuple[int, int, int, int] | None = None,
) -> TrackResult:
    """Track card centers from the face-up layout through the shuffle."""
    if len(frames) < 3:
        raise ValueError("Capture at least three shuffle frames before solving.")

    height, width = frames[0].shape[:2]
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("Captured frames changed size; restart the capture.")
    if grid_bounds is None:
        grid_bounds = (0, 0, width, height)
    grid_x1, grid_y1, grid_x2, grid_y2 = grid_bounds
    if (
        grid_x1 < 0
        or grid_y1 < 0
        or grid_x2 > width
        or grid_y2 > height
        or grid_x2 <= grid_x1
        or grid_y2 <= grid_y1
    ):
        raise ValueError("The tracked grid bounds are outside the captured frames.")
    grid_width, grid_height = grid_x2 - grid_x1, grid_y2 - grid_y1
    first_grid = frames[0][grid_y1:grid_y2, grid_x1:grid_x2]
    if card_presence_fraction(first_grid, rows, columns) < 0.92:
        raise ValueError("The first captured frame must show the complete card grid.")
    if blue_back_fraction(first_grid, rows, columns) >= BACK_GRID_THRESHOLD:
        raise ValueError(
            "Start recording during the face-up preview, before the shuffle begins."
        )

    grid_offset = np.array([grid_x1, grid_y1], dtype=np.float32)
    slots = grid_centers(rows, columns, grid_width, grid_height) + grid_offset
    cell_width, cell_height = grid_width / columns, grid_height / rows
    previous_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    points_by_card = [
        _features_for_card(previous_gray, center, cell_width, cell_height)
        for center in slots
    ]
    if any(len(points) < MIN_TRACKED_POINTS for points in points_by_card):
        raise ValueError(
            "Could not find card features in every cell. Crop the full grid clearly "
            "and start during the face-up preview."
        )

    centers = slots.copy()
    valid_steps = np.zeros(rows * columns, dtype=np.float32)
    total_steps = np.zeros(rows * columns, dtype=np.float32)
    recovered_during_flip = np.zeros(rows * columns, dtype=bool)
    recent_motion: list[np.ndarray] = []
    tracking_start = 0

    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_centers = centers.copy()
        for card_index, points in enumerate(points_by_card):
            total_steps[card_index] += 1
            if len(points) < MIN_TRACKED_POINTS:
                continue

            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                previous_gray,
                gray,
                points,
                None,
                winSize=(31, 31),
                maxLevel=3,
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    20,
                    0.03,
                ),
            )
            if next_points is None or status is None:
                good_points = np.empty((0, 1, 2), dtype=np.float32)
            else:
                back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                    gray,
                    previous_gray,
                    next_points,
                    None,
                    winSize=(31, 31),
                    maxLevel=3,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        20,
                        0.03,
                    ),
                )
                if back_points is None or back_status is None:
                    good_points = np.empty((0, 1, 2), dtype=np.float32)
                else:
                    old_xy = points.reshape(-1, 2)
                    new_xy = next_points.reshape(-1, 2)
                    return_xy = back_points.reshape(-1, 2)
                    errors = np.linalg.norm(old_xy - return_xy, axis=1)
                    good = (
                        (status.reshape(-1) > 0)
                        & (back_status.reshape(-1) > 0)
                        & (errors < 2.5)
                    )
                    if np.count_nonzero(good) < MIN_TRACKED_POINTS:
                        good_points = np.empty((0, 1, 2), dtype=np.float32)
                    else:
                        displacement = new_xy[good] - old_xy[good]
                        median_displacement = np.median(displacement, axis=0)
                        inliers = (
                            np.linalg.norm(displacement - median_displacement, axis=1)
                            < 8.0
                        )
                        if np.count_nonzero(inliers) < MIN_TRACKED_POINTS:
                            good_points = np.empty((0, 1, 2), dtype=np.float32)
                        else:
                            next_centers[card_index] += median_displacement
                            good_points = new_xy[good][inliers].reshape(-1, 1, 2)
                            valid_steps[card_index] += 1

            if len(good_points) < MIN_TRACKED_POINTS:
                near_original_slot = (
                    np.linalg.norm(centers[card_index] - slots[card_index])
                    <= 0.18 * min(cell_width, cell_height)
                )
                if not recovered_during_flip[card_index] and near_original_slot:
                    recovered = _features_for_card(
                        gray, centers[card_index], cell_width, cell_height
                    )
                    if len(recovered) >= MIN_TRACKED_POINTS:
                        good_points = recovered
                        recovered_during_flip[card_index] = True
                        valid_steps[card_index] += 1
            points_by_card[card_index] = good_points.astype(np.float32)

        recent_motion.append(np.linalg.norm(next_centers - centers, axis=1))
        if len(recent_motion) > 3:
            recent_motion.pop(0)
        centers = next_centers
        previous_gray = gray

    final_frame = frames[-1][grid_y1:grid_y2, grid_x1:grid_x2]
    if card_presence_fraction(final_frame, rows, columns) < 0.92:
        raise ValueError(
            "The final frame is missing cards. Stop the capture after the shuffle "
            "settles and before you flip any panels."
        )
    minimum_back_fraction = (
        rows * columns - MAX_FINAL_FACE_UP_CARDS
    ) / (rows * columns)
    if blue_back_fraction(final_frame, rows, columns) < minimum_back_fraction:
        raise ValueError(
            "The final frame still shows face-up cards. Stop the capture after the "
            "shuffle settles and before revealing any panels."
        )
    if len(recent_motion) == 3:
        average_motion = float(np.mean(np.stack(recent_motion)))
        if average_motion > 0.08 * min(cell_width, cell_height):
            raise ValueError(
                "The cards are still moving in the final frame. Wait for the grid "
                "to settle, then stop the capture."
            )
    targets = grid_centers(rows, columns, grid_width, grid_height) + grid_offset
    cost = np.linalg.norm(centers[:, None, :] - targets[None, :, :], axis=2)
    destinations = _hungarian(cost)
    final_distances = cost[np.arange(len(destinations)), destinations]
    settling_limit = 0.30 * min(cell_width, cell_height)
    if float(np.max(final_distances)) > settling_limit:
        raise ValueError(
            "The cards do not appear settled in the final frame. Stop only after "
            "the full grid is face-down and stationary."
        )
    confidences = tuple(
        float(valid_steps[i] / max(1.0, total_steps[i])) for i in range(len(centers))
    )
    return TrackResult(
        destinations=tuple(int(value) for value in destinations),
        confidences=confidences,
        final_frame=final_frame.copy(),
        tracking_start=tracking_start,
    )


def cell_name(index: int, rows: int, columns: int) -> str:
    del rows
    row, column = divmod(index, columns)
    return f"{chr(ord('A') + column)}{row + 1}"


def make_solution_text(
    labels: list[str], destinations: tuple[int, ...], rows: int, columns: int
) -> str:
    by_label: dict[str, list[int]] = defaultdict(list)
    label_names: dict[str, str] = {}
    for label, destination in zip(labels, destinations):
        name = " ".join(label.split())
        key = name.casefold()
        by_label[key].append(destination)
        label_names[key] = name

    silver_slimes: list[list[int]] = []
    gold_stars: list[list[int]] = []
    normal_cards: list[tuple[int, str, list[int]]] = []
    unpaired_cards: list[tuple[int, str]] = []
    reshuffle_cards: list[list[int]] = []
    for key, name in label_names.items():
        locations = sorted(by_label[key])
        if "silver slime" in key or "metal slime" in key:
            silver_slimes.append(locations)
        elif "reshuffle" in key or "demon" in key:
            reshuffle_cards.append(locations)
        elif "star" in key:
            gold_stars.append(locations)
        else:
            paired_count = len(locations) - len(locations) % 2
            for start in range(0, paired_count, 2):
                pair_locations = locations[start : start + 2]
                normal_cards.append((pair_locations[0], name, pair_locations))
            if len(locations) % 2:
                unpaired_cards.append((locations[-1], name))

    lines = ["RECOMMENDED FLIP ORDER"]
    for locations in silver_slimes:
        cells = ", ".join(cell_name(index, rows, columns) for index in locations)
        lines.append(f"PRIO 0 - Silver Slime: {cells} (flip first)")
    for locations in gold_stars:
        cells = ", ".join(cell_name(index, rows, columns) for index in locations)
        lines.append(
            f"PRIO 1 - Gold Star: {cells} (extra turn after a mistake)"
        )
    if normal_cards:
        lines.append("THEN MATCHING PAIRS:")
    order = 1
    for _, name, locations in sorted(normal_cards, key=lambda item: item[0]):
        cells = [cell_name(index, rows, columns) for index in locations]
        if len(cells) == 2:
            move = f"{name}: {cells[0]} <-> {cells[1]}"
        elif len(cells) == 1:
            move = f"{name}: {cells[0]} (single card)"
        else:
            move = f"{name}: {', '.join(cells)}"
        lines.append(f"{order}. {move}")
        order += 1
    for locations in reshuffle_cards:
        cells = ", ".join(cell_name(index, rows, columns) for index in locations)
        lines.append(f"AVOID - Reshuffle Demon: {cells}")
    if unpaired_cards:
        lines.append("CHECK LAST - possible tracking or naming error:")
        for destination, name in sorted(unpaired_cards):
            lines.append(
                f"LAST: {name}: {cell_name(destination, rows, columns)} "
                "(unpaired; save for last)"
            )

    return "\n".join(lines)


def annotate_solution(
    frame: np.ndarray,
    labels: list[str],
    destinations: tuple[int, ...],
    rows: int,
    columns: int,
) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    font_scale = max(0.28, min(0.62, width / columns / 230))
    thickness = max(1, int(width / 700))
    unpaired_labels = unpaired_normal_card_labels(labels)

    for label, destination in zip(labels, destinations):
        row, column = divmod(destination, columns)
        x1 = int(column * width / columns)
        x2 = int((column + 1) * width / columns)
        y1 = int(row * height / rows)
        y2 = int((row + 1) * height / rows)
        cell_width = x2 - x1
        cell_height = y2 - y1
        max_text_width = max(1, cell_width - 14)
        outline_thickness = thickness + 3
        color = (60, 210, 80)
        lowered = " ".join(label.split()).casefold()
        if "silver slime" in lowered or "metal slime" in lowered:
            color = (0, 225, 255)
        elif "reshuffle" in lowered or "demon" in lowered:
            color = (180, 60, 220)
        elif "star" in lowered:
            color = (0, 190, 255)
        if lowered in unpaired_labels:
            color = (0, 0, 255)
        cv2.rectangle(output, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), color, thickness)
        words = [f"{cell_name(destination, rows, columns)}:"] + label.split()
        lines: list[str] = []
        current = ""
        for word in words:
            while (
                len(word) > 3
                and cv2.getTextSize(
                    word,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    outline_thickness,
                )[0][0]
                > max_text_width
            ):
                word = word[:-4] + "..."
            candidate = f"{current} {word}".strip()
            candidate_width = cv2.getTextSize(
                candidate,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                outline_thickness,
            )[0][0]
            if current and candidate_width > max_text_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)

        (_, font_height), baseline = cv2.getTextSize(
            "Ag",
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            outline_thickness,
        )
        line_advance = font_height + baseline + 3
        max_lines = max(1, (cell_height - 10) // line_advance)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last_line = lines[-1].rstrip(".")
            while (
                last_line
                and cv2.getTextSize(
                    last_line + "...",
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    outline_thickness,
                )[0][0]
                > max_text_width
            ):
                last_line = last_line[:-1]
            lines[-1] = last_line + "..."
        for line_index, text in enumerate(lines):
            baseline_y = min(
                y2 - 4,
                y1 + 5 + (line_index + 1) * line_advance,
            )
            origin = (x1 + 7, baseline_y)
            cv2.putText(
                output,
                text,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (20, 20, 20),
                thickness + 3,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                text,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return output


class LuckyPanelSolver:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1250x900")
        self.root.minsize(900, 650)

        self.capture: cv2.VideoCapture | None = None
        self.video_path: str | None = None
        self.video_frame_count = 0
        self.video_fps = 30.0
        self.video_frame_index = 0
        self.source_mode = "none"
        self.current_frame: np.ndarray | None = None
        self.board_roi: tuple[int, int, int, int] | None = None
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        self.drag_start: tuple[int, int] | None = None
        self.roi_rect_id: int | None = None

        self.rows = 3
        self.columns = 4
        self.preview_board: np.ndarray | None = None
        self.labels: list[str] = []
        self.recording = False
        self.playing = False
        self.shuffle_frames: list[np.ndarray] = []
        self.last_capture_time = 0.0
        self.auto_watching = False
        self.watch_phase = "idle"
        self.watch_faceup_frame: np.ndarray | None = None
        self.watch_frames: list[np.ndarray] = []
        self.watch_previous_frame: np.ndarray | None = None
        self.watch_stable_frames = 0
        self.special_templates: dict[str, np.ndarray] = {}
        self.solution_image: np.ndarray | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.closed = False

        self.grid_preset = tk.StringVar(value="Round 1 - 4 x 3")
        self.status_text = tk.StringVar(
            value="Open a recording or capture your screen, then select the board."
        )

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        try:
            self.special_templates = load_special_templates()
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Special-card templates could not be loaded",
                f"Stored local templates are invalid:\n{error}",
                parent=self.root,
            )

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open recording", command=self._open_video).pack(
            side="left", padx=3
        )
        ttk.Button(
            toolbar, text="Capture screen", command=self._capture_screen_snapshot
        ).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Select board area", command=self._begin_roi).pack(
            side="left", padx=3
        )
        ttk.Label(toolbar, text="Board:").pack(side="left", padx=(12, 3))
        preset_box = ttk.Combobox(
            toolbar,
            textvariable=self.grid_preset,
            values=list(GRID_PRESETS),
            width=18,
            state="readonly",
        )
        preset_box.pack(side="left", padx=3)
        preset_box.bind("<<ComboboxSelected>>", self._change_grid)

        video_bar = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        video_bar.pack(fill="x")
        ttk.Button(video_bar, text="◀ Frame", command=lambda: self._step_video(-1)).pack(
            side="left", padx=3
        )
        ttk.Button(video_bar, text="Play / Pause", command=self._toggle_video).pack(
            side="left", padx=3
        )
        ttk.Button(video_bar, text="Frame ▶", command=lambda: self._step_video(1)).pack(
            side="left", padx=3
        )
        self.seek_scale = ttk.Scale(
            video_bar, from_=0, to=1, orient="horizontal", command=self._seek_video
        )
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=8)

        workbar = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        workbar.pack(fill="x")
        ttk.Button(
            workbar, text="Capture face-up layout", command=self._capture_layout
        ).pack(side="left", padx=3)
        ttk.Button(
            workbar, text="Edit card labels", command=self._edit_labels
        ).pack(side="left", padx=3)
        self.record_button = ttk.Button(
            workbar, text="Start shuffle capture", command=self._toggle_recording
        )
        self.record_button.pack(side="left", padx=3)
        ttk.Button(
            workbar, text="Calibrate special cards", command=self._calibrate_specials
        ).pack(side="left", padx=3)
        self.watch_button = ttk.Button(
            workbar, text="Start auto-watch", command=self._toggle_auto_watch
        )
        self.watch_button.pack(side="left", padx=3)
        ttk.Button(
            workbar, text="Export solution image", command=self._export_image
        ).pack(side="left", padx=3)

        main = ttk.Panedwindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True, padx=8, pady=4)
        image_frame = ttk.Frame(main)
        result_frame = ttk.Frame(main, width=320)
        main.add(image_frame, weight=4)
        main.add(result_frame, weight=1)

        self.canvas = tk.Canvas(image_frame, background="#1c1c1c", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)

        ttk.Label(result_frame, text="Solution / tracking status").pack(
            anchor="w", padx=6, pady=(4, 3)
        )
        self.result_box = tk.Text(
            result_frame, wrap="word", width=34, height=28, state="disabled"
        )
        self.result_box.pack(fill="both", expand=True, padx=6, pady=4)
        ttk.Label(
            self.root,
            textvariable=self.status_text,
            anchor="w",
            padding=(8, 5),
            relief="sunken",
        ).pack(fill="x", side="bottom")

    def _set_status(self, text: str) -> None:
        self.status_text.set(text)

    def _set_result_text(self, text: str) -> None:
        self.result_box.configure(state="normal")
        self.result_box.delete("1.0", "end")
        self.result_box.insert("1.0", text)
        self.result_box.configure(state="disabled")

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Open a local PS Remote Play recording",
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.avi *.mov"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        if self.auto_watching:
            self.auto_watching = False
            self.watch_phase = "idle"
            self.watch_button.configure(text="Start auto-watch")
        new_capture = cv2.VideoCapture(path)
        if not new_capture.isOpened():
            messagebox.showerror("Could not open video", f"OpenCV could not read:\n{path}")
            return
        if self.capture is not None:
            self.capture.release()
        self.capture = new_capture
        self.video_path = path
        self.source_mode = "video"
        self.video_fps = max(
            1.0, float(self.capture.get(cv2.CAP_PROP_FPS) or 30.0)
        )
        self.video_frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_frame_index = 0
        self.board_roi = None
        self.preview_board = None
        self.labels = []
        self.shuffle_frames.clear()
        self.seek_scale.configure(to=max(1, self.video_frame_count - 1))
        self._read_video_frame(0)
        self._set_status(
            f"Loaded {Path(path).name} - {self.video_fps:.0f} fps, "
            f"{self.video_frame_count} frames. Select the board area."
        )

    def _read_video_frame(self, index: int) -> None:
        if self.capture is None:
            return
        index = max(0, min(index, self.video_frame_count - 1))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            self._set_status("Could not read that video frame.")
            return
        self.video_frame_index = index
        self.current_frame = frame
        self.seek_scale.set(index)
        self._show_current_frame()

    def _seek_video(self, value: str) -> None:
        if self.source_mode != "video" or self.playing:
            return
        index = int(float(value))
        if index != self.video_frame_index:
            self._read_video_frame(index)

    def _step_video(self, amount: int) -> None:
        if self.source_mode == "video" and not self.recording:
            self._read_video_frame(self.video_frame_index + amount)

    def _toggle_video(self) -> None:
        if self.source_mode == "screen":
            if self.recording:
                self._stop_recording()
            else:
                self._set_status(
                    "Live capture is active. Start shuffle capture, then play the game."
                )
            return
        if self.source_mode != "video" or self.capture is None:
            self._set_status("Open a video first, or capture the live screen.")
            return
        self.playing = not self.playing
        if self.playing:
            self._video_tick()

    def _video_tick(self) -> None:
        if not self.playing or self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.playing = False
            if self.recording:
                self._stop_recording()
            return
        self.video_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.seek_scale.set(self.video_frame_index)
        self.current_frame = frame
        self._show_current_frame()
        if self.recording:
            self._append_shuffle_frame()
        self.root.after(max(1, int(1000 / self.video_fps)), self._video_tick)

    def _capture_screen_snapshot(self) -> None:
        if self.auto_watching:
            self.auto_watching = False
            self.watch_phase = "idle"
            self.watch_button.configure(text="Start auto-watch")
        try:
            image = ImageGrab.grab()
        except OSError as error:
            messagebox.showerror("Screen capture failed", str(error))
            return
        self.source_mode = "screen"
        self.board_roi = None
        self.preview_board = None
        self.current_frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        self._show_current_frame()
        self._set_status(
            "Screen snapshot captured. Select the board area; keep the solver "
            "window away from that area during live capture."
        )

    def _change_grid(self, event: tk.Event) -> None:
        del event
        self.rows, self.columns = GRID_PRESETS[self.grid_preset.get()]
        self.preview_board = None
        self.labels = []
        if self.auto_watching:
            self.watch_phase = "waiting_faceup"
            self.watch_faceup_frame = None
            self.watch_frames.clear()
            self.watch_stable_frames = 0

    def _begin_roi(self) -> None:
        if self.auto_watching:
            self.auto_watching = False
            self.watch_phase = "idle"
            self.watch_button.configure(text="Start auto-watch")
        if self.current_frame is None:
            self._set_status("Capture a screen snapshot or open a video first.")
            return
        self.board_roi = None
        self._show_current_frame()
        self._set_status("Drag a rectangle around the entire card grid.")

    def _mouse_down(self, event: tk.Event) -> None:
        self.drag_start = (event.x, event.y)
        if self.roi_rect_id is not None:
            self.canvas.delete(self.roi_rect_id)
        self.roi_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ffcc33", width=3
        )

    def _mouse_drag(self, event: tk.Event) -> None:
        if self.drag_start is not None and self.roi_rect_id is not None:
            self.canvas.coords(
                self.roi_rect_id,
                self.drag_start[0],
                self.drag_start[1],
                event.x,
                event.y,
            )

    def _mouse_up(self, event: tk.Event) -> None:
        if self.drag_start is None:
            return
        x0, y0 = self.drag_start
        self.drag_start = None
        left, right = sorted((x0, event.x))
        top, bottom = sorted((y0, event.y))
        if right - left < 40 or bottom - top < 40:
            self._set_status("Board selection is too small; drag a larger rectangle.")
            return
        offset_x, offset_y = self.display_offset
        scale = self.display_scale
        x1 = int((left - offset_x) / scale)
        y1 = int((top - offset_y) / scale)
        x2 = int((right - offset_x) / scale)
        y2 = int((bottom - offset_y) / scale)
        if self.current_frame is None:
            return
        height, width = self.current_frame.shape[:2]
        self.board_roi = (
            max(0, min(width, x1)),
            max(0, min(height, y1)),
            max(0, min(width, x2)),
            max(0, min(height, y2)),
        )
        self._show_current_frame()
        self._set_status(
            f"Board area selected ({self.board_roi[2] - self.board_roi[0]} x "
            f"{self.board_roi[3] - self.board_roi[1]} pixels)."
        )

    def _board_image(self, frame: np.ndarray) -> np.ndarray:
        if self.source_mode == "screen" and self.board_roi is not None:
            x1, y1, x2, y2 = self.board_roi
            return frame[y1:y2, x1:x2].copy()
        if self.board_roi is not None:
            x1, y1, x2, y2 = self.board_roi
            return frame[y1:y2, x1:x2].copy()
        return frame.copy()

    def _current_board_image(self) -> np.ndarray | None:
        if self.current_frame is None:
            return None
        if self.source_mode == "screen" and self.board_roi is not None:
            try:
                x1, y1, x2, y2 = self.board_roi
                image = ImageGrab.grab(bbox=(x1, y1, x2, y2))
                return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            except OSError as error:
                self._set_status(f"Live screen capture failed: {error}")
                return None
        return self._board_image(self.current_frame)

    def _capture_layout(self) -> None:
        if self.auto_watching:
            self._set_status("Stop auto-watch before capturing a face-up layout.")
            return
        board = self._current_board_image()
        if board is None:
            return
        if self.board_roi is None:
            self._set_status("Select the board area before capturing the face-up layout.")
            return
        self.preview_board = board
        try:
            self.labels = identify_card_labels(
                board, self.rows, self.columns, self.special_templates
            )
        except cv2.error as error:
            self.preview_board = None
            self.labels = []
            self._set_status(f"Artwork recognition failed: {error}")
            return
        self._set_result_text(
            make_solution_text(
                self.labels, tuple(range(len(self.labels))), self.rows, self.columns
            )
        )
        self._set_status(
            "Artwork grouped automatically. Review or correct labels; calibrate "
            "special cards once for priority detection."
        )

    def _calibrate_specials(self) -> None:
        if self.preview_board is None:
            self._set_status("Capture a face-up layout before calibrating specials.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Calibrate special-card artwork")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text="Choose the visible cell for each special card. "
            "Templates stay on this PC and can be recalibrated later.",
            wraplength=680,
            padding=8,
        ).grid(row=0, column=0, columnspan=self.columns, sticky="w")
        tiles = extract_card_tiles(self.preview_board, self.rows, self.columns)
        cell_names: list[str] = []
        for index, tile in enumerate(tiles):
            row, column = divmod(index, self.columns)
            cell_names.append(cell_name(index, self.rows, self.columns))
            tile_image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            tile_image.thumbnail((100, 72))
            tile_photo = ImageTk.PhotoImage(tile_image)
            cell = ttk.Frame(dialog, padding=4)
            cell.grid(row=row + 1, column=column, sticky="nsew")
            image_label = ttk.Label(cell, image=tile_photo)
            image_label.image = tile_photo
            image_label.pack()
            ttk.Label(cell, text=cell_names[-1]).pack()

        choices = ["Not present"] + cell_names
        selectors: list[tuple[str, tk.StringVar]] = []
        for offset, label in enumerate(SPECIAL_LABELS):
            row = self.rows + 1 + offset
            ttk.Label(dialog, text=label).grid(
                row=row, column=0, sticky="w", padx=8, pady=3
            )
            variable = tk.StringVar(value="Not present")
            ttk.Combobox(
                dialog,
                textvariable=variable,
                values=choices,
                state="readonly",
                width=18,
            ).grid(row=row, column=1, columnspan=max(1, self.columns - 1), sticky="w")
            selectors.append((label, variable))

        ttk.Button(
            dialog,
            text="Save local templates",
            command=lambda: self._save_special_calibration(dialog, selectors, cell_names),
        ).grid(
            row=self.rows + 4,
            column=0,
            columnspan=self.columns,
            pady=8,
        )

    def _save_special_calibration(
        self,
        dialog: tk.Toplevel,
        selectors: list[tuple[str, tk.StringVar]],
        cell_names: list[str],
    ) -> None:
        selected = [
            (label, cell_names.index(variable.get()))
            for label, variable in selectors
            if variable.get() != "Not present"
        ]
        selected_cells = [index for _, index in selected]
        if len(selected_cells) != len(set(selected_cells)):
            messagebox.showwarning(
                "Choose separate cards",
                "Each special-card template must come from a different cell.",
                parent=dialog,
            )
            return

        templates = dict(self.special_templates)
        tiles = extract_card_tiles(self.preview_board, self.rows, self.columns)
        for label, index in selected:
            templates[label] = tiles[index]
        if selected:
            try:
                SPECIAL_TEMPLATE_PATH.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    SPECIAL_TEMPLATE_PATH,
                    **{
                        SPECIAL_TEMPLATE_KEYS[label]: image
                        for label, image in templates.items()
                        if label in SPECIAL_TEMPLATE_KEYS
                    },
                )
            except OSError as error:
                messagebox.showerror(
                    "Could not save templates",
                    f"Local special-card templates were not saved:\n{error}",
                    parent=dialog,
                )
                return
        self.special_templates = templates
        dialog.destroy()
        self._set_status(
            f"Calibrated {len(selected)} special-card template(s) locally."
            if selected
            else "No new special-card templates selected."
        )

    def _edit_labels(self) -> None:
        if self.preview_board is None:
            self._set_status("Capture a face-up layout first.")
            return
        count = self.rows * self.columns
        if len(self.labels) != count:
            self.labels = [""] * count

        dialog = tk.Toplevel(self.root)
        dialog.title("Label the face-up cards")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text="Enter the same name for matching cards. Use labels such as "
            "'Silver Slime', 'Gold Star', or 'Reshuffle Demon' for special cards.",
            wraplength=680,
            padding=8,
        ).grid(row=0, column=0, columnspan=self.columns, sticky="w")
        self.label_vars: list[tk.StringVar] = []
        height, width = self.preview_board.shape[:2]
        cell_width, cell_height = width / self.columns, height / self.rows
        for index in range(count):
            row, column = divmod(index, self.columns)
            x1, x2 = int(column * cell_width), int((column + 1) * cell_width)
            y1, y2 = int(row * cell_height), int((row + 1) * cell_height)
            tile = self.preview_board[y1:y2, x1:x2]
            tile_image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            tile_image.thumbnail((100, 72))
            tile_photo = ImageTk.PhotoImage(tile_image)
            cell = ttk.Frame(dialog, padding=4)
            cell.grid(row=row + 1, column=column, sticky="nsew")
            image_label = ttk.Label(cell, image=tile_photo)
            image_label.image = tile_photo
            image_label.pack()
            ttk.Label(
                cell,
                text=f"{cell_name(index, self.rows, self.columns)} "
                f"({index + 1})",
            ).pack()
            variable = tk.StringVar(value=self.labels[index])
            ttk.Entry(cell, textvariable=variable, width=14).pack()
            self.label_vars.append(variable)

        bottom_row = self.rows + 1
        ttk.Button(
            dialog,
            text="Save labels",
            command=lambda: self._save_labels(dialog),
        ).grid(row=bottom_row, column=0, columnspan=self.columns, pady=8)

    def _save_labels(self, dialog: tk.Toplevel) -> None:
        self.labels = [variable.get().strip() for variable in self.label_vars]
        missing = [str(index + 1) for index, value in enumerate(self.labels) if not value]
        if missing:
            if not messagebox.askyesno(
                "Some cards are unlabeled",
                "Every card needs a name for pair matching. Save anyway?",
                parent=dialog,
            ):
                return
        dialog.destroy()
        self._set_status(
            f"Saved labels for {len(self.labels) - len(missing)} of "
            f"{len(self.labels)} cards."
        )

    def _toggle_recording(self) -> None:
        if self.recording:
            self._stop_recording()
            return
        if self.auto_watching:
            self._set_status("Stop auto-watch before starting a manual capture.")
            return
        if self.preview_board is None:
            self._set_status("Capture and label the face-up layout first.")
            return
        if len(self.labels) != self.rows * self.columns or any(
            not label for label in self.labels
        ):
            messagebox.showwarning(
                "Card labels needed",
                "Label every card before starting the shuffle capture.",
            )
            return
        if self.source_mode not in ("video", "screen"):
            self._set_status("Open a recording or capture a live screen first.")
            return
        self.shuffle_frames = []
        self.recording = True
        self.record_button.configure(text="Stop and solve")
        self._set_status(
            "Recording shuffle frames. Start the game shuffle now; stop after "
            "the cards settle face-down."
        )
        if self.source_mode == "video":
            self.playing = True
            self._video_tick()
        else:
            self._screen_tick()

    def _toggle_auto_watch(self) -> None:
        if self.auto_watching:
            self.auto_watching = False
            self.watch_phase = "idle"
            self.watch_frames.clear()
            self.watch_button.configure(text="Start auto-watch")
            self._set_status("Auto-watch stopped.")
            return
        if self.recording:
            self._set_status("Stop the manual capture before starting auto-watch.")
            return
        if self.source_mode != "screen" or self.board_roi is None:
            self._set_status(
                "Capture the screen and select the PS Remote Play board area first."
            )
            return
        try:
            board = self._current_board_image()
        except (OSError, ValueError, cv2.error) as error:
            self._set_status(f"Could not inspect the live board: {error}")
            return
        if board is None:
            return
        if (
            card_presence_fraction(board, self.rows, self.columns) < 0.92
            or blue_back_fraction(board, self.rows, self.columns)
            >= BACK_GRID_THRESHOLD
        ):
            self._set_status(
                "Start auto-watch while the complete board is face-up."
            )
            return

        self.preview_board = board.copy()
        if len(self.labels) != self.rows * self.columns or any(
            not label for label in self.labels
        ):
            try:
                self.labels = identify_card_labels(
                    board, self.rows, self.columns, self.special_templates
                )
            except cv2.error as error:
                self.preview_board = None
                self.labels = []
                self._set_status(f"Artwork recognition failed: {error}")
                return
        self.watch_faceup_frame = board.copy()
        self.watch_previous_frame = board.copy()
        self.watch_frames.clear()
        self.watch_stable_frames = 0
        self.watch_phase = "armed"
        self.auto_watching = True
        self.watch_button.configure(text="Stop auto-watch")
        missing_templates = [
            label for label in SPECIAL_LABELS if label not in self.special_templates
        ]
        special_status = (
            " Not calibrated: " + ", ".join(missing_templates) + "."
            if missing_templates
            else ""
        )
        self._set_status(
            "Watching the visible board. Shuffle frames stay in memory and are "
            "analyzed automatically when the grid settles."
            + special_status
        )
        self._watch_tick()

    def _watch_tick(self) -> None:
        if not self.auto_watching or self.board_roi is None:
            return
        try:
            x1, y1, x2, y2 = self.board_roi
            image = ImageGrab.grab(bbox=(x1, y1, x2, y2))
            board = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            if board.size == 0:
                raise ValueError("The selected live board region is empty.")
        except (OSError, ValueError, cv2.error) as error:
            self.auto_watching = False
            self.watch_phase = "idle"
            self.watch_button.configure(text="Start auto-watch")
            self._set_status(f"Auto-watch stopped: {error}")
            return

        self._show_frame(board)
        presence = card_presence_fraction(board, self.rows, self.columns)
        backs = blue_back_fraction(board, self.rows, self.columns)
        motion = (
            frame_difference(self.watch_previous_frame, board)
            if self.watch_previous_frame is not None
            else float("inf")
        )

        if self.watch_phase == "waiting_faceup":
            if presence >= 0.92 and backs < BACK_GRID_THRESHOLD:
                if motion <= 2.5:
                    self.watch_stable_frames += 1
                else:
                    self.watch_stable_frames = 1
                self.watch_faceup_frame = board.copy()
                if self.watch_stable_frames >= 6:
                    try:
                        self.preview_board = board.copy()
                        self.labels = identify_card_labels(
                            board,
                            self.rows,
                            self.columns,
                            self.special_templates,
                        )
                    except cv2.error as error:
                        self._set_status(f"Artwork recognition failed: {error}")
                        self.watch_stable_frames = 0
                    else:
                        self.watch_phase = "armed"
                        self._set_result_text(
                            make_solution_text(
                                self.labels,
                                tuple(range(len(self.labels))),
                                self.rows,
                                self.columns,
                            )
                        )
                        self._set_status(
                            "New face-up board detected and grouped. Watching for "
                            "the shuffle."
                        )
            else:
                self.watch_stable_frames = 0
                self.watch_faceup_frame = None

        elif self.watch_phase == "armed":
            if presence < 0.92:
                self.watch_phase = "waiting_faceup"
                self.watch_faceup_frame = None
                self.watch_stable_frames = 0
            elif backs > 0:
                if self.watch_faceup_frame is None:
                    self.watch_phase = "waiting_faceup"
                else:
                    self.watch_frames = [
                        self._tracking_frame(self.watch_faceup_frame),
                        self._tracking_frame(board),
                    ]
                    self.watch_phase = "capturing"
                    self.watch_stable_frames = 0
                    self._set_status(
                        "Shuffle detected. Buffering frames until the cards settle."
                    )
            elif motion <= 2.5:
                self.watch_faceup_frame = board.copy()

        elif self.watch_phase == "capturing":
            self.watch_frames.append(self._tracking_frame(board))
            if (
                presence >= 0.92
                and backs >= BACK_GRID_THRESHOLD
                and motion <= 2.5
            ):
                self.watch_stable_frames += 1
            else:
                self.watch_stable_frames = 0

            if self.watch_stable_frames >= STABLE_FRAME_COUNT:
                self.shuffle_frames = self.watch_frames.copy()
                self.watch_frames.clear()
                self.watch_phase = "solving"
                self._set_status(
                    f"Shuffle settled. Analyzing {len(self.shuffle_frames)} "
                    "in-memory frames."
                )
                self._solve_capture(automatic=True)
            elif len(self.watch_frames) >= MAX_TRACK_FRAMES:
                self.shuffle_frames = self.watch_frames.copy()
                self.watch_frames.clear()
                self.watch_phase = "solving"
                self._set_status(
                    "Auto-capture reached its 8-second limit; checking whether "
                    "the result is reliable."
                )
                self._solve_capture(automatic=True)

        self.watch_previous_frame = board.copy()
        if self.auto_watching:
            self.root.after(WATCH_INTERVAL_MS, self._watch_tick)

    def _append_shuffle_frame(self, board: np.ndarray | None = None) -> None:
        if board is None:
            board = self._current_board_image()
        if board is None or board.size == 0:
            return
        self.shuffle_frames.append(self._tracking_frame(board))
        if len(self.shuffle_frames) > MAX_TRACK_FRAMES:
            self._stop_recording()
            self._set_status(
                "Capture reached the 8-second safety limit. The current clip "
                "will be solved; shorten the next capture if needed."
            )

    @staticmethod
    def _tracking_frame(board: np.ndarray) -> np.ndarray:
        scale = min(1.0, 640 / board.shape[1])
        if scale >= 1:
            return board.copy()
        return cv2.resize(
            board,
            (int(board.shape[1] * scale), int(board.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )

    def _screen_tick(self) -> None:
        if not self.recording or self.source_mode != "screen":
            return
        try:
            if self.board_roi is None:
                raise ValueError("Select the board area before live capture.")
            x1, y1, x2, y2 = self.board_roi
            image = ImageGrab.grab(bbox=(x1, y1, x2, y2))
            self.current_frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            self._append_shuffle_frame(self.current_frame)
            self._show_frame(self.current_frame)
            self.root.after(CAPTURE_INTERVAL_MS, self._screen_tick)
        except (OSError, ValueError) as error:
            self._stop_recording(solve=False)
            self._set_status(f"Live capture stopped: {error}")

    def _stop_recording(self, solve: bool = True) -> None:
        was_recording = self.recording
        self.recording = False
        if self.source_mode == "video":
            self.playing = False
        self.record_button.configure(text="Start shuffle capture")
        if not was_recording or not solve:
            return
        if len(self.shuffle_frames) < 3:
            self._set_status("Too few frames were captured; record the shuffle again.")
            return
        self._set_status(
            f"Analyzing {len(self.shuffle_frames)} captured frames locally..."
        )
        self.root.after(20, self._solve_capture)

    def _solve_capture(self, automatic: bool = False) -> None:
        captured_frames = list(self.shuffle_frames)
        rows, columns = self.rows, self.columns
        labels = list(self.labels)
        self._set_status(
            f"Analyzing {len(captured_frames)} frames locally; the window remains responsive..."
        )

        def analyze() -> None:
            result: TrackResult | None = None
            error_text: str | None = None
            try:
                result = track_shuffle(captured_frames, rows, columns)
                weak = [
                    i + 1
                    for i, confidence in enumerate(result.confidences)
                    if confidence < 0.55
                ]
                if weak:
                    raise ValueError(
                        "Tracking confidence is too low for cards "
                        + ", ".join(map(str, weak))
                        + ". Do not rely on this mapping. Record a cleaner/shorter "
                        "shuffle or try again with the board unobstructed."
                    )
            except (ValueError, cv2.error) as error:
                error_text = str(error)
            if not self.closed:
                self.root.after(
                    0,
                    lambda: self._finish_solve(
                        result,
                        error_text,
                        captured_frames,
                        labels,
                        rows,
                        columns,
                        automatic,
                    ),
                )

        threading.Thread(target=analyze, daemon=True).start()

    def _finish_solve(
        self,
        result: TrackResult | None,
        error_text: str | None,
        captured_frames: list[np.ndarray],
        labels: list[str],
        rows: int,
        columns: int,
        automatic: bool = False,
    ) -> None:
        self.shuffle_frames.clear()
        if error_text is not None or result is None:
            error_text = error_text or "Tracking did not return a result."
            self._set_result_text(f"NO SOLUTION - {error_text}")
            self._set_status(
                "Tracking could not be verified; no solution image was made."
                if not automatic
                else "Automatic shuffle result refused: " + error_text
            )
            if not automatic:
                messagebox.showwarning("No reliable solution", error_text)
            elif self.auto_watching:
                self.watch_phase = "waiting_faceup"
                self.watch_stable_frames = 0
            return
        self.solution_image = annotate_solution(
            result.final_frame,
            labels,
            result.destinations,
            rows,
            columns,
        )
        text = make_solution_text(labels, result.destinations, rows, columns)
        text += (
            f"\n\nTracked through {len(captured_frames)} frames "
            f"(starting at frame {result.tracking_start})."
        )
        self._set_result_text(text)
        if not automatic or not self.auto_watching:
            self._show_frame(self.solution_image)
        if automatic and self.auto_watching:
            self.watch_phase = "waiting_faceup"
            self.watch_stable_frames = 0
            self._set_status(
                "Solution generated automatically. Review it; auto-watch continues "
                "for the next round."
            )
        else:
            self._set_status("Solution map generated. Review it before using it.")

    def _export_image(self) -> None:
        if self.solution_image is None:
            self._set_status("Generate a reliable solution before exporting.")
            return
        path = filedialog.asksaveasfilename(
            title="Save annotated board",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
            initialfile="lucky-panel-solution.png",
        )
        if not path:
            return
        if not cv2.imwrite(path, self.solution_image):
            messagebox.showerror("Export failed", f"Could not write:\n{path}")
            return
        self._set_status(f"Saved solution image: {path}")

    def _show_current_frame(self) -> None:
        if self.current_frame is None:
            return
        if self.board_roi is not None and self.source_mode != "screen":
            self._show_frame(self._board_image(self.current_frame))
        else:
            self._show_frame(self.current_frame)

    def _show_frame(self, frame: np.ndarray) -> None:
        if frame.size == 0:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        original_width, original_height = image.size
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        max_width = min(MAX_PREVIEW_SIZE[0], canvas_width)
        max_height = min(MAX_PREVIEW_SIZE[1], canvas_height)
        scale = min(max_width / original_width, max_height / original_height, 1.0)
        shown_size = (
            max(1, int(original_width * scale)),
            max(1, int(original_height * scale)),
        )
        image = image.resize(shown_size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        offset_x = (canvas_width - shown_size[0]) // 2
        offset_y = (canvas_height - shown_size[1]) // 2
        self.canvas.create_image(offset_x, offset_y, anchor="nw", image=self.photo)
        self.display_scale = scale
        self.display_offset = (offset_x, offset_y)

    def _close(self) -> None:
        self.closed = True
        self.recording = False
        self.playing = False
        self.auto_watching = False
        if self.capture is not None:
            self.capture.release()
        self.root.destroy()


def main() -> None:
    from lucky_panel_app import LuckyPanelLiveApp, enable_per_monitor_dpi_awareness

    enable_per_monitor_dpi_awareness()
    root = tk.Tk()
    LuckyPanelLiveApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
