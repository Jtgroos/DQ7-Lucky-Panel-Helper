from __future__ import annotations

import ctypes
import hashlib
import os
import tempfile
import threading
import time
import tkinter as tk
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from ctypes import wintypes

import cv2
import dxcam
import numpy as np
from PIL import Image, ImageTk

from lucky_panel_solver import (
    CARD_DESCRIPTOR_WEIGHT,
    CARD_IMAGE_WEIGHT,
    CARD_MATCH_MARGIN,
    CARD_MATCH_THRESHOLD,
    EXPECTED_SWAPS_PER_ROUND,
    MAX_FINAL_FACE_UP_CARDS,
    SPECIAL_LABELS,
    SPECIAL_TEMPLATE_PATH,
    SwapReviewStep,
    TILE_CHANGE_THRESHOLD,
    _card_descriptors,
    _card_image_similarity_features,
    _card_image_similarity_from_features,
    _card_match_score,
    annotate_solution,
    blue_back_mask,
    blue_back_fraction,
    card_image_similarity_score,
    card_presence_fraction,
    cell_name,
    destinations_from_swaps,
    detect_shuffle_swaps,
    frame_difference,
    crop_card_region,
    load_special_templates,
    make_solution_text,
)


APP_TITLE = "Lucky Panel Live Solver"
ROUND_GRIDS = ((3, 4), (4, 4), (4, 5), (4, 6))
ROUND_SHUFFLE_STABLE_FRAMES = (24, 24, 36, 48)
ROUND_SHUFFLE_START_STABLE_FRAMES = (2, 2, 3, 4)
CAPTURE_INTERVAL_MS = 16
GRID_DETECTION_INTERVAL = 4
GRID_DETECTION_MAX_WIDTH = 1600
GRID_STABLE_FRAMES = 6
GRID_MOTION_LIMIT = 2.5
SHUFFLE_START_STABLE_FRAMES = 2
GRID_COMPARISON_SIZE = (320, 240)
SHUFFLE_STABLE_FRAMES = 24
TRACKING_MARGIN_CELLS = 0.6
CAPTURE_TARGET_FPS = 120
PREVIEW_CAPTURE_FPS = 30
CARD_PREVIEW_SIZE = (160, 128)
CARD_PREVIEW_CONTENT_SIZE = (144, 112)
PRE_SHUFFLE_SOURCE_FRAMES = CAPTURE_TARGET_FPS
MAX_BUFFERED_SHUFFLE_FRAMES = CAPTURE_TARGET_FPS * 11
SOURCE_FRAME_JPEG_QUALITY = 90
PAIR_NAME_THRESHOLD = 0.35
CARD_LIBRARY_PATH = (
    Path.home() / "AppData" / "Local" / "LuckyPanelSolver" / "card_library.npz"
)


def show_name_input_notification() -> None:
    if os.name != "nt":
        raise OSError("Windows toast notifications require Windows.")
    from winotify import Notification, audio

    notification = Notification(
        app_id=APP_TITLE,
        title="Card names needed",
        msg="The Lucky Panel solver is waiting for you to name new card artwork.",
    )
    notification.set_audio(audio.Default, loop=False)
    notification.show()


def enable_per_monitor_dpi_awareness() -> None:
    if os.name != "nt":
        raise OSError("Per-monitor DPI awareness requires Windows.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    set_awareness = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if set_awareness is None:
        raise OSError("Windows does not support per-monitor DPI awareness.")
    set_awareness.argtypes = [ctypes.c_void_p]
    set_awareness.restype = wintypes.BOOL
    if set_awareness(ctypes.c_void_p(-4)):
        return

    error_code = ctypes.get_last_error()
    if error_code == 5:
        get_thread_context = user32.GetThreadDpiAwarenessContext
        get_thread_context.restype = ctypes.c_void_p
        get_awareness = user32.GetAwarenessFromDpiAwarenessContext
        get_awareness.argtypes = [ctypes.c_void_p]
        get_awareness.restype = ctypes.c_int
        if get_awareness(get_thread_context()) == 2:
            return
        raise OSError(
            error_code,
            "DPI awareness was already set to a non-per-monitor mode. "
            "Restart the app before creating other windows.",
        )
    raise OSError(error_code, "Could not enable per-monitor DPI awareness.")


@dataclass(frozen=True)
class UnknownCardGroup:
    indices: tuple[int, ...]
    image: np.ndarray


@dataclass(frozen=True)
class CardMatchCandidate:
    label: str
    score: float
    descriptor_score: float
    image_score: float
    image: np.ndarray


@dataclass(frozen=True)
class CardMatchDiagnostic:
    candidates: tuple[CardMatchCandidate, ...]
    reason: str
    matched_label: str | None = None


def _partition_grid_axis(
    boxes: list[tuple[int, int, int, int]], groups: int, items_per_group: int, axis: int
) -> list[list[tuple[int, int, int, int]]] | None:
    ordered = sorted(boxes, key=lambda box: box[axis] + box[axis + 2] / 2)
    if len(ordered) != groups * items_per_group:
        return None
    centers = [box[axis] + box[axis + 2] / 2 for box in ordered]
    gaps = [centers[index + 1] - centers[index] for index in range(len(centers) - 1)]
    split_points = sorted(
        index for index, _ in sorted(
            enumerate(gaps), key=lambda item: item[1], reverse=True
        )[: groups - 1]
    )
    boundaries = [0] + [point + 1 for point in split_points] + [len(ordered)]
    partitions = [
        ordered[boundaries[index] : boundaries[index + 1]]
        for index in range(groups)
    ]
    if any(len(partition) != items_per_group for partition in partitions):
        return None
    return partitions


def detect_card_grid(
    frame: np.ndarray, rows: int, columns: int
) -> tuple[int, int, int, int] | None:
    """Find a complete, evenly spaced card grid in a PS Remote Play window frame."""
    boxes = detect_card_boxes(frame, rows, columns)
    if boxes is None:
        return None
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    return left, top, right, bottom


def detect_card_boxes(
    frame: np.ndarray, rows: int, columns: int
) -> list[tuple[int, int, int, int]] | None:
    """Return each detected card's full bounds in row-major order."""
    height, width = frame.shape[:2]
    if rows < 1 or columns < 1 or height < 80 or width < 80:
        return None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 110)).astype(np.uint8) * 255
    kernel_size = max(3, int(min(height, width) * 0.004))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, card_width, card_height = cv2.boundingRect(contour)
        ratio = card_width / card_height
        if (
            0.035 * width <= card_width <= 0.20 * width
            and 0.04 * height <= card_height <= 0.25 * height
            and 0.65 <= ratio <= 1.6
        ):
            candidates.append((x, y, card_width, card_height))

    expected_count = rows * columns
    if len(candidates) < expected_count:
        return None
    median_width = float(np.median([box[2] for box in candidates]))
    median_height = float(np.median([box[3] for box in candidates]))
    candidates = [
        box
        for box in candidates
        if 0.82 * median_width <= box[2] <= 1.18 * median_width
        and 0.82 * median_height <= box[3] <= 1.18 * median_height
    ]
    if len(candidates) != expected_count:
        return None
    row_partitions = _partition_grid_axis(candidates, rows, columns, 1)
    if row_partitions is None:
        return None
    if _partition_grid_axis(candidates, columns, rows, 0) is None:
        return None
    boxes: list[tuple[int, int, int, int]] = []
    for row in row_partitions:
        boxes.extend(
            sorted(row, key=lambda box: box[0] + box[2] / 2)
        )
    return boxes


def find_remote_play_window() -> int | None:
    if os.name != "nt":
        raise OSError("Automatic PS Remote Play window detection requires Windows.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    matches: list[tuple[int, int]] = []

    def visit(hwnd: int, _parameter: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title_length = user32.GetWindowTextLengthW(hwnd)
        if title_length <= 0:
            return True
        title = ctypes.create_unicode_buffer(title_length + 1)
        user32.GetWindowTextW(hwnd, title, len(title))
        lowered = title.value.casefold()
        if "remote play" not in lowered and "remoteplay" not in lowered:
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        area = (rect.right - rect.left) * (rect.bottom - rect.top)
        if area > 0:
            matches.append((area, int(hwnd)))
        return True

    callback = enum_proc(visit)
    if not user32.EnumWindows(callback, 0):
        error_code = ctypes.get_last_error()
        if error_code:
            raise OSError(error_code, "Could not enumerate desktop windows.")
    if not matches:
        return None
    return max(matches)[1]


def get_window_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    if os.name != "nt":
        raise OSError("Window capture requires Windows.")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return None
    if user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "Could not read the PS Remote Play window bounds.")
    bounds = (rect.left, rect.top, rect.right, rect.bottom)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return bounds


def create_remote_play_camera(
    hwnd: int, bounds: tuple[int, int, int, int]
) -> dxcam.DXCamera:
    if os.name != "nt":
        raise OSError("DirectX screen capture requires Windows.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    monitor = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)
    if not monitor:
        raise OSError("Could not identify the PS Remote Play display.")

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    info = MonitorInfo()
    info.cbSize = ctypes.sizeof(info)
    user32.GetMonitorInfoW.argtypes = [
        wintypes.HMONITOR,
        ctypes.POINTER(MonitorInfo),
    ]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "Could not read the PS Remote Play display bounds.")

    monitor_bounds = (
        info.rcMonitor.left,
        info.rcMonitor.top,
        info.rcMonitor.right,
        info.rcMonitor.bottom,
    )
    left, top, right, bottom = bounds
    monitor_left, monitor_top, monitor_right, monitor_bottom = monitor_bounds
    if (
        left < monitor_left
        or top < monitor_top
        or right > monitor_right
        or bottom > monitor_bottom
    ):
        raise OSError("Keep the full PS Remote Play window on a single display.")
    region = (
        left - monitor_left,
        top - monitor_top,
        right - monitor_left,
        bottom - monitor_top,
    )

    # Match the DXGI output to the window's monitor for dual-display setups.
    for output_index in range(16):
        try:
            camera = dxcam.create(
                output_idx=output_index, output_color="BGR", max_buffer_len=8
            )
        except IndexError:
            break
        output = getattr(camera, "_output", None)
        output_monitor = getattr(output, "hmonitor", None)
        if output_monitor is not None and int(output_monitor) == int(monitor):
            try:
                camera.start(
                    region=region,
                    target_fps=CAPTURE_TARGET_FPS,
                    video_mode=False,
                )
            except (OSError, RuntimeError, ValueError):
                camera.release()
                raise
            return camera
        camera.release()

    raise OSError("Could not start DirectX capture for the Remote Play display.")


def recognize_unknown_cards(
    board: np.ndarray,
    rows: int,
    columns: int,
    known_templates: dict[str, list[np.ndarray]],
    diagnostics: dict[int, CardMatchDiagnostic] | None = None,
    card_tiles: list[np.ndarray] | None = None,
) -> tuple[list[str], list[UnknownCardGroup]]:
    if diagnostics is not None:
        diagnostics.clear()
    if card_tiles is None:
        card_tiles = [
            board[
                int(row * board.shape[0] / rows) : int(
                    (row + 1) * board.shape[0] / rows
                ),
                int(column * board.shape[1] / columns) : int(
                    (column + 1) * board.shape[1] / columns
                ),
            ].copy()
            for row in range(rows)
            for column in range(columns)
        ]
    if len(card_tiles) != rows * columns:
        raise ValueError("The detected card crops do not match the grid size.")
    tiles = [crop_card_region(tile) for tile in card_tiles]
    descriptors = [_card_descriptors(tile) for tile in tiles]
    tile_image_features = [
        _card_image_similarity_features(tile) for tile in tiles
    ]
    template_descriptors: dict[
        str,
        list[
            tuple[
                np.ndarray,
                np.ndarray,
                tuple[np.ndarray, np.ndarray] | None,
            ]
        ],
    ] = {}
    for label, images in known_templates.items():
        examples = []
        for image in images:
            card_image = crop_card_region(image)
            descriptor = _card_descriptors(card_image)
            if descriptor is not None:
                examples.append(
                    (
                        card_image,
                        descriptor,
                        _card_image_similarity_features(card_image),
                    )
                )
        template_descriptors[label] = examples

    labels = [""] * len(tiles)
    unresolved: list[int] = []
    for index, descriptor in enumerate(descriptors):
        candidates: list[CardMatchCandidate] = []
        for label, examples in template_descriptors.items():
            best_example: tuple[float, float, float, np.ndarray] | None = None
            for image, template, image_features in examples:
                descriptor_score = _card_match_score(descriptor, template)
                image_score = _card_image_similarity_from_features(
                    tile_image_features[index],
                    image_features,
                )
                combined_score = (
                    CARD_DESCRIPTOR_WEIGHT * descriptor_score
                    + CARD_IMAGE_WEIGHT * image_score
                )
                if best_example is None or combined_score > best_example[0]:
                    best_example = (
                        combined_score,
                        descriptor_score,
                        image_score,
                        image,
                    )
            if best_example is not None:
                score, descriptor_score, image_score, image = best_example
                candidates.append(
                    CardMatchCandidate(
                        label, score, descriptor_score, image_score, image
                    )
                )
        candidates.sort(
            key=lambda candidate: (-candidate.score, candidate.label.casefold())
        )
        best = candidates[0] if candidates else None
        second = candidates[1] if len(candidates) > 1 else None
        combined_match_is_clear = best is not None and (
            second is None or best.score - second.score >= CARD_MATCH_MARGIN
        )
        # Whole-card similarity can favor a mislabeled sample when artwork is close.
        feature_candidates = sorted(
            candidates,
            key=lambda candidate: (
                -candidate.descriptor_score,
                candidate.label.casefold(),
            ),
        )
        feature_best = feature_candidates[0] if feature_candidates else None
        feature_second = (
            feature_candidates[1] if len(feature_candidates) > 1 else None
        )
        feature_match_is_clear = feature_best is not None and (
            feature_best.descriptor_score >= CARD_MATCH_THRESHOLD
            and (
                feature_second is None
                or feature_best.descriptor_score - feature_second.descriptor_score
                >= CARD_MATCH_MARGIN
            )
        )
        recognized = best is not None and best.score >= CARD_MATCH_THRESHOLD and (
            combined_match_is_clear
            or (second is not None and feature_match_is_clear)
        )
        if recognized and best is not None:
            if not combined_match_is_clear and feature_best is not None:
                selected = feature_best
                score_gap = (
                    feature_best.descriptor_score - feature_second.descriptor_score
                    if feature_second is not None
                    else feature_best.descriptor_score
                )
                reason = (
                    f"Selected {selected.label} using the local-feature tie-break "
                    f"(feature margin {score_gap:.3f}); combined scores were "
                    f"within {CARD_MATCH_MARGIN:.2f}."
                )
            else:
                selected = best
                score_gap = best.score - second.score if second is not None else best.score
                reason = (
                    f"Selected {selected.label} by combined score "
                    f"({selected.score:.3f}; margin {score_gap:.3f})."
                )
            labels[index] = selected.label
            if diagnostics is not None:
                match_details = candidates[:3]
                if selected.label not in {
                    candidate.label for candidate in match_details
                }:
                    match_details.append(selected)
                diagnostics[index] = CardMatchDiagnostic(
                    tuple(match_details),
                    reason,
                    selected.label,
                )
        else:
            unresolved.append(index)
            if diagnostics is not None:
                if best is None:
                    reason = "There are no readable saved artwork examples to compare against."
                elif best.score < CARD_MATCH_THRESHOLD:
                    reason = (
                        f"Best combined match scored {best.score:.3f}, below the "
                        f"{CARD_MATCH_THRESHOLD:.2f} acceptance threshold."
                    )
                else:
                    score_gap = best.score - second.score if second is not None else 0.0
                    reason = (
                        f"Ambiguous combined match: the top two scores differ by "
                        f"{score_gap:.3f}, below the required "
                        f"{CARD_MATCH_MARGIN:.2f} margin."
                    )
                diagnostics[index] = CardMatchDiagnostic(
                    tuple(candidates[:3]),
                    reason,
                )

    candidates = [
        (
            _card_match_score(descriptors[first], descriptors[second]),
            first,
            second,
        )
        for position, first in enumerate(unresolved)
        for second in unresolved[position + 1 :]
    ]
    paired: set[int] = set()
    unknown_groups: list[UnknownCardGroup] = []
    for score, first, second in sorted(candidates, reverse=True):
        if score < PAIR_NAME_THRESHOLD:
            break
        if first in paired or second in paired:
            continue
        paired.update((first, second))
        unknown_groups.append(UnknownCardGroup((first, second), tiles[first]))
    remaining = [index for index in unresolved if index not in paired]
    remaining_pairs = [
        (
            _card_match_score(descriptors[first], descriptors[second]),
            first,
            second,
        )
        for position, first in enumerate(remaining)
        for second in remaining[position + 1 :]
    ]
    for _score, first, second in sorted(remaining_pairs, reverse=True):
        if _score < PAIR_NAME_THRESHOLD:
            break
        if first in paired or second in paired:
            continue
        paired.update((first, second))
        unknown_groups.append(UnknownCardGroup((first, second), tiles[first]))
    for index in unresolved:
        if index not in paired:
            unknown_groups.append(UnknownCardGroup((index,), tiles[index]))

    for number, group in enumerate(unknown_groups, start=1):
        for index in group.indices:
            labels[index] = f"Unknown card {number}"
    return labels, unknown_groups


def _card_preview_image(image: np.ndarray) -> Image.Image:
    preview = Image.new("RGB", CARD_PREVIEW_SIZE, (238, 238, 238))
    thumbnail = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    thumbnail.thumbnail(CARD_PREVIEW_CONTENT_SIZE)
    position = (
        (CARD_PREVIEW_SIZE[0] - thumbnail.width) // 2,
        (CARD_PREVIEW_SIZE[1] - thumbnail.height) // 2,
    )
    preview.paste(thumbnail, position)
    return preview


def load_card_library(path: Path = CARD_LIBRARY_PATH) -> dict[str, list[np.ndarray]]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as saved:
        labels = saved["labels"]
        images = saved["images"]
        if labels.ndim != 1 or images.ndim != 4 or len(labels) != len(images):
            raise ValueError("The saved card library has an invalid shape.")
        if images.shape[-1] != 3:
            raise ValueError("The saved card library does not contain color images.")
        library: dict[str, list[np.ndarray]] = {}
        for label, image in zip(labels.tolist(), images):
            library.setdefault(str(label), []).append(image.copy())
        return library


def save_card_library(
    library: dict[str, list[np.ndarray]], path: Path = CARD_LIBRARY_PATH
) -> None:
    entries = [
        (label, cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA))
        for label, images in library.items()
        for image in images
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="lucky-panel-", suffix=".npz", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            np.savez_compressed(
                temporary,
                labels=np.asarray([label for label, _ in entries], dtype=np.str_),
                images=(
                    np.stack([image for _, image in entries])
                    if entries
                    else np.empty((0, 128, 128, 3), dtype=np.uint8)
                ),
            )
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise


def add_card_example(
    library: dict[str, list[np.ndarray]], name: str, image: np.ndarray
) -> str:
    label = " ".join(name.split())
    if not label:
        raise ValueError("Enter a name for this card artwork.")
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or min(image.shape[:2]) < 32
    ):
        raise ValueError("Choose a color image at least 32 pixels wide and tall.")

    canonical_name = next(
        (existing for existing in library if existing.casefold() == label.casefold()),
        label,
    )
    library.setdefault(canonical_name, []).append(image.copy())
    return canonical_name


def add_card_examples(
    library: dict[str, list[np.ndarray]],
    examples: list[tuple[str, np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    updated = {
        label: [image.copy() for image in images]
        for label, images in library.items()
    }
    for label, image in examples:
        add_card_example(updated, label, image)
    return updated


def clear_card_memory_files(paths: tuple[Path, ...]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def validate_new_card_names(
    names: list[str], existing_names: list[str]
) -> list[str]:
    cleaned = [" ".join(name.split()) for name in names]
    if any(not name for name in cleaned):
        raise ValueError("Every card artwork group needs a name.")

    used_names = {
        " ".join(name.split()).casefold(): name for name in existing_names
    }
    for name in cleaned:
        normalized = name.casefold()
        if normalized in used_names:
            raise ValueError(
                f"'{name}' is already used for '{used_names[normalized]}'. "
                "Each different card artwork needs its own name."
            )
        used_names[normalized] = name
    return cleaned


def rename_card_library(
    library: dict[str, list[np.ndarray]], renames: dict[str, str]
) -> dict[str, list[np.ndarray]]:
    current_names = list(library)
    new_names = validate_new_card_names(
        [renames.get(name, name) for name in current_names], []
    )
    return {
        new_name: library[old_name]
        for old_name, new_name in zip(current_names, new_names)
    }


def remove_card_library_entries(
    library: dict[str, list[np.ndarray]], names: set[str]
) -> dict[str, list[np.ndarray]]:
    missing_names = names.difference(library)
    if missing_names:
        raise ValueError(
            "Cannot remove missing card entries: "
            + ", ".join(sorted(missing_names, key=str.casefold))
        )
    return {
        name: images
        for name, images in library.items()
        if name not in names
    }


def canonicalize_card_group_names(
    existing_names: list[str],
    names: list[str],
    groups: list[UnknownCardGroup],
) -> list[str]:
    cleaned_names = [" ".join(name.split()) for name in names]
    if any(not name for name in cleaned_names):
        raise ValueError("Every card artwork group needs a name.")
    if len(cleaned_names) != len(groups):
        raise ValueError("Every artwork group needs one name.")
    canonical_names = {name.casefold(): name for name in existing_names}
    normalized_names: list[str] = []
    for name in cleaned_names:
        normalized_names.append(canonical_names.setdefault(name.casefold(), name))
    return normalized_names


class LuckyPanelLiveApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1700x1050")
        self.root.minsize(1250, 800)

        self.round_index = 0
        self.flow_state = "ready"
        self.monitor_phase = "waiting_board"
        self.window_handle: int | None = None
        self.capture_bounds: tuple[int, int, int, int] | None = None
        self.camera: dxcam.DXCamera | None = None
        self.capture_stop = threading.Event()
        self.capture_lock = threading.Lock()
        self.latest_capture_frame: np.ndarray | None = None
        self.latest_capture_timestamp: float | None = None
        self.last_processed_capture_timestamp: float | None = None
        self.capture_error: str | None = None
        self.capture_grid_bounds: tuple[int, int, int, int] | None = None
        self.last_board_fingerprint: bytes | None = None
        self.pre_shuffle_capture_frames: deque[
            tuple[float, bytes]
        ] = deque(maxlen=PRE_SHUFFLE_SOURCE_FRAMES)
        self.active_capture_frames: list[tuple[float, bytes]] | None = None
        self.capture_history_overflow = False
        self.source_fps_started = time.perf_counter()
        self.source_fps_count = 0
        self.source_fps_value = 0.0
        self.window_size: tuple[int, int] | None = None
        self.board_bounds: tuple[int, int, int, int] | None = None
        self.candidate_bounds: tuple[int, int, int, int] | None = None
        self.faceup_board: np.ndarray | None = None
        self.faceup_card_tiles: list[np.ndarray] = []
        self.faceup_blue_back_mask: tuple[bool, ...] | None = None
        self.tracking_grid_bounds: tuple[int, int, int, int] | None = None
        self.candidate_board: np.ndarray | None = None
        self.candidate_stable_frames = 0
        self.unknown_groups: list[UnknownCardGroup] = []
        self.unknown_card_diagnostics: dict[int, CardMatchDiagnostic] = {}
        self.unknown_dialog: tk.Toplevel | None = None
        self.labels: list[str] = []
        self.labels_ready = False
        self.previous_board: np.ndarray | None = None
        self.shuffle_stable_frames = 0
        self.shuffle_start_streak = 0
        self.capture_ticks = 0
        self.loop_ticks = 0
        self.grid_guidance_shown = False
        self.photo: ImageTk.PhotoImage | None = None
        self.closed = False
        self.solution_image: np.ndarray | None = None
        self.solution_base_frame: np.ndarray | None = None
        self.solution_destinations: tuple[int, ...] | None = None
        self.solution_swap_report = ""
        self.solution_frame_count = 0
        self.solution_move_count = 0
        self.solution_is_reliable = False
        self.solution_error_text = ""
        self.review_frames: tuple[np.ndarray | bytes, ...] = ()
        self.review_steps: tuple[SwapReviewStep, ...] = ()
        self.review_round_index: int | None = None
        self.known_templates: dict[str, list[np.ndarray]] = {}
        self.capture_fps_started = time.perf_counter()
        self.capture_fps_count = 0
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._load_local_templates()

    @property
    def rows(self) -> int:
        return ROUND_GRIDS[self.round_index][0]

    @property
    def columns(self) -> int:
        return ROUND_GRIDS[self.round_index][1]

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=8)
        controls.pack(fill="x")
        self.start_button = ttk.Button(
            controls, text="Start", command=self._start_first_round
        )
        self.start_button.pack(side="left", padx=3)
        ttk.Button(
            controls,
            text="Edit saved names",
            command=self._edit_saved_card_names,
        ).pack(side="left", padx=3)
        ttk.Button(
            controls,
            text="Bulk add images",
            command=self._add_card_images_from_files,
        ).pack(side="left", padx=3)
        ttk.Button(
            controls,
            text="Clear card memory",
            command=self._clear_card_memory,
        ).pack(side="left", padx=3)
        self.match_review_button = ttk.Button(
            controls,
            text="Review card matches",
            command=self._open_match_review_dialog,
        )
        self.match_review_button.pack_forget()
        self.next_button = ttk.Button(
            controls, text="Next", command=self._start_next_round
        )
        self.force_next_button = ttk.Button(
            controls, text="Force Next Round", command=self._force_next_round
        )
        self.force_next_button.pack(side="left", padx=3)
        self.review_button = ttk.Button(
            controls, text="Review", command=self._open_review_dialog
        )
        self.reset_button = ttk.Button(
            controls, text="Reset", command=self._reset
        )
        self.round_label = ttk.Label(controls, text="Round 1 - 4 x 3")
        self.round_label.pack(side="right", padx=8)
        self.review_button.pack_forget()
        self.capture_fps_text = tk.StringVar(
            value=f"Target {CAPTURE_TARGET_FPS} | DXGI -- | Preview --"
        )
        ttk.Label(controls, textvariable=self.capture_fps_text).pack(
            side="right", padx=8
        )

        main = ttk.Panedwindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True, padx=8, pady=4)
        preview_frame = ttk.Frame(main)
        result_frame = ttk.Frame(main, width=440)
        main.add(preview_frame, weight=5)
        main.add(result_frame, weight=2)
        self.canvas = tk.Canvas(
            preview_frame, background="#1c1c1c", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        ttk.Label(result_frame, text="Recommended flip order").pack(
            anchor="w", padx=6, pady=(4, 3)
        )
        self.result_box = tk.Text(
            result_frame, wrap="word", width=50, height=32, state="disabled"
        )
        self.result_box.pack(fill="both", expand=True, padx=6, pady=4)
        self.status_text = tk.StringVar(
            value="Open PS Remote Play, then press Start."
        )
        ttk.Label(
            self.root,
            textvariable=self.status_text,
            anchor="w",
            padding=(8, 5),
            relief="sunken",
        ).pack(fill="x", side="bottom")

    def _load_local_templates(self) -> None:
        try:
            self.known_templates = load_card_library()
            for label, image in load_special_templates().items():
                self.known_templates.setdefault(label, []).append(image)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            messagebox.showerror(
                "Card memory could not be loaded",
                f"The local card library is invalid:\n{error}",
                parent=self.root,
            )
            self.known_templates = {}

    def _edit_saved_card_names(self) -> None:
        if self.flow_state not in ("ready", "error"):
            messagebox.showinfo(
                "Finish the current round first",
                "Reset the round before editing saved card names.",
                parent=self.root,
            )
            return

        special_names = {special.casefold() for special in SPECIAL_LABELS}
        names = sorted(
            label
            for label in self.known_templates
            if label.casefold() not in special_names
        )
        if not names:
            self._set_status("There are no saved custom card names to edit.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Edit saved card names")
        dialog.geometry("1100x900")
        dialog.minsize(950, 700)
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text="Rename saved card artwork. Names must be unique; special-card "
            "names are fixed. Click Delete beside an entry to mark it, then "
            "click Save names to confirm removal of all its saved examples.",
            wraplength=1040,
            padding=8,
        ).pack(fill="x")

        list_container = ttk.Frame(dialog)
        list_container.pack(fill="both", expand=True, padx=8)
        canvas = tk.Canvas(list_container, width=1040, height=700)
        scrollbar = ttk.Scrollbar(
            list_container, orient="vertical", command=canvas.yview
        )
        rows = ttk.Frame(canvas)
        rows.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=rows, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(canvas_window, width=event.width),
        )
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        name_vars: dict[str, tk.StringVar] = {}
        remove_vars: dict[str, tk.BooleanVar] = {}

        def toggle_remove(
            variable: tk.BooleanVar, button: ttk.Button
        ) -> None:
            marked = not variable.get()
            variable.set(marked)
            button.configure(text="Undo" if marked else "Delete")

        for label in names:
            row = ttk.Frame(rows, padding=4)
            row.pack(fill="x")
            row.grid_columnconfigure(2, weight=1)
            images = self.known_templates[label]
            if images:
                thumbnail = Image.fromarray(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
                thumbnail.thumbnail((144, 120))
                photo = ImageTk.PhotoImage(thumbnail)
                image_label = ttk.Label(row, image=photo)
                image_label.image = photo
                image_label.grid(row=0, column=0, padx=(0, 6), sticky="w")
            ttk.Label(row, text=label, width=18).grid(
                row=0, column=1, padx=4, sticky="w"
            )
            variable = tk.StringVar(value=label)
            ttk.Entry(row, textvariable=variable, width=24).grid(
                row=0, column=2, sticky="ew", padx=4
            )
            remove_variable = tk.BooleanVar(value=False)
            delete_button = ttk.Button(
                row,
                text="Delete",
                width=9,
            )
            delete_button.configure(
                command=lambda var=remove_variable, button=delete_button: (
                    toggle_remove(var, button)
                )
            )
            delete_button.grid(row=0, column=3, padx=(6, 2), sticky="e")
            name_vars[label] = variable
            remove_vars[label] = remove_variable

        buttons = ttk.Frame(dialog, padding=8)
        buttons.pack(fill="x")
        ttk.Button(
            buttons,
            text="Save names",
            command=lambda: self._save_card_name_changes(
                dialog,
                name_vars,
                remove_vars,
            ),
        ).pack(side="right", padx=4)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(
            side="right", padx=4
        )

    def _save_card_name_changes(
        self,
        dialog: tk.Toplevel,
        name_vars: dict[str, tk.StringVar],
        remove_vars: dict[str, tk.BooleanVar],
    ) -> None:
        remove_names = {
            name for name, variable in remove_vars.items() if variable.get()
        }
        if remove_names and not messagebox.askyesno(
            "Remove saved artwork?",
            "Remove these card entries and all their saved artwork examples?\n\n"
            + "\n".join(sorted(remove_names, key=str.casefold)),
            parent=dialog,
        ):
            return

        try:
            retained_library = remove_card_library_entries(
                self.known_templates,
                remove_names,
            )
            renames = {
                old_name: variable.get()
                for old_name, variable in name_vars.items()
                if old_name not in remove_names
            }
            updated_library = rename_card_library(retained_library, renames)
        except ValueError as error:
            messagebox.showwarning(
                "Card names must be unique",
                str(error),
                parent=dialog,
            )
            return

        if updated_library.keys() == self.known_templates.keys():
            unchanged = all(
                updated_library[name] is self.known_templates[name]
                for name in updated_library
            )
            if unchanged:
                dialog.destroy()
                self._set_status("No card names were changed.")
                return

        try:
            save_card_library(updated_library)
        except OSError as error:
            messagebox.showerror(
                "Could not save card names",
                f"Your saved card names were not changed:\n{error}",
                parent=dialog,
            )
            return

        self.known_templates = updated_library
        dialog.destroy()
        if remove_names:
            self._set_status(
                f"Saved card names updated; removed {len(remove_names)} artwork "
                f"entry{'ies' if len(remove_names) != 1 else ''}."
            )
        else:
            self._set_status("Saved card names updated.")

    def _add_card_images_from_files(self) -> None:
        filenames = filedialog.askopenfilenames(
            parent=self.root,
            title="Choose cropped card images",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not filenames:
            return

        examples: list[tuple[str, np.ndarray]] = []
        try:
            for filename in filenames:
                image_data = np.fromfile(filename, dtype=np.uint8)
                image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Could not decode image: {filename}")
                if min(image.shape[:2]) < 32:
                    raise ValueError(
                        f"{filename}: card images must be at least 32 pixels wide "
                        "and tall."
                    )
                examples.append((Path(filename).stem, image))
            updated_library = add_card_examples(self.known_templates, examples)
            save_card_library(updated_library)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror(
                "Card images were not imported",
                "The batch was not saved. Check that every selected file is a "
                f"valid card image:\n{error}",
                parent=self.root,
            )
            return

        self.known_templates = updated_library
        self._set_status(
            f"Imported {len(examples)} card image(s); each filename is its item "
            "name, and repeated names share one entry. Use Review card matches "
            "to correct labels on the current board."
        )

    def _clear_card_memory(self) -> None:
        if self.flow_state not in ("ready", "error"):
            messagebox.showinfo(
                "Finish the current round first",
                "Reset the round before clearing saved card memory.",
                parent=self.root,
            )
            return
        if not messagebox.askyesno(
            "Permanently clear card memory?",
            "Delete every saved card name and image, including legacy special "
            "templates? This cannot be undone.",
            parent=self.root,
        ):
            return

        try:
            clear_card_memory_files(
                (CARD_LIBRARY_PATH, SPECIAL_TEMPLATE_PATH)
            )
        except OSError as error:
            messagebox.showerror(
                "Could not clear card memory",
                f"Some saved card data may remain:\n{error}",
                parent=self.root,
            )
            return

        self.known_templates = {}
        self._reset()
        self._set_status("All saved card names and images were permanently cleared.")

    def _set_status(self, text: str) -> None:
        self.status_text.set(text)

    def _set_result_text(self, text: str) -> None:
        self.result_box.configure(state="normal")
        self.result_box.delete("1.0", "end")
        self.result_box.insert("1.0", text)
        self.result_box.configure(state="disabled")

    def _start_first_round(self) -> None:
        if self.flow_state not in ("ready", "error"):
            return
        self._start_round()

    def _start_next_round(self) -> None:
        if self.flow_state != "solved" or self.round_index >= len(ROUND_GRIDS) - 1:
            return
        self.round_index += 1
        self._start_round()

    def _force_next_round(self) -> None:
        if self.round_index >= len(ROUND_GRIDS) - 1:
            return
        self.round_index += 1
        self._start_round()

    def _start_round(self) -> None:
        self._release_capture_camera()
        self.next_button.pack_forget()
        self._update_force_next_button()
        self.review_button.pack_forget()
        self.review_frames = ()
        self.review_steps = ()
        self.review_round_index = None
        try:
            self.window_handle = find_remote_play_window()
            if self.window_handle is None:
                self._set_status(
                    "Could not find a visible PS Remote Play window. Open it and press Start again."
                )
                self.flow_state = "error"
                self._show_retry_controls()
                return
            bounds = get_window_bounds(self.window_handle)
        except OSError as error:
            self._set_status(str(error))
            self.flow_state = "error"
            self._show_retry_controls()
            return
        if bounds is None:
            self._set_status("PS Remote Play is minimized or not visible.")
            self.flow_state = "error"
            self._show_retry_controls()
            return
        try:
            camera = create_remote_play_camera(self.window_handle, bounds)
        except (OSError, RuntimeError, ValueError) as error:
            self._set_status(f"Could not start continuous screen capture: {error}")
            self.flow_state = "error"
            self._show_retry_controls()
            return
        self.camera = camera
        capture_stop = threading.Event()
        self.capture_stop = capture_stop
        with self.capture_lock:
            self.latest_capture_frame = None
            self.latest_capture_timestamp = None
            self.last_processed_capture_timestamp = None
            self.capture_error = None
            self.capture_grid_bounds = None
            self.last_board_fingerprint = None
            self.pre_shuffle_capture_frames.clear()
            self.active_capture_frames = None
            self.capture_history_overflow = False
            self.source_fps_started = time.perf_counter()
            self.source_fps_count = 0
            self.source_fps_value = 0.0
        threading.Thread(
            target=self._capture_worker,
            args=(camera, capture_stop),
            daemon=True,
        ).start()

        self.flow_state = "watching"
        self.monitor_phase = "waiting_board"
        self.capture_bounds = bounds
        self.window_size = (bounds[2] - bounds[0], bounds[3] - bounds[1])
        self.board_bounds = None
        self.candidate_bounds = None
        self.faceup_board = None
        self.faceup_card_tiles = []
        self.faceup_blue_back_mask = None
        self.tracking_grid_bounds = None
        self.candidate_board = None
        self.candidate_stable_frames = 0
        self.unknown_groups = []
        self.unknown_card_diagnostics = {}
        self.unknown_dialog = None
        self.labels = []
        self.labels_ready = False
        self.previous_board = None
        self.shuffle_stable_frames = 0
        self.shuffle_start_streak = 0
        self.capture_ticks = 0
        self.loop_ticks = 0
        self.capture_fps_started = time.perf_counter()
        self.capture_fps_count = 0
        self.capture_fps_text.set(
            f"Target {CAPTURE_TARGET_FPS} | DXGI starting | Preview starting"
        )
        self.grid_guidance_shown = False
        self.solution_image = None
        self.solution_base_frame = None
        self.solution_destinations = None
        self.solution_swap_report = ""
        self.solution_frame_count = 0
        self.solution_move_count = 0
        self.solution_is_reliable = False
        self.solution_error_text = ""
        self.match_review_button.pack_forget()
        self.start_button.configure(text="Watching...", state="disabled")
        self.next_button.pack_forget()
        self.reset_button.pack(side="left", padx=3)
        self.round_label.configure(
            text=f"Round {self.round_index + 1} - {self.columns} x {self.rows}"
        )
        self._set_result_text("")
        self._set_status(
            f"Continuously capturing PS Remote Play. Looking for the "
            f"{self.columns} x {self.rows} card grid."
        )
        self.root.after(0, self._capture_tick)

    def _capture_tick(self) -> None:
        if (
            self.flow_state != "watching"
            or self.window_handle is None
            or self.camera is None
        ):
            return
        try:
            bounds = get_window_bounds(self.window_handle)
            if bounds is None:
                raise OSError(
                    "PS Remote Play is minimized, closed, or hidden. Restore it to continue."
                )
            if bounds != self.capture_bounds:
                raise OSError(
                    "PS Remote Play moved or changed size. Keep it fixed while watching."
                )
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self._fail_round(f"Screen capture stopped: {error}")
            return

        with self.capture_lock:
            capture_error = self.capture_error
            capture_history_overflow = self.capture_history_overflow
            frame = self.latest_capture_frame
            timestamp = self.latest_capture_timestamp
        if capture_error is not None:
            self._fail_round(f"Screen capture stopped: {capture_error}")
            return
        if capture_history_overflow:
            self._fail_round(
                "The in-memory source-frame buffer is full; the complete swap "
                "sequence could not be retained."
            )
            return
        if (
            frame is None
            or timestamp is None
            or timestamp == self.last_processed_capture_timestamp
        ):
            self.root.after(CAPTURE_INTERVAL_MS, self._capture_tick)
            return
        if frame.size == 0:
            self._fail_round("PS Remote Play produced an empty capture frame.")
            return

        self.last_processed_capture_timestamp = timestamp
        self.capture_fps_count += 1
        elapsed = time.perf_counter() - self.capture_fps_started
        if elapsed >= 1.0:
            with self.capture_lock:
                source_fps = self.source_fps_value
            self.capture_fps_text.set(
                f"Target {CAPTURE_TARGET_FPS} | DXGI {source_fps:.0f} | "
                f"Preview {self.capture_fps_count / elapsed:.0f}"
            )
            self.capture_fps_started = time.perf_counter()
            self.capture_fps_count = 0

        self.loop_ticks += 1
        if self.loop_ticks % 2 == 0:
            overlay_bounds = None
            overlay_label = None
            overlay_color = (0, 210, 255)
            if self.board_bounds is not None:
                overlay_bounds = self._scaled_board_bounds(frame)
                overlay_label = f"TRACKING {self.columns}x{self.rows}"
                overlay_color = (40, 230, 90)
            elif self.candidate_bounds is not None:
                overlay_bounds = self.candidate_bounds
            self._show_frame(frame, overlay_bounds, overlay_color, overlay_label)

        if self.monitor_phase == "waiting_board":
            if self.loop_ticks % GRID_DETECTION_INTERVAL == 0:
                self._look_for_board(frame)
            if (
                self.loop_ticks >= 150
                and self.candidate_bounds is None
                and not self.grid_guidance_shown
            ):
                self.grid_guidance_shown = True
                self._set_status(
                    f"No complete face-up {self.columns} x {self.rows} grid found. "
                    "Maximize or resize PS Remote Play so every card fits, then "
                    "wait for all cards to turn face-up."
                )
        else:
            board = self._crop_board(frame)
            if board is None:
                self._fail_round("The card board left the PS Remote Play window.")
                return
            monitoring_board = self._tracking_frame(board)
            grid_bounds = self._tracking_grid_bounds(frame)
            if grid_bounds is None:
                self._fail_round("Could not locate the tracked card grid.")
                return
            if (
                self.tracking_grid_bounds is not None
                and grid_bounds != self.tracking_grid_bounds
            ):
                self._fail_round(
                    "The tracked grid bounds changed during capture. Reset and try "
                    "again with PS Remote Play at a fixed size."
                )
                return
            self._monitor_board(monitoring_board, grid_bounds)

        if self.flow_state == "watching":
            self.root.after(CAPTURE_INTERVAL_MS, self._capture_tick)

    def _capture_worker(
        self, camera: dxcam.DXCamera, capture_stop: threading.Event
    ) -> None:
        last_timestamp: float | None = None
        last_preview_time = 0.0
        while not capture_stop.is_set():
            try:
                captured = camera.get_latest_frame(
                    copy=False, with_timestamp=True
                )
            except (OSError, RuntimeError, ValueError) as error:
                if not capture_stop.is_set():
                    with self.capture_lock:
                        self.capture_error = str(error)
                return
            if not isinstance(captured, tuple):
                capture_stop.wait(0.001)
                continue
            frame, timestamp = captured
            if timestamp == last_timestamp:
                capture_stop.wait(0.001)
                continue
            last_timestamp = timestamp
            now = time.perf_counter()
            preview_frame = None
            if now - last_preview_time >= 1 / PREVIEW_CAPTURE_FPS:
                preview_frame = frame.copy()
                last_preview_time = now
            with self.capture_lock:
                if capture_stop.is_set():
                    return
                if preview_frame is not None:
                    self.latest_capture_frame = preview_frame
                    self.latest_capture_timestamp = timestamp
                grid_bounds = self.capture_grid_bounds
                history_full = self.capture_history_overflow
                self.source_fps_count += 1
                elapsed = now - self.source_fps_started
                if elapsed >= 1.0:
                    self.source_fps_value = self.source_fps_count / elapsed
                    self.source_fps_started = now
                    self.source_fps_count = 0
            if grid_bounds is None or history_full:
                continue
            x1, y1, x2, y2 = grid_bounds
            height, width = frame.shape[:2]
            if (
                x1 < 0
                or y1 < 0
                or x2 > width
                or y2 > height
                or x2 <= x1
                or y2 <= y1
            ):
                with self.capture_lock:
                    self.capture_error = (
                        "The tracked card grid is outside the captured frame."
                    )
                return
            board = frame[y1:y2, x1:x2]
            try:
                tracking_frame = self._tracking_frame(board)
                fingerprint = hashlib.blake2b(
                    tracking_frame, digest_size=16
                ).digest()
            except (cv2.error, ValueError) as error:
                with self.capture_lock:
                    self.capture_error = f"Could not buffer a card-grid frame: {error}"
                return
            with self.capture_lock:
                if capture_stop.is_set() or grid_bounds != self.capture_grid_bounds:
                    return
                if fingerprint == self.last_board_fingerprint:
                    continue
                self.last_board_fingerprint = fingerprint
            try:
                encoded_frame = self._encode_tracking_frame(tracking_frame)
            except (cv2.error, ValueError) as error:
                with self.capture_lock:
                    self.capture_error = f"Could not buffer a card-grid frame: {error}"
                return
            with self.capture_lock:
                if capture_stop.is_set() or grid_bounds != self.capture_grid_bounds:
                    return
                if self.active_capture_frames is None:
                    self.pre_shuffle_capture_frames.append(
                        (timestamp, encoded_frame)
                    )
                elif len(self.active_capture_frames) < MAX_BUFFERED_SHUFFLE_FRAMES:
                    self.active_capture_frames.append((timestamp, encoded_frame))
                else:
                    self.capture_history_overflow = True

    def _look_for_board(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        scale = min(1.0, GRID_DETECTION_MAX_WIDTH / width)
        if scale < 1:
            resized = cv2.resize(
                frame,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
            detected = detect_card_grid(resized, self.rows, self.columns)
            if detected is None:
                bounds = None
            else:
                bounds = (
                    round(detected[0] / scale),
                    round(detected[1] / scale),
                    round(detected[2] / scale),
                    round(detected[3] / scale),
                )
        else:
            bounds = detect_card_grid(frame, self.rows, self.columns)
        if bounds is None:
            self.candidate_bounds = None
            self.candidate_stable_frames = 0
            self.candidate_board = None
            return
        previous_bounds = self.candidate_bounds
        self.candidate_bounds = bounds
        board = frame[bounds[1] : bounds[3], bounds[0] : bounds[2]].copy()
        if card_presence_fraction(board, self.rows, self.columns) < 0.92:
            self.candidate_stable_frames = 0
            self.candidate_board = None
            self._set_status(
                "I found a possible grid, but not every card is visible. Keep the "
                "full board inside the PS Remote Play window."
            )
            return
        if blue_back_fraction(board, self.rows, self.columns) >= 0.65:
            self.candidate_stable_frames = 0
            self.candidate_board = None
            self._set_status(
                "The grid is visible, but its cards are already face-down. Restart "
                "the round with the full face-up board before pressing Start."
            )
            return
        comparison_board = cv2.resize(
            board, GRID_COMPARISON_SIZE, interpolation=cv2.INTER_AREA
        )
        if (
            self.candidate_board is not None
            and self._bounds_close(previous_bounds, bounds)
            and frame_difference(self.candidate_board, comparison_board)
            <= GRID_MOTION_LIMIT
        ):
            self.candidate_stable_frames += 1
        else:
            self.candidate_stable_frames = 1
        self.candidate_bounds = bounds
        self.candidate_board = comparison_board
        if self.candidate_stable_frames >= GRID_STABLE_FRAMES:
            self._initialize_faceup_board(board, bounds, frame)
        else:
            self._set_status(
                "Grid found. Keep the cards face-up until the outline turns green; "
                "then start the shuffle."
            )

    @staticmethod
    def _bounds_close(
        first: tuple[int, int, int, int] | None,
        second: tuple[int, int, int, int],
    ) -> bool:
        return first is not None and max(
            abs(left - right) for left, right in zip(first, second)
        ) <= 8

    def _initialize_faceup_board(
        self,
        board: np.ndarray,
        bounds: tuple[int, int, int, int],
        frame: np.ndarray,
    ) -> None:
        self.board_bounds = bounds
        self.faceup_board = board.copy()
        self.previous_board = board.copy()
        self.shuffle_start_streak = 0
        with self.capture_lock:
            self.capture_grid_bounds = bounds
            self.last_board_fingerprint = None
            self.pre_shuffle_capture_frames.clear()
            self.active_capture_frames = None
            self.capture_history_overflow = False
        grid_bounds = self._tracking_grid_bounds(frame, bounds)
        if grid_bounds is None:
            self._fail_round(
                "Could not capture the shuffle area around the card grid."
            )
            return
        self.tracking_grid_bounds = grid_bounds
        self.candidate_bounds = None
        self.candidate_board = None
        self.candidate_stable_frames = 0
        try:
            card_boxes = detect_card_boxes(frame, self.rows, self.columns)
            if card_boxes is None:
                self._fail_round(
                    "Could not isolate every card from the full board image."
                )
                return
            card_tiles = [
                frame[y : y + height, x : x + width].copy()
                for x, y, width, height in card_boxes
            ]
            self.faceup_card_tiles = [tile.copy() for tile in card_tiles]
            self.faceup_blue_back_mask = blue_back_mask(
                self._tracking_frame(board), self.rows, self.columns
            )
            self.labels, self.unknown_groups = recognize_unknown_cards(
                board,
                self.rows,
                self.columns,
                self.known_templates,
                diagnostics=self.unknown_card_diagnostics,
                card_tiles=card_tiles,
            )
        except (cv2.error, ValueError) as error:
            self._fail_round(f"Could not recognize card artwork: {error}")
            return
        self.labels_ready = not self.unknown_groups
        self.monitor_phase = "armed" if self.labels_ready else "labeling"
        self._set_result_text(self._describe_current_labels())
        if self.labels_ready:
            self.match_review_button.pack(side="left", padx=3)
            self._set_status(
                "Board recognized. Tracking the shuffle; the green outline shows "
                "the area being analyzed."
            )
        else:
            self._set_status(
                f"Found {len(self.unknown_groups)} new artwork group(s). "
                "Label only the cards not yet in memory."
            )
            self._prompt_unknown_cards()

    def _describe_current_labels(self) -> str:
        lines = [
            f"{cell_name(index, self.rows, self.columns)}: {label}"
            for index, label in enumerate(self.labels)
        ]
        return "\n".join(lines)

    def _refresh_solution_for_current_labels(self) -> None:
        if (
            self.solution_base_frame is None
            or self.solution_destinations is None
        ):
            self._set_result_text(self._describe_current_labels())
            return

        self.solution_image = annotate_solution(
            self.solution_base_frame,
            self.labels,
            self.solution_destinations,
            self.rows,
            self.columns,
        )
        if self.solution_is_reliable:
            result_text = make_solution_text(
                self.labels,
                self.solution_destinations,
                self.rows,
                self.columns,
            )
            result_text += f"\n\n{self.solution_swap_report}"
            result_text += (
                f"\n\nApplied {self.solution_move_count} confirmed swaps from "
                f"{self.solution_frame_count} captured frames. "
                "Review the live board before choosing."
            )
        else:
            result_text = (
                "NO RELIABLE SOLUTION\n\n"
                f"{self.solution_error_text}\n\n{self.solution_swap_report}\n\n"
                "The displayed board map is partial and may be incorrect."
            )
        self._set_result_text(result_text)
        self._show_frame(self.solution_image, allow_upscale=True)

    def _reanalyze_corrected_round(self) -> None:
        if (
            self.review_round_index is None
            or not self.review_frames
        ):
            self._refresh_solution_for_current_labels()
            return

        rows, columns = ROUND_GRIDS[self.review_round_index]
        frames = list(self.review_frames)
        initial_frame = frames[0]
        if isinstance(initial_frame, bytes):
            initial_frame = cv2.imdecode(
                np.frombuffer(initial_frame, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if initial_frame is None:
                messagebox.showerror(
                    "Starting review frame unavailable",
                    "The saved starting frame could not be decoded, so the "
                    "shuffle could not be rechecked.",
                    parent=self.root,
                )
                self._refresh_solution_for_current_labels()
                return
        height, width = initial_frame.shape[:2]
        grid_bounds = (0, 0, width, height)
        round_index = self.review_round_index
        self.flow_state = "solving"
        self.monitor_phase = "solving"
        self.match_review_button.configure(state="disabled")
        self._set_status("Rechecking the shuffle using your corrected card labels.")
        threading.Thread(
            target=self._analyze_round,
            args=(
                frames,
                list(self.labels),
                rows,
                columns,
                grid_bounds,
                round_index,
            ),
            daemon=True,
        ).start()

    def _prompt_unknown_cards(self) -> None:
        if self.faceup_board is None:
            self._fail_round(
                "The face-up board was lost before card artwork could be reviewed."
            )
            return
        dialog = tk.Toplevel(self.root)
        self.unknown_dialog = dialog
        dialog.title("Identify new cards")
        dialog.geometry("1120x820")
        dialog.minsize(900, 600)
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text=(
                "Each item below was not matched confidently. Compare it with the "
                "closest saved artwork and read why it was flagged. Select a saved "
                "name, use the closest match, or type a new name."
            ),
            wraplength=1060,
            padding=8,
        ).pack(fill="x")

        list_container = ttk.Frame(dialog)
        list_container.pack(fill="both", expand=True, padx=8, pady=4)
        canvas = tk.Canvas(list_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            list_container, orient="vertical", command=canvas.yview
        )
        rows = ttk.Frame(canvas)
        rows.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=rows, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(canvas_window, width=event.width),
        )
        canvas.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"),
        )
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        entries: list[tk.StringVar] = []
        existing_names = sorted(
            self.known_templates,
            key=lambda name: name.casefold(),
        )

        def add_thumbnail(parent: ttk.Frame, image: np.ndarray, title: str) -> None:
            panel = ttk.Frame(parent, padding=3)
            panel.pack(side="left", fill="x", expand=True, anchor="n")
            ttk.Label(
                panel,
                text=title,
                wraplength=CARD_PREVIEW_SIZE[0],
                justify="center",
            ).pack()
            photo = ImageTk.PhotoImage(_card_preview_image(image))
            image_label = ttk.Label(panel, image=photo)
            image_label.image = photo
            image_label.pack(pady=3)

        for number, group in enumerate(self.unknown_groups, start=1):
            cells = ", ".join(
                cell_name(index, self.rows, self.columns) for index in group.indices
            )
            group_frame = ttk.LabelFrame(
                rows,
                text=f"Artwork group {number} - cards {cells}",
                padding=8,
            )
            group_frame.pack(fill="x", expand=True, padx=4, pady=5)

            comparisons = ttk.Frame(group_frame)
            comparisons.pack(fill="x")
            best_for_group: CardMatchCandidate | None = None
            for position, index in enumerate(group.indices):
                tile = crop_card_region(self.faceup_card_tiles[index])
                diagnostic = self.unknown_card_diagnostics.get(index)
                comparison = ttk.LabelFrame(
                    comparisons,
                    text=f"Card {cell_name(index, self.rows, self.columns)}",
                    padding=5,
                )
                comparisons.grid_columnconfigure(position, weight=1)
                comparison.grid(
                    row=0,
                    column=position,
                    sticky="new",
                    padx=(0, 8),
                    pady=3,
                )
                images = ttk.Frame(comparison)
                images.pack(fill="x")
                add_thumbnail(images, tile, "Seen on board")
                if diagnostic and diagnostic.candidates:
                    closest = diagnostic.candidates[0]
                    if best_for_group is None or closest.score > best_for_group.score:
                        best_for_group = closest
                    add_thumbnail(
                        images,
                        closest.image,
                        f"Closest saved: {closest.label}",
                    )
                    score_text = (
                        f"Combined: {closest.score:.3f} "
                        f"(features: {closest.descriptor_score:.3f}; "
                        f"inner color/image: {closest.image_score:.3f})"
                    )
                    candidate_text = "Other close matches: " + ", ".join(
                        f"{candidate.label} ({candidate.score:.3f}; "
                        f"features {candidate.descriptor_score:.3f}, "
                        f"inner color/image {candidate.image_score:.3f})"
                        for candidate in diagnostic.candidates[1:]
                    )
                else:
                    ttk.Label(
                        images,
                        text="No saved artwork was available to compare.",
                        wraplength=180,
                    ).pack(side="left", padx=8)
                    score_text = ""
                    candidate_text = ""
                if score_text:
                    ttk.Label(
                        comparison,
                        text=score_text,
                        wraplength=430,
                        justify="left",
                    ).pack(anchor="w", pady=(2, 0))
                ttk.Label(
                    comparison,
                    text=(
                        diagnostic.reason
                        if diagnostic
                        else "No comparison details are available."
                    ),
                    wraplength=430,
                    justify="left",
                ).pack(anchor="w", pady=(3, 0))
                if candidate_text:
                    ttk.Label(
                        comparison,
                        text=candidate_text,
                        wraplength=430,
                        justify="left",
                    ).pack(anchor="w", pady=(2, 0))

            name_row = ttk.Frame(group_frame)
            name_row.pack(fill="x", pady=(6, 0))
            ttk.Label(name_row, text="Name for this artwork:").pack(
                side="left", padx=(0, 6)
            )
            variable = tk.StringVar()
            name_combo = ttk.Combobox(
                name_row,
                textvariable=variable,
                values=existing_names,
                width=34,
            )
            name_combo.pack(side="left", padx=4)
            if best_for_group is not None:
                ttk.Button(
                    name_row,
                    text=f"Use closest: {best_for_group.label}",
                    command=lambda value=variable, candidate=best_for_group: value.set(
                        candidate.label
                    ),
                ).pack(side="left", padx=5)
            entries.append(variable)
        ttk.Button(
            dialog,
            text="Use names this round",
            command=lambda: self._save_unknown_cards(dialog, entries),
        ).pack(pady=8)
        dialog.protocol(
            "WM_DELETE_WINDOW", lambda: self._cancel_unknown_dialog(dialog)
        )
        self._notify_name_input()

    def _notify_name_input(self) -> None:
        try:
            show_name_input_notification()
        except (ImportError, OSError) as error:
            self._set_status(
                f"Could not send the card-name notification: {error}"
            )

    def _cancel_unknown_dialog(self, dialog: tk.Toplevel) -> None:
        self.unknown_dialog = None
        dialog.destroy()
        self._fail_round(
            "Card identification was canceled. Retry the round to continue."
        )

    def _save_unknown_cards(
        self, dialog: tk.Toplevel, entries: list[tk.StringVar]
    ) -> None:
        names = [entry.get().strip() for entry in entries]
        if any(not name for name in names):
            messagebox.showwarning(
                "Names needed",
                "Enter a name for each new artwork group.",
                parent=dialog,
            )
            return
        if self.faceup_board is None:
            messagebox.showerror(
                "Board is no longer available",
                "The face-up board was lost. Reset and start the round again.",
                parent=dialog,
            )
            return

        try:
            names = canonicalize_card_group_names(
                list(self.known_templates),
                names,
                self.unknown_groups,
            )
        except ValueError as error:
            messagebox.showwarning(
                "Card names could not be used",
                str(error),
                parent=dialog,
            )
            return

        for name, group in zip(names, self.unknown_groups):
            for index in group.indices:
                self.labels[index] = name
        self.unknown_dialog = None
        dialog.destroy()
        self.labels_ready = True
        self.match_review_button.pack(side="left", padx=3)
        self.monitor_phase = (
            "armed" if self.monitor_phase == "labeling" else self.monitor_phase
        )
        self._set_result_text(self._describe_current_labels())
        self._set_status(
            "Using these card names for this round only; the saved card library "
            "was not changed."
        )
        if self.monitor_phase == "ready_to_solve":
            self._solve_round()

    def _open_match_review_dialog(self) -> None:
        if not self.labels_ready or len(self.faceup_card_tiles) != len(self.labels):
            self._set_status("No fully labeled starting board is available to review.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Review card matches")
        dialog.geometry("1350x900")
        dialog.minsize(1000, 650)
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(
            dialog,
            text=(
                "The scores are similarity evidence, not probabilities. Compare "
                "each board crop with the saved examples. Change any wrong label "
                "and save to add that crop as a local learning example."
            ),
            wraplength=1300,
            padding=8,
        ).pack(fill="x")

        list_container = ttk.Frame(dialog)
        list_container.pack(fill="both", expand=True, padx=8, pady=4)
        canvas = tk.Canvas(list_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            list_container, orient="vertical", command=canvas.yview
        )
        rows = ttk.Frame(canvas)
        rows.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=rows, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(canvas_window, width=event.width),
        )
        canvas.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"),
        )
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        known_names = sorted(self.known_templates, key=str.casefold)
        corrected_names: dict[int, tk.StringVar] = {}

        def add_thumbnail(
            parent: ttk.Frame, image: np.ndarray, title: str
        ) -> None:
            panel = ttk.Frame(parent, padding=3)
            panel.pack(side="left", anchor="n", padx=3)
            ttk.Label(
                panel,
                text=title,
                wraplength=CARD_PREVIEW_SIZE[0],
                justify="center",
            ).pack()
            photo = ImageTk.PhotoImage(_card_preview_image(image))
            image_label = ttk.Label(panel, image=photo)
            image_label.image = photo
            image_label.pack(pady=3)

        for index, tile in enumerate(self.faceup_card_tiles):
            current_label = self.labels[index]
            row = ttk.LabelFrame(
                rows,
                text=f"{cell_name(index, self.rows, self.columns)} - current label: "
                f"{current_label}",
                padding=6,
            )
            row.pack(fill="x", expand=True, padx=4, pady=4)
            thumbnails = ttk.Frame(row)
            thumbnails.pack(fill="x")
            add_thumbnail(thumbnails, crop_card_region(tile), "Seen on board")

            diagnostic = self.unknown_card_diagnostics.get(index)
            if diagnostic is None:
                ttk.Label(
                    thumbnails,
                    text="No match evidence was recorded for this card.",
                    wraplength=260,
                ).pack(side="left", padx=8)
                explanation = ""
            else:
                for candidate in diagnostic.candidates:
                    add_thumbnail(
                        thumbnails,
                        candidate.image,
                        (
                            f"{candidate.label}\n"
                            f"combined {candidate.score:.3f}\n"
                            f"features {candidate.descriptor_score:.3f}\n"
                            f"color/image {candidate.image_score:.3f}"
                        ),
                    )
                explanation = (
                    f"Original match: {diagnostic.matched_label or 'unresolved'}. "
                    f"{diagnostic.reason}"
                )
            if explanation:
                ttk.Label(
                    row,
                    text=explanation,
                    wraplength=1250,
                    justify="left",
                ).pack(anchor="w", pady=(2, 4))

            correction_row = ttk.Frame(row)
            correction_row.pack(fill="x")
            ttk.Label(correction_row, text="Correct label:").pack(
                side="left", padx=(0, 6)
            )
            variable = tk.StringVar(value=current_label)
            ttk.Combobox(
                correction_row,
                textvariable=variable,
                values=known_names,
                width=36,
            ).pack(side="left", padx=4)
            corrected_names[index] = variable

        buttons = ttk.Frame(dialog, padding=8)
        buttons.pack(fill="x")
        ttk.Button(
            buttons,
            text="Save corrections and learn",
            command=lambda: self._save_card_match_corrections(
                dialog,
                corrected_names,
            ),
        ).pack(side="right", padx=4)
        ttk.Button(buttons, text="Close", command=dialog.destroy).pack(
            side="right", padx=4
        )

    def _save_card_match_corrections(
        self,
        dialog: tk.Toplevel,
        corrected_names: dict[int, tk.StringVar],
    ) -> None:
        if len(self.faceup_card_tiles) != len(self.labels):
            messagebox.showerror(
                "Starting card images unavailable",
                "The starting card crops are no longer available. Reset and "
                "capture the board again before saving corrections.",
                parent=dialog,
            )
            return

        changes: dict[int, str] = {}
        for index, variable in corrected_names.items():
            name = " ".join(variable.get().split())
            if not name:
                messagebox.showwarning(
                    "Card names needed",
                    f"Enter a label for {cell_name(index, self.rows, self.columns)}.",
                    parent=dialog,
                )
                return
            if name.casefold() != self.labels[index].casefold():
                changes[index] = name
        if not changes:
            dialog.destroy()
            self._set_status("No card-label corrections were made.")
            return

        updated_library = {
            label: [sample.copy() for sample in images]
            for label, images in self.known_templates.items()
        }
        updated_labels = self.labels.copy()
        try:
            for index, name in changes.items():
                updated_labels[index] = add_card_example(
                    updated_library,
                    name,
                    crop_card_region(self.faceup_card_tiles[index]),
                )
            save_card_library(updated_library)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror(
                "Corrections were not saved",
                f"The card library and labels were left unchanged:\n{error}",
                parent=dialog,
            )
            return

        self.known_templates = updated_library
        self.labels = updated_labels
        dialog.destroy()
        recheck = (
            self.flow_state in ("solved", "error")
            and bool(self.review_frames)
        )
        if recheck:
            self._reanalyze_corrected_round()
        else:
            self._refresh_solution_for_current_labels()
        self._set_status(
            f"Saved {len(changes)} correction(s) as local training examples."
            + (" Rechecking the shuffle." if recheck else "")
        )

    def _monitor_board(
        self,
        board: np.ndarray,
        grid_bounds: tuple[int, int, int, int],
    ) -> None:
        back_mask = blue_back_mask(board, self.rows, self.columns)
        backs = sum(back_mask) / len(back_mask)
        presence = card_presence_fraction(board, self.rows, self.columns)
        motion = (
            frame_difference(self.previous_board, board)
            if self.previous_board is not None
            else float("inf")
        )

        if self.monitor_phase in ("armed", "labeling"):
            if (
                self.faceup_blue_back_mask is None
                or len(self.faceup_blue_back_mask) != len(back_mask)
            ):
                self._fail_round("The face-up card baseline was lost.")
                return
            new_back_count = sum(
                current and not initial
                for current, initial in zip(back_mask, self.faceup_blue_back_mask)
            )
            minimum_new_back_count = max(
                2, (self.rows * self.columns + 4) // 5
            )
            required_start_frames = ROUND_SHUFFLE_START_STABLE_FRAMES[
                min(self.round_index, len(ROUND_SHUFFLE_START_STABLE_FRAMES) - 1)
            ]
            if new_back_count >= minimum_new_back_count:
                self.shuffle_start_streak += 1
            else:
                self.shuffle_start_streak = 0

            if self.shuffle_start_streak >= required_start_frames:
                if self.faceup_board is None:
                    self._fail_round("The face-up starting frame was lost.")
                    return
                if self.tracking_grid_bounds != grid_bounds:
                    self._fail_round(
                        "The tracked grid bounds changed before the shuffle. "
                        "Reset and try again."
                    )
                    return
                with self.capture_lock:
                    self.active_capture_frames = list(
                        self.pre_shuffle_capture_frames
                    )
                    self.capture_history_overflow = False
                self.monitor_phase = "capturing"
                self.shuffle_stable_frames = 0
                self.shuffle_start_streak = 0
                self.capture_ticks = 1
                self._set_status(
                    "Cards turning. Recording the shuffle in memory; the preview "
                    "outline marks the tracked board."
                )
        elif self.monitor_phase == "capturing":
            self.capture_ticks += 1
            if (
                presence >= 0.92
                and backs
                >= (self.rows * self.columns - MAX_FINAL_FACE_UP_CARDS)
                / (self.rows * self.columns)
                and motion <= GRID_MOTION_LIMIT
            ):
                self.shuffle_stable_frames += 1
            else:
                self.shuffle_stable_frames = 0

            required_stable_frames = ROUND_SHUFFLE_STABLE_FRAMES[
                min(self.round_index, len(ROUND_SHUFFLE_STABLE_FRAMES) - 1)
            ]
            if self.shuffle_stable_frames >= required_stable_frames:
                if self.labels_ready:
                    self._solve_round()
                else:
                    self.monitor_phase = "ready_to_solve"
                    self._set_status(
                        "Shuffle settled. Finish identifying the new cards to solve."
                    )
        self.previous_board = board.copy()

    def _solve_round(self) -> None:
        if self.flow_state != "watching" or self.capture_ticks == 0:
            return
        if self.faceup_board is None:
            self._fail_round("The face-up starting board was lost before analysis.")
            return
        with self.capture_lock:
            capture_history_overflow = self.capture_history_overflow
            captured_source_frames = list(self.active_capture_frames or ())
            self.active_capture_frames = None
        if capture_history_overflow:
            self._fail_round(
                "The in-memory source-frame buffer is full; the complete swap "
                "sequence could not be retained."
            )
            return
        initial_frame = self._tracking_frame(self.faceup_board)
        frames = [initial_frame]
        frames.extend(frame for _, frame in captured_source_frames)
        if len(frames) < 3:
            self._fail_round(
                "Too few source frames were retained to verify the shuffle."
            )
            return
        self.monitor_phase = "solving"
        self.flow_state = "solving"
        self.match_review_button.configure(state="disabled")
        self._set_status(
            f"Analyzing {len(frames)} buffered frames (120 FPS capture target); "
            "no video file is being saved."
        )
        self._release_capture_camera()
        grid_bounds = (0, 0, frames[0].shape[1], frames[0].shape[0])
        labels = list(self.labels)
        rows, columns = self.rows, self.columns
        round_index = self.round_index
        threading.Thread(
            target=self._analyze_round,
            args=(frames, labels, rows, columns, grid_bounds, round_index),
            daemon=True,
        ).start()

    def _analyze_round(
        self,
        frames: list[np.ndarray | bytes],
        labels: list[str],
        rows: int,
        columns: int,
        grid_bounds: tuple[int, int, int, int],
        round_index: int,
    ) -> None:
        destinations: tuple[int, ...] | None = None
        final_frame: np.ndarray | None = None
        error_text: str | None = None
        moves: tuple[tuple[int, int], ...] = ()
        review_steps: list[SwapReviewStep] = []
        try:
            moves = detect_shuffle_swaps(
                frames,
                rows,
                columns,
                grid_bounds,
                initial_labels=labels,
                round_index=round_index,
                review_steps=review_steps,
            )
            destinations = destinations_from_swaps(rows * columns, moves)
            grid_x1, grid_y1, grid_x2, grid_y2 = grid_bounds
            final_source = frames[-1]
            if isinstance(final_source, bytes):
                final_source = cv2.imdecode(
                    np.frombuffer(final_source, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if final_source is None:
                    raise ValueError(
                        "The final buffered shuffle frame could not be decoded."
                    )
            final_frame = final_source[grid_y1:grid_y2, grid_x1:grid_x2].copy()
            expected_moves = EXPECTED_SWAPS_PER_ROUND[round_index]
            if len(moves) != expected_moves:
                error_text = (
                    f"Only {len(moves)} of {expected_moves} expected card swaps "
                    "were confirmed. Wait for the cards to settle and retry."
                )
        except (ValueError, cv2.error) as error:
            error_text = str(error)
        self.review_frames = tuple(frames)
        self.review_steps = tuple(review_steps)
        self.review_round_index = round_index
        swap_lines = [
            f"{cell_name(first, rows, columns)} <-> "
            f"{cell_name(second, rows, columns)}"
            for first, second in moves
        ]
        if swap_lines:
            swap_report = "Confirmed swaps (in order):\n" + "\n".join(swap_lines)
        else:
            swap_report = "No confirmed pairwise swaps were detected."
        if not self.closed:
            self.root.after(
                0,
                lambda: self._finish_round(
                    destinations,
                    final_frame,
                    error_text,
                    labels,
                    rows,
                    columns,
                    round_index,
                    len(frames),
                    moves,
                    swap_report,
                ),
            )

    def _finish_round(
        self,
        destinations: tuple[int, ...] | None,
        final_frame: np.ndarray | None,
        error_text: str | None,
        labels: list[str],
        rows: int,
        columns: int,
        round_index: int,
        frame_count: int,
        moves: tuple[tuple[int, int], ...],
        swap_report: str,
    ) -> None:
        if self.round_index != round_index or self.flow_state != "solving":
            return
        if destinations is None or final_frame is None:
            self._fail_round(error_text or "The swap log did not return a board map.")
            return

        self.solution_base_frame = final_frame.copy()
        self.solution_destinations = destinations
        self.solution_swap_report = swap_report
        self.solution_frame_count = frame_count
        self.solution_move_count = len(moves)
        self.solution_is_reliable = error_text is None
        self.solution_error_text = error_text or ""

        if error_text is not None:
            self.solution_image = annotate_solution(
                final_frame, labels, destinations, rows, columns
            )
            result_text = (
                "NO RELIABLE SOLUTION\n\n"
                f"{error_text}\n\n{swap_report}\n\n"
                "The displayed board map is partial and may be incorrect."
            )
            self._set_result_text(result_text)
            self._show_frame(self.solution_image, allow_upscale=True)
            self.flow_state = "error"
            self.monitor_phase = "error"
            self.start_button.configure(text="Retry", state="normal")
            self.start_button.pack(side="left", padx=3)
            self.next_button.pack_forget()
            self.reset_button.pack(side="left", padx=3)
            self._show_review_button()
            self.match_review_button.configure(state="normal")
            self._set_status(error_text)
            return

        try:
            solution_text = make_solution_text(labels, destinations, rows, columns)
        except ValueError as error:
            self._fail_round(str(error))
            return

        self.solution_image = annotate_solution(
            final_frame, labels, destinations, rows, columns
        )
        solution_text += f"\n\n{swap_report}"
        solution_text += (
            f"\n\nApplied {len(moves)} confirmed swaps from "
            f"{frame_count} captured frames. "
            "Review the live board before choosing."
        )
        self._set_result_text(solution_text)
        self._show_frame(self.solution_image, allow_upscale=True)
        self.flow_state = "solved"
        self.monitor_phase = "solved"
        self.start_button.pack_forget()
        self.next_button.pack(side="left", padx=3)
        self.reset_button.pack(side="left", padx=3)
        self._update_force_next_button()
        self._show_review_button()
        self.match_review_button.configure(state="normal")
        self.next_button.configure(
            state="normal"
            if self.round_index < len(ROUND_GRIDS) - 1
            else "disabled"
        )
        self.round_label.configure(
            text=f"Round {self.round_index + 1} - {columns} x {rows}"
        )
        self._set_status("Solution ready. Choose Next for the larger board or Reset.")

    def _fail_round(self, reason: str) -> None:
        self._release_capture_camera()
        self.flow_state = "error"
        self.monitor_phase = "error"
        if self.unknown_dialog is not None:
            if self.unknown_dialog.winfo_exists():
                self.unknown_dialog.destroy()
            self.unknown_dialog = None
        self._set_result_text("NO RELIABLE SOLUTION\n\n" + reason)
        self.start_button.configure(text="Retry", state="normal")
        self.start_button.pack(side="left", padx=3)
        self.next_button.pack_forget()
        self.reset_button.pack(side="left", padx=3)
        self._update_force_next_button()
        self._show_review_button()
        self.match_review_button.configure(state="normal")
        self._set_status(reason)

    def _show_review_button(self) -> None:
        if self.review_steps and self.review_frames:
            self.review_button.pack(side="left", padx=3)
        else:
            self.review_button.pack_forget()

    def _open_review_dialog(self) -> None:
        round_index = self.review_round_index
        if not self.review_steps or not self.review_frames or round_index is None:
            self._set_status("No shuffle review data is available for this round.")
            return

        rows, columns = ROUND_GRIDS[round_index]
        required_confirmations = 2 if round_index >= 2 else 3
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Round {round_index + 1} Shuffle Review")
        dialog.geometry("1500x900")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(
            dialog,
            text=(
                "Select a frame to inspect the captured board, artwork labels, "
                "match scores, swap candidates, and confirmation decisions."
            ),
            wraplength=1400,
            padding=8,
        ).pack(fill="x")
        body = ttk.Panedwindow(dialog, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        timeline = ttk.Frame(body, width=380)
        detail_panel = ttk.Frame(body)
        body.add(timeline, weight=1)
        body.add(detail_panel, weight=4)
        ttk.Label(timeline, text="Captured frames").pack(anchor="w")
        timeline_scroll = ttk.Scrollbar(timeline, orient="vertical")
        timeline_list = tk.Listbox(
            timeline,
            width=52,
            exportselection=False,
            yscrollcommand=timeline_scroll.set,
        )
        timeline_scroll.configure(command=timeline_list.yview)
        timeline_list.pack(side="left", fill="both", expand=True)
        timeline_scroll.pack(side="right", fill="y")

        preview = ttk.Label(detail_panel, anchor="center")
        preview.pack(fill="both", expand=True)
        details = tk.Text(detail_panel, height=17, wrap="word", state="disabled")
        details.pack(fill="x", expand=False)

        def swap_name(pair: tuple[int, int]) -> str:
            first, second = pair
            return (
                f"{cell_name(first, rows, columns)} <-> "
                f"{cell_name(second, rows, columns)}"
            )

        for step in self.review_steps:
            if step.frame_index == 0:
                summary = "starting face-up board"
            elif step.decision.confirmed_swaps:
                summary = "confirmed " + ", ".join(
                    swap_name(pair) for pair in step.decision.confirmed_swaps
                )
            elif step.decision.pending_confirmations:
                first, second, count = step.decision.pending_confirmations[0]
                summary = (
                    f"pending {cell_name(first, rows, columns)} <-> "
                    f"{cell_name(second, rows, columns)} ({count}/"
                    f"{required_confirmations})"
                )
            else:
                changed = [
                    f"{cell_name(index, rows, columns)}={label or '?'}"
                    for index, source in enumerate(step.match_sources)
                    if "unchanged" not in source
                    for label in [step.visible_labels[index]]
                ]
                summary = (
                    "observed " + ", ".join(changed[:3])
                    if changed
                    else "no label changes"
                )
            timeline_list.insert(
                "end", f"Frame {step.frame_index:04d}: {summary}"
            )

        def show_step(_event: object | None = None) -> None:
            del _event
            selected = timeline_list.curselection()
            if not selected:
                return
            step_index = selected[0]
            step = self.review_steps[step_index]
            source_frame = self.review_frames[step.frame_index]
            if isinstance(source_frame, bytes):
                frame = cv2.imdecode(
                    np.frombuffer(source_frame, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if frame is None:
                    messagebox.showerror(
                        "Review frame unavailable",
                        f"Captured frame {step.frame_index} could not be decoded.",
                        parent=dialog,
                    )
                    return
            else:
                frame = source_frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((1050, 520))
            photo = ImageTk.PhotoImage(image)
            preview.configure(image=photo)
            preview.image = photo

            lines = [
                f"Frame {step.frame_index} of {len(self.review_steps) - 1}",
                f"Swap confirmation threshold: {required_confirmations} consecutive frames",
                f"Artwork match threshold: {CARD_MATCH_THRESHOLD:.3f} "
                f"with label margin {CARD_MATCH_MARGIN:.3f}; "
                f"feature/image weights: {CARD_DESCRIPTOR_WEIGHT:.2f}/"
                f"{CARD_IMAGE_WEIGHT:.2f}; "
                f"tile change threshold: {TILE_CHANGE_THRESHOLD:.1f}",
                "",
                "What the detector saw in each cell:",
            ]
            for index, label in enumerate(step.visible_labels):
                score = step.match_scores[index]
                score_text = (
                    f"{score:.3f}" if score is not None else "not rescored"
                )
                lines.append(
                    f"{cell_name(index, rows, columns)}: "
                    f"{label or 'no match'} | {step.match_sources[index]} "
                    f"| score: {score_text}"
                )
            lines.append("")
            candidates = step.decision.candidate_swaps
            lines.append(
                "Reciprocal swap candidates: "
                + (
                    ", ".join(swap_name(pair) for pair in candidates)
                    if candidates
                    else "none"
                )
            )
            pending = step.decision.pending_confirmations
            lines.append(
                "Waiting for confirmation: "
                + (
                    ", ".join(
                        f"{cell_name(first, rows, columns)} <-> "
                        f"{cell_name(second, rows, columns)} "
                        f"({count}/{required_confirmations})"
                        for first, second, count in pending
                    )
                    if pending
                    else "none"
                )
            )
            lines.append(
                "Swap(s) confirmed on this frame: "
                + (
                    ", ".join(
                        swap_name(pair)
                        for pair in step.decision.confirmed_swaps
                    )
                    if step.decision.confirmed_swaps
                    else "none"
                )
            )
            confirmed_so_far = [
                pair
                for earlier_step in self.review_steps[: step_index + 1]
                for pair in earlier_step.decision.confirmed_swaps
            ]
            lines.append(
                "Confirmed swaps so far: "
                + (
                    ", ".join(swap_name(pair) for pair in confirmed_so_far)
                    if confirmed_so_far
                    else "none"
                )
            )
            lines.append("")
            lines.append("Tracked board state after this frame:")
            lines.extend(
                f"{cell_name(index, rows, columns)}: {label}"
                for index, label in enumerate(step.decision.tracked_labels)
            )
            details.configure(state="normal")
            details.delete("1.0", "end")
            details.insert("1.0", "\n".join(lines))
            details.configure(state="disabled")

        timeline_list.bind("<<ListboxSelect>>", show_step)
        nav = ttk.Frame(dialog, padding=8)
        nav.pack(fill="x")

        def select_step(offset: int) -> None:
            selected = timeline_list.curselection()
            current = selected[0] if selected else 0
            target = min(
                max(0, current + offset),
                len(self.review_steps) - 1,
            )
            timeline_list.selection_clear(0, "end")
            timeline_list.selection_set(target)
            timeline_list.activate(target)
            timeline_list.see(target)
            show_step()

        ttk.Button(nav, text="Previous frame", command=lambda: select_step(-1)).pack(
            side="left", padx=3
        )
        ttk.Button(nav, text="Next frame", command=lambda: select_step(1)).pack(
            side="left", padx=3
        )
        ttk.Button(nav, text="Close", command=dialog.destroy).pack(
            side="right", padx=3
        )
        timeline_list.selection_set(0)
        timeline_list.activate(0)
        show_step()

    def _show_retry_controls(self) -> None:
        self.start_button.configure(text="Retry", state="normal")
        self.start_button.pack(side="left", padx=3)
        self.next_button.pack_forget()
        self._update_force_next_button()
        self.reset_button.pack(side="left", padx=3)

    def _update_force_next_button(self) -> None:
        self.force_next_button.configure(
            state=(
                "normal"
                if self.round_index < len(ROUND_GRIDS) - 1
                else "disabled"
            )
        )

    def _reset(self) -> None:
        self._release_capture_camera()
        self.round_index = 0
        self._update_force_next_button()
        self.flow_state = "ready"
        self.monitor_phase = "waiting_board"
        self.window_handle = None
        self.capture_bounds = None
        self.window_size = None
        self.board_bounds = None
        self.candidate_bounds = None
        self.faceup_board = None
        self.faceup_card_tiles = []
        self.faceup_blue_back_mask = None
        self.tracking_grid_bounds = None
        self.candidate_board = None
        self.shuffle_start_streak = 0
        self.labels = []
        self.unknown_groups = []
        self.labels_ready = False
        self.solution_image = None
        self.solution_base_frame = None
        self.solution_destinations = None
        self.solution_swap_report = ""
        self.solution_frame_count = 0
        self.solution_move_count = 0
        self.solution_is_reliable = False
        self.solution_error_text = ""
        self.review_frames = ()
        self.review_steps = ()
        self.review_round_index = None
        self.review_button.pack_forget()
        self.match_review_button.pack_forget()
        self.start_button.configure(text="Start", state="normal")
        self.start_button.pack(side="left", padx=3)
        self.next_button.pack_forget()
        self.reset_button.pack_forget()
        self.round_label.configure(text="Round 1 - 4 x 3")
        self._set_result_text("")
        self._set_status("Open PS Remote Play, then press Start.")
        self._show_frame(np.zeros((400, 640, 3), dtype=np.uint8))

    def _scaled_board_bounds(
        self, frame: np.ndarray
    ) -> tuple[int, int, int, int] | None:
        if self.board_bounds is None or self.window_size is None:
            return None
        original_width, original_height = self.window_size
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = self.board_bounds
        return (
            int(x1 * width / original_width),
            int(y1 * height / original_height),
            int(x2 * width / original_width),
            int(y2 * height / original_height),
        )

    def _crop_board(self, frame: np.ndarray) -> np.ndarray | None:
        bounds = self._scaled_board_bounds(frame)
        if bounds is None:
            return None
        x1, y1, x2, y2 = bounds
        height, width = frame.shape[:2]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _tracking_grid_bounds(
        self,
        frame: np.ndarray,
        bounds: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, int, int, int] | None:
        if bounds is None:
            bounds = self._scaled_board_bounds(frame)
        if bounds is None:
            return None
        x1, y1, x2, y2 = bounds
        height, width = frame.shape[:2]
        cell_width = (x2 - x1) / self.columns
        cell_height = (y2 - y1) / self.rows
        area_x1 = max(0, x1 - int(cell_width * TRACKING_MARGIN_CELLS))
        area_y1 = max(0, y1 - int(cell_height * TRACKING_MARGIN_CELLS))
        area_x2 = min(width, x2 + int(cell_width * TRACKING_MARGIN_CELLS))
        area_y2 = min(height, y2 + int(cell_height * TRACKING_MARGIN_CELLS))
        if area_x2 <= area_x1 or area_y2 <= area_y1:
            return None

        area_width = area_x2 - area_x1
        area_height = area_y2 - area_y1
        scale = min(1.0, 640 / (x2 - x1))
        resized_width = int(area_width * scale)
        resized_height = int(area_height * scale)
        scale_x = resized_width / area_width
        scale_y = resized_height / area_height
        return (
            round((x1 - area_x1) * scale_x),
            round((y1 - area_y1) * scale_y),
            round((x2 - area_x1) * scale_x),
            round((y2 - area_y1) * scale_y),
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

    @staticmethod
    def _encode_tracking_frame(board: np.ndarray) -> bytes:
        success, encoded = cv2.imencode(
            ".jpg",
            board,
            [cv2.IMWRITE_JPEG_QUALITY, SOURCE_FRAME_JPEG_QUALITY],
        )
        if not success:
            raise ValueError("Could not compress a buffered board frame.")
        return encoded.tobytes()

    def _show_frame(
        self,
        frame: np.ndarray,
        overlay_bounds: tuple[int, int, int, int] | None = None,
        overlay_color: tuple[int, int, int] = (40, 230, 90),
        overlay_label: str | None = None,
        allow_upscale: bool = False,
    ) -> None:
        if frame.size == 0:
            return
        height, width = frame.shape[:2]
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        scale = min(canvas_width / width, canvas_height / height)
        if not allow_upscale:
            scale = min(scale, 1.0)
        shown_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        interpolation = (
            cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        )
        resized = cv2.resize(frame, shown_size, interpolation=interpolation)
        if overlay_bounds is not None:
            scale_x = shown_size[0] / width
            scale_y = shown_size[1] / height
            x1, y1, x2, y2 = overlay_bounds
            scaled_bounds = (
                round(x1 * scale_x),
                round(y1 * scale_y),
                round(x2 * scale_x),
                round(y2 * scale_y),
            )
            thickness = max(1, round(4 * scale_x))
            cv2.rectangle(
                resized, scaled_bounds[:2], scaled_bounds[2:], overlay_color, thickness
            )
            if overlay_label:
                font_scale = max(0.35, 0.9 * scale_x)
                cv2.putText(
                    resized,
                    overlay_label,
                    (scaled_bounds[0], max(20, scaled_bounds[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    overlay_color,
                    max(1, round(2 * scale_x)),
                    cv2.LINE_AA,
                )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        offset_x = (canvas_width - shown_size[0]) // 2
        offset_y = (canvas_height - shown_size[1]) // 2
        self.canvas.create_image(offset_x, offset_y, anchor="nw", image=self.photo)

    def _release_capture_camera(self) -> None:
        capture_stop = self.capture_stop
        capture_stop.set()
        camera = self.camera
        self.camera = None
        if camera is not None:
            camera.release()
        with self.capture_lock:
            self.latest_capture_frame = None
            self.latest_capture_timestamp = None
            self.last_processed_capture_timestamp = None
            self.capture_error = None
            self.capture_grid_bounds = None
            self.last_board_fingerprint = None
            self.pre_shuffle_capture_frames.clear()
            self.active_capture_frames = None
            self.capture_history_overflow = False

    def _close(self) -> None:
        self._release_capture_camera()
        self.closed = True
        self.flow_state = "closed"
        self.root.destroy()
