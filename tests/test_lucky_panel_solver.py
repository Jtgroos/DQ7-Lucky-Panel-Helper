import threading
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import lucky_panel_app
import lucky_panel_solver
from lucky_panel_solver import (
    EXPECTED_SWAPS_PER_ROUND,
    SPECIAL_TEMPLATE_KEYS,
    _hungarian,
    annotate_solution,
    blue_back_mask,
    blue_back_fraction,
    card_presence_fraction,
    cell_name,
    destinations_from_swaps,
    detect_shuffle_swaps,
    grid_centers,
    identify_card_labels,
    infer_shuffle_swaps,
    load_special_templates,
    make_solution_text,
    track_shuffle,
    unpaired_normal_card_labels,
)
from lucky_panel_app import (
    UnknownCardGroup,
    add_card_example,
    add_card_examples,
    canonicalize_card_group_names,
    clear_card_memory_files,
    detect_card_grid,
    load_card_library,
    remove_card_library_entries,
    recognize_unknown_cards,
    rename_card_library,
    save_card_library,
    validate_new_card_names,
)


def make_board(rows: int, columns: int, cell_size: int, face_up: bool) -> np.ndarray:
    frame = np.full(
        (rows * cell_size, columns * cell_size, 3), (35, 45, 55), dtype=np.uint8
    )
    for row in range(rows):
        for column in range(columns):
            x1, y1 = column * cell_size + 5, row * cell_size + 5
            x2, y2 = (column + 1) * cell_size - 5, (row + 1) * cell_size - 5
            color = (220, 220, 220) if face_up else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(
                frame,
                (x1 + 8, y1 + 8),
                (x2 - 8, y2 - 8),
                (25, 30, 40) if face_up else (220, 220, 220),
                3,
            )
            cv2.circle(
                frame,
                ((x1 + x2) // 2, (y1 + y2) // 2),
                max(8, cell_size // 5),
                (25, 30, 40) if face_up else (255, 255, 255),
                3,
            )
            cv2.line(
                frame,
                (x1 + 15, y1 + 15),
                (x2 - 15, y2 - 15),
                (25, 30, 40) if face_up else (255, 255, 255),
                3,
            )
    return frame


def make_art_tile(kind: str) -> np.ndarray:
    image = np.full((120, 120, 3), (235, 235, 235), dtype=np.uint8)
    cv2.rectangle(image, (4, 4), (115, 115), (40, 40, 40), 2)
    if kind == "circles":
        for x in (35, 60, 85):
            cv2.circle(image, (x, 60), 10, (20, 30, 220), 2)
        cv2.line(image, (20, 30), (100, 90), (50, 100, 20), 3)
        cv2.line(image, (20, 90), (100, 30), (50, 100, 20), 3)
    elif kind == "grid":
        for y in range(25, 100, 12):
            cv2.line(image, (20, y), (100, y), (220, 40, 30), 2)
        for x in range(25, 100, 12):
            cv2.line(image, (x, 20), (x, 100), (30, 70, 200), 2)
    elif kind == "star":
        points = np.array(
            [
                [60, 20],
                [70, 48],
                [100, 48],
                [76, 66],
                [85, 96],
                [60, 78],
                [35, 96],
                [44, 66],
                [20, 48],
                [50, 48],
            ],
            dtype=np.int32,
        )
        cv2.polylines(image, [points], True, (20, 180, 220), 4)
    else:
        cv2.rectangle(image, (30, 30), (90, 90), (20, 150, 20), 4)
        cv2.circle(image, (45, 50), 5, (20, 20, 20), -1)
        cv2.circle(image, (75, 50), 5, (20, 20, 20), -1)
        cv2.line(image, (40, 75), (80, 75), (20, 20, 20), 3)
    return image


def make_art_board(kinds: list[str]) -> np.ndarray:
    rows, columns = 2, len(kinds) // 2
    board = np.zeros((rows * 120, columns * 120, 3), dtype=np.uint8)
    for index, kind in enumerate(kinds):
        row, column = divmod(index, columns)
        board[row * 120 : (row + 1) * 120, column * 120 : (column + 1) * 120] = (
            make_art_tile(kind)
        )
    return board


class SolverHelperTests(unittest.TestCase):
    def test_grid_centers_are_row_major(self) -> None:
        centers = grid_centers(2, 3, 300, 200)
        np.testing.assert_allclose(
            centers,
            [
                [50, 50],
                [150, 50],
                [250, 50],
                [50, 150],
                [150, 150],
                [250, 150],
            ],
        )

    def test_hungarian_assignment_uses_each_destination_once(self) -> None:
        costs = np.array(
            [
                [8, 1, 7],
                [6, 9, 2],
                [1, 8, 7],
            ],
            dtype=float,
        )
        assignment = _hungarian(costs)
        self.assertEqual(assignment.tolist(), [1, 2, 0])

    def test_cell_names_use_column_then_row(self) -> None:
        self.assertEqual(cell_name(0, 4, 6), "A1")
        self.assertEqual(cell_name(11, 4, 6), "F2")
        self.assertEqual(cell_name(23, 4, 6), "F4")

    def test_blue_back_detector_checks_the_majority_of_cells(self) -> None:
        frame = np.full((300, 400, 3), 255, dtype=np.uint8)
        for row in range(3):
            for column in range(4):
                frame[
                    row * 100 + 10 : row * 100 + 90,
                    column * 100 + 10 : column * 100 + 90,
                ] = (255, 0, 0)
        self.assertEqual(blue_back_fraction(frame, 3, 4), 1.0)
        frame[:100, :100] = 255
        self.assertLess(blue_back_fraction(frame, 3, 4), 1.0)

    def test_solution_text_highlights_special_card_priorities(self) -> None:
        labels = [
            "Sword",
            "Sword",
            "Reshuffle Demon",
            "Gold Star",
            "Silver\nSlime",
        ]
        destinations = (0, 1, 2, 3, 4)
        text = make_solution_text(labels, destinations, 1, 5)
        lines = text.splitlines()
        self.assertEqual(lines[0], "RECOMMENDED FLIP ORDER")
        self.assertEqual(lines[1], "PRIO 0 - Silver Slime: E1 (flip first)")
        self.assertEqual(
            lines[2],
            "PRIO 1 - Gold Star: D1 (extra turn after a mistake)",
        )
        self.assertEqual(lines[3], "THEN MATCHING PAIRS:")
        self.assertEqual(lines[4], "1. Sword: A1 <-> B1")
        self.assertEqual(lines[5], "AVOID - Reshuffle Demon: C1")

    def test_solution_text_splits_repeated_item_types_into_pair_moves(self) -> None:
        text = make_solution_text(
            ["Potion", "Potion", "Potion", "Potion"],
            (0, 1, 2, 3),
            1,
            4,
        )

        self.assertIn("1. Potion: A1 <-> B1", text)
        self.assertIn("2. Potion: C1 <-> D1", text)

    def test_artwork_recognition_groups_duplicates_and_calibrated_specials(self) -> None:
        board = make_art_board(
            ["circles", "circles", "grid", "grid", "star", "demon"]
        )
        labels = identify_card_labels(board, 2, 3)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

        labels = identify_card_labels(
            board, 2, 3, {"Gold Star": make_art_tile("star")}
        )
        self.assertEqual(labels[4], "Gold Star")

    def test_artwork_match_rejects_ambiguous_distinct_labels(self) -> None:
        self.assertEqual(
            lucky_panel_solver._confident_card_match(
                [0.62, 0.57, 0.60],
                ["Star", "L2 Specs", "Star"],
            ),
            (None, 0.62),
        )
        self.assertEqual(
            lucky_panel_solver._confident_card_match(
                [0.72, 0.40, 0.69],
                ["Star", "L2 Specs", "Star"],
            ),
            ("Star", 0.72),
        )

    def test_card_preview_shows_full_source_centered_in_viewport(self) -> None:
        source = np.full((160, 320, 3), (0, 0, 255), dtype=np.uint8)

        preview = np.asarray(lucky_panel_app._card_preview_image(source))

        self.assertEqual(preview.shape, (128, 160, 3))
        red_pixels = np.all(preview == (255, 0, 0), axis=2)
        ys, xs = np.where(red_pixels)
        self.assertEqual((xs.min(), ys.min()), (8, 28))
        self.assertEqual((xs.max(), ys.max()), (151, 99))

    def test_card_similarity_ignores_outer_frame_and_uses_inner_color(self) -> None:
        first = np.full((120, 120, 3), (20, 130, 220), dtype=np.uint8)
        color_variant = np.full((120, 120, 3), (210, 100, 25), dtype=np.uint8)
        for image in (first, color_variant):
            cv2.circle(image, (60, 55), 24, (235, 235, 235), -1)
            cv2.line(image, (35, 75), (85, 35), (15, 15, 15), 5)

        outer_frame_variant = first.copy()
        outer_frame_variant[:8, :] = (255, 0, 255)
        outer_frame_variant[-8:, :] = (255, 0, 255)
        outer_frame_variant[:, :8] = (255, 0, 255)
        outer_frame_variant[:, -8:] = (255, 0, 255)

        same_inner_score = lucky_panel_solver.card_image_similarity_score(
            first, outer_frame_variant
        )
        different_inner_color_score = lucky_panel_solver.card_image_similarity_score(
            first, color_variant
        )

        self.assertAlmostEqual(same_inner_score, 1.0, places=6)
        self.assertLess(different_inner_color_score, same_inner_score)

    def test_recognition_prepares_image_features_once_per_card_image(self) -> None:
        tiles = [
            make_art_tile(kind)
            for kind in ("star", "circles", "grid", "star", "circles", "grid")
        ]
        descriptors = np.ones((2, 128), dtype=np.float32)

        with patch(
            "lucky_panel_app._card_descriptors",
            return_value=descriptors,
        ), patch(
            "lucky_panel_app._card_match_score",
            return_value=0.0,
        ), patch(
            "lucky_panel_app._card_image_similarity_features",
            wraps=lucky_panel_solver._card_image_similarity_features,
        ) as prepare_features:
            recognize_unknown_cards(
                np.zeros((240, 360, 3), dtype=np.uint8),
                2,
                3,
                {
                    "Star": [make_art_tile("star")],
                    "GStaff": [make_art_tile("circles")],
                },
                card_tiles=tiles,
            )

        self.assertEqual(prepare_features.call_count, len(tiles) + 2)

    def test_card_content_crop_excludes_outer_feature_band(self) -> None:
        image = np.full((100, 100, 3), (100, 100, 100), dtype=np.uint8)
        image[10:12, :, :] = (255, 0, 255)

        content = lucky_panel_solver.card_content_region(image)

        self.assertEqual(content.shape[:2], (76, 76))
        self.assertFalse(np.any(np.all(content == (255, 0, 255), axis=2)))

    def test_add_card_example_reuses_existing_name_and_copies_image(self) -> None:
        original = make_art_tile("star")
        additional = make_art_tile("circles")
        library = {"Star": [original]}

        saved_name = add_card_example(library, " star ", additional)

        self.assertEqual(saved_name, "Star")
        self.assertEqual(len(library), 1)
        self.assertEqual(len(library["Star"]), 2)
        self.assertIsNot(library["Star"][1], additional)
        np.testing.assert_array_equal(library["Star"][1], additional)

    def test_add_card_example_rejects_empty_name_and_tiny_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "Enter a name"):
            add_card_example({}, "  ", make_art_tile("star"))
        with self.assertRaisesRegex(ValueError, "at least 32 pixels"):
            add_card_example(
                {}, "Star", np.zeros((24, 24, 3), dtype=np.uint8)
            )

    def test_bulk_card_examples_use_names_and_leave_original_unchanged(self) -> None:
        original_image = make_art_tile("star")
        additional_image = make_art_tile("circles")
        library = {"Star": [original_image]}

        updated = add_card_examples(
            library,
            [(" star ", additional_image), ("New Item", make_art_tile("grid"))],
        )

        self.assertEqual(list(library), ["Star"])
        self.assertEqual(len(library["Star"]), 1)
        self.assertEqual(len(updated["Star"]), 2)
        self.assertEqual(len(updated["New Item"]), 1)

    def test_bulk_card_examples_are_all_or_nothing_on_invalid_image(self) -> None:
        library = {"Star": [make_art_tile("star")]}

        with self.assertRaisesRegex(ValueError, "Enter a name"):
            add_card_examples(
                library,
                [("New Item", make_art_tile("grid")), ("  ", make_art_tile("star"))],
            )

        self.assertEqual(list(library), ["Star"])

    def test_clear_card_memory_removes_only_the_requested_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            card_library = Path(directory) / "card_library.npz"
            special_templates = Path(directory) / "special_templates.npz"
            unrelated = Path(directory) / "keep.txt"
            for path in (card_library, special_templates, unrelated):
                path.write_bytes(b"data")

            clear_card_memory_files((card_library, special_templates))

            self.assertFalse(card_library.exists())
            self.assertFalse(special_templates.exists())
            self.assertTrue(unrelated.exists())

    def test_recognized_cards_retain_match_explanations(self) -> None:
        image = make_art_tile("star")
        diagnostics = {}

        labels, groups = recognize_unknown_cards(
            image,
            1,
            1,
            {"Star": [image]},
            diagnostics=diagnostics,
        )

        self.assertEqual(labels, ["Star"])
        self.assertEqual(groups, [])
        self.assertEqual(diagnostics[0].matched_label, "Star")
        self.assertIn("combined score", diagnostics[0].reason)
        self.assertEqual(diagnostics[0].candidates[0].label, "Star")

    def test_card_crop_removes_off_center_cell_background(self) -> None:
        image = np.full((160, 160, 3), (35, 65, 125), dtype=np.uint8)
        cv2.rectangle(image, (35, 15), (154, 144), (225, 225, 225), -1)

        cropped = lucky_panel_solver.crop_card_region(image)

        self.assertEqual(cropped.shape[:2], (130, 120))
        np.testing.assert_array_equal(cropped[10, 10], (225, 225, 225))

    def test_card_crop_preserves_artwork_that_fills_one_axis(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[10:90, 1:99] = (220, 220, 220)

        cropped = lucky_panel_solver.crop_card_region(image)

        self.assertEqual(cropped.shape, image.shape)
        np.testing.assert_array_equal(cropped, image)

    def test_unknown_card_samples_store_the_detected_card_not_cell_background(
        self,
    ) -> None:
        card_with_background = np.full(
            (160, 160, 3), (35, 65, 125), dtype=np.uint8
        )
        cv2.rectangle(
            card_with_background, (35, 15), (154, 144), (225, 225, 225), -1
        )
        board = np.zeros_like(card_with_background)

        _labels, groups = recognize_unknown_cards(
            board,
            1,
            1,
            {},
            card_tiles=[card_with_background],
        )

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].image.shape[:2], (130, 120))

    def test_swap_inference_requires_stable_reciprocal_changes(self) -> None:
        initial = ["A", "B", "A", "B"]
        observations = [
            ("A", "B", "A", "B"),
            ("A", "A", "B", "B"),
            ("A", "A", "B", "B"),
            ("A", "B", "A", "B"),
            ("A", "A", "B", "B"),
            ("A", "A", "B", "B"),
            ("A", "A", "B", "B"),
            ("B", "A", "B", "A"),
            ("B", "A", "B", "A"),
            ("B", "A", "B", "A"),
        ]

        moves = infer_shuffle_swaps(observations, initial, 2, 2)

        self.assertEqual(moves, ((1, 2), (0, 3)))
        self.assertEqual(destinations_from_swaps(4, moves), (3, 2, 1, 0))

    def test_swap_inference_preserves_five_sequential_level_three_moves(self) -> None:
        initial = [f"Card {index}" for index in range(20)]
        state = initial.copy()
        expected = ((0, 1), (3, 8), (0, 8), (9, 15), (16, 19))
        observations = []
        for first, second in expected:
            state[first], state[second] = state[second], state[first]
            observations.extend([tuple(state)] * 3)

        moves = infer_shuffle_swaps(
            observations,
            initial,
            4,
            5,
            round_index=3,
        )

        self.assertEqual(moves, expected)

    def test_round_swap_counts_match_game_rounds(self) -> None:
        self.assertEqual(EXPECTED_SWAPS_PER_ROUND, (2, 3, 5, 7))

    def test_solution_marks_unpaired_normal_card_as_last_resort(self) -> None:
        labels = ["Red Ring", "Potion", "Potion", "Gold Star"]
        text = make_solution_text(labels, (0, 1, 2, 3), 1, 4)

        self.assertIn("1. Potion: B1 <-> C1", text)
        self.assertIn(
            "LAST: Red Ring: A1 (unpaired; save for last)",
            text,
        )
        self.assertEqual(
            unpaired_normal_card_labels(labels),
            {"red ring": "Red Ring"},
        )

    def test_unpaired_normal_card_annotation_is_red(self) -> None:
        image = np.zeros((100, 400, 3), dtype=np.uint8)
        labels = ["Red Ring", "Potion", "Potion", "Gold Star"]
        original_put_text = cv2.putText

        with patch(
            "lucky_panel_solver.cv2.putText", wraps=original_put_text
        ) as put_text:
            annotate_solution(image, labels, (0, 1, 2, 3), 1, 4)

        colors = [call.args[5] for call in put_text.call_args_list]
        self.assertIn((0, 0, 255), colors)

    def test_solution_labels_wrap_to_fit_inside_each_tile(self) -> None:
        rows, columns = 4, 5
        image = np.zeros((400, 500, 3), dtype=np.uint8)
        labels = ["A very long custom card name"] * (rows * columns)
        destinations = tuple(range(rows * columns))
        original_put_text = cv2.putText

        with patch(
            "lucky_panel_solver.cv2.putText", wraps=original_put_text
        ) as put_text:
            annotate_solution(image, labels, destinations, rows, columns)

        for call in put_text.call_args_list:
            text = call.args[1]
            font, scale, thickness = call.args[3], call.args[4], call.args[6]
            rendered_width = cv2.getTextSize(text, font, scale, thickness)[0][0]
            self.assertLessEqual(rendered_width, 500 // columns - 14)

    def test_visual_swap_detector_matches_card_artwork(self) -> None:
        initial_kinds = ["circles", "grid", "star", "demon", "circles", "grid"]
        initial_board = make_art_board(initial_kinds)
        labels = identify_card_labels(initial_board, 2, 3)
        swapped_kinds = initial_kinds.copy()
        swapped_kinds[1], swapped_kinds[2] = swapped_kinds[2], swapped_kinds[1]
        swapped_board = make_art_board(swapped_kinds)
        review_steps = []

        with patch(
            "lucky_panel_solver._card_descriptors",
            wraps=lucky_panel_solver._card_descriptors,
        ) as descriptor_calls:
            moves = detect_shuffle_swaps(
                [initial_board] + [swapped_board.copy() for _ in range(3)],
                2,
                3,
                initial_labels=labels,
                review_steps=review_steps,
            )

        self.assertEqual(moves, ((1, 2),))
        self.assertEqual(descriptor_calls.call_count, len(initial_kinds))
        self.assertEqual(len(review_steps), 4)
        self.assertEqual(
            review_steps[1].decision.pending_confirmations,
            ((1, 2, 1),),
        )
        self.assertEqual(
            review_steps[2].decision.pending_confirmations,
            ((1, 2, 2),),
        )
        self.assertEqual(review_steps[-1].decision.confirmed_swaps, ((1, 2),))

    def test_compressed_capture_frames_still_reveal_card_swaps(self) -> None:
        initial_kinds = ["circles", "grid", "star", "demon", "circles", "grid"]
        initial_board = make_art_board(initial_kinds)
        labels = identify_card_labels(initial_board, 2, 3)
        swapped_kinds = initial_kinds.copy()
        swapped_kinds[1], swapped_kinds[2] = swapped_kinds[2], swapped_kinds[1]
        swapped_board = make_art_board(swapped_kinds)
        encoded_frames = [
            lucky_panel_app.LuckyPanelLiveApp._encode_tracking_frame(frame)
            for frame in [swapped_board.copy() for _ in range(3)]
        ]

        moves = detect_shuffle_swaps(
            [initial_board, *encoded_frames], 2, 3, initial_labels=labels
        )

        self.assertEqual(moves, ((1, 2),))

    def test_app_maps_confirmed_swaps_without_motion_tracking(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.closed = False
        captured = []
        app.root = type("Root", (), {"after": lambda *args: args[-1]()})()
        app._finish_round = lambda *args: captured.append(args)
        frames = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(3)]
        labels = [f"Pair {index}" for index in range(12)]
        labels[1] = "Silver Slime"
        labels[5] = "Gold Star"

        with patch(
            "lucky_panel_app.detect_shuffle_swaps",
            return_value=((1, 10), (5, 6)),
        ):
            app._analyze_round(
                frames,
                labels,
                3,
                4,
                (0, 0, 20, 20),
                0,
            )

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0], (0, 10, 2, 3, 4, 6, 5, 7, 8, 9, 1, 11))
        np.testing.assert_array_equal(captured[0][1], frames[-1])
        self.assertIsNone(captured[0][2])
        self.assertEqual(captured[0][8], ((1, 10), (5, 6)))
        self.assertIn("B1 <-> C3", captured[0][9])
        self.assertIn("B2 <-> C2", captured[0][9])

    def test_incomplete_round_keeps_partial_map_and_error_report(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.closed = False
        captured = []
        app.root = type("Root", (), {"after": lambda *args: args[-1]()})()
        app._finish_round = lambda *args: captured.append(args)
        frames = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(3)]
        labels = [f"Pair {index}" for index in range(12)]

        with patch(
            "lucky_panel_app.detect_shuffle_swaps",
            return_value=((1, 10),),
        ):
            app._analyze_round(
                frames,
                labels,
                3,
                4,
                (0, 0, 20, 20),
                1,
            )

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0], destinations_from_swaps(12, ((1, 10),)))
        np.testing.assert_array_equal(captured[0][1], frames[-1])
        self.assertIn("Only 1 of 3 expected card swaps", captured[0][2])
        self.assertIn("B1 <-> C3", captured[0][9])

    def test_force_next_round_advances_after_a_round_error(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.flow_state = "error"
        app.round_index = 1
        started = []
        app._start_round = lambda: started.append(app.round_index)

        app._force_next_round()

        self.assertEqual(app.round_index, 2)
        self.assertEqual(started, [2])

    def test_force_next_round_advances_from_ready_after_reset(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.flow_state = "ready"
        app.round_index = 0
        started = []
        app._start_round = lambda: started.append(app.round_index)

        app._force_next_round()

        self.assertEqual(app.round_index, 1)
        self.assertEqual(started, [1])

    def test_incomplete_round_shows_partial_board_and_force_next(self) -> None:
        class FakeWidget:
            def __init__(self) -> None:
                self.packed = False

            def pack(self, **_kwargs) -> None:
                self.packed = True

            def pack_forget(self) -> None:
                self.packed = False

            def configure(self, **_kwargs) -> None:
                pass

        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 1
        app.flow_state = "solving"
        app.start_button = FakeWidget()
        app.next_button = FakeWidget()
        app.force_next_button = FakeWidget()
        app.force_next_button.pack()
        app.review_button = FakeWidget()
        app.match_review_button = FakeWidget()
        app.reset_button = FakeWidget()
        app.review_steps = ()
        app.review_frames = ()
        app.result_text = ""
        app._set_result_text = lambda text: setattr(app, "result_text", text)
        shown_frames = []
        app._show_frame = lambda frame, **_kwargs: shown_frames.append(frame)
        app._set_status = lambda _text: None
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        labels = [f"Card {index}" for index in range(12)]

        app._finish_round(
            destinations_from_swaps(12, ((1, 10),)),
            frame,
            "Only 1 of 3 expected card swaps were confirmed.",
            labels,
            3,
            4,
            1,
            100,
            ((1, 10),),
            "Confirmed swaps (in order):\nB1 <-> C3",
        )

        self.assertTrue(app.result_text.startswith("NO RELIABLE SOLUTION"))
        self.assertIn("B1 <-> C3", app.result_text)
        self.assertIn("partial and may be incorrect", app.result_text)
        self.assertEqual(shown_frames[0].shape, frame.shape)
        self.assertEqual(app.flow_state, "error")
        self.assertTrue(app.force_next_button.packed)

    def test_live_grid_detector_finds_only_the_requested_grid(self) -> None:
        for rows, columns in ((3, 4), (4, 4), (4, 5), (4, 6)):
            frame = np.full((900, 1400, 3), (40, 40, 40), dtype=np.uint8)
            for row in range(rows):
                for column in range(columns):
                    x, y = 100 + column * 200, 80 + row * 125
                    cv2.rectangle(
                        frame, (x, y), (x + 140, y + 100), (235, 235, 235), -1
                    )

            bounds = detect_card_grid(frame, rows, columns)
            self.assertIsNotNone(bounds, f"Could not detect {columns}x{rows}")
            self.assertEqual(bounds, (100, 80, 100 + (columns - 1) * 200 + 141,
                                      80 + (rows - 1) * 125 + 101))
            self.assertEqual(
                lucky_panel_app.detect_card_boxes(frame, rows, columns),
                [
                    (100 + column * 200, 80 + row * 125, 141, 101)
                    for row in range(rows)
                    for column in range(columns)
                ],
            )
            self.assertIsNone(detect_card_grid(frame, rows + 1, columns))

    def test_grid_stability_tolerates_one_pixel_detection_jitter(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 0
        app.candidate_bounds = None
        app.candidate_board = None
        app.candidate_stable_frames = 0
        app._set_status = lambda _text: None
        frame = np.zeros((320, 420, 3), dtype=np.uint8)
        detected_bounds = [
            (10, 10, 390, 290),
            (10, 10, 390, 291),
            (10, 10, 390, 290),
            (10, 10, 390, 291),
            (10, 10, 390, 290),
            (10, 10, 390, 291),
        ]

        with (
            patch.object(
                lucky_panel_app,
                "detect_card_grid",
                side_effect=detected_bounds,
            ),
            patch.object(lucky_panel_app, "card_presence_fraction", return_value=1.0),
            patch.object(lucky_panel_app, "blue_back_fraction", return_value=0.0),
            patch.object(lucky_panel_app, "GRID_STABLE_FRAMES", 99),
        ):
            for _ in detected_bounds:
                app._look_for_board(frame)

        self.assertEqual(app.candidate_stable_frames, 6)
        self.assertEqual(app.candidate_board.shape[:2], (240, 320))

    def test_large_window_grid_detection_maps_bounds_back_to_capture_pixels(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 0
        app.candidate_bounds = None
        app.candidate_board = None
        app.candidate_stable_frames = 0
        app._set_status = lambda _text: None
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with (
            patch.object(
                lucky_panel_app,
                "detect_card_grid",
                return_value=(100, 50, 400, 250),
            ) as detect,
            patch.object(lucky_panel_app, "card_presence_fraction", return_value=1.0),
            patch.object(lucky_panel_app, "blue_back_fraction", return_value=0.0),
            patch.object(lucky_panel_app, "GRID_STABLE_FRAMES", 99),
        ):
            app._look_for_board(frame)

        self.assertEqual(detect.call_args.args[0].shape[:2], (900, 1600))
        self.assertEqual(app.candidate_bounds, (120, 60, 480, 300))

    def test_capture_worker_publishes_timestamped_frames(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.capture_stop = threading.Event()
        app.capture_lock = threading.Lock()
        app.latest_capture_frame = None
        app.latest_capture_timestamp = None
        app.capture_error = None
        app.source_fps_started = time.perf_counter()
        app.source_fps_count = 0
        app.source_fps_value = 0.0
        app.capture_grid_bounds = None
        app.last_board_fingerprint = None
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = None
        app.capture_history_overflow = False

        class FakeCamera:
            def __init__(self) -> None:
                self.frames = [
                    (np.zeros((2, 2, 3), dtype=np.uint8), 1.0),
                    (np.ones((2, 2, 3), dtype=np.uint8), 2.0),
                ]

            def get_latest_frame(
                self, copy: bool = True, with_timestamp: bool = False
            ):
                if self.frames:
                    result = self.frames.pop(0)
                    if result[1] == 2.0:
                        time.sleep(1 / lucky_panel_app.PREVIEW_CAPTURE_FPS)
                    return result
                app.capture_stop.set()
                return None

        worker = threading.Thread(
            target=app._capture_worker,
            args=(FakeCamera(), app.capture_stop),
        )
        worker.start()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(app.latest_capture_timestamp, 2.0)
        np.testing.assert_array_equal(
            app.latest_capture_frame, np.ones((2, 2, 3), dtype=np.uint8)
        )
        self.assertIsNone(app.capture_error)

    def test_capture_worker_ignores_duplicate_source_timestamps(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.capture_stop = threading.Event()
        app.capture_lock = threading.Lock()
        app.latest_capture_frame = None
        app.latest_capture_timestamp = None
        app.capture_error = None
        app.source_fps_started = time.perf_counter()
        app.source_fps_count = 0
        app.source_fps_value = 0.0
        app.capture_grid_bounds = None
        app.last_board_fingerprint = None
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = None
        app.capture_history_overflow = False

        class FakeCamera:
            def __init__(self) -> None:
                self.calls = 0

            def get_latest_frame(
                self, copy: bool = True, with_timestamp: bool = False
            ):
                self.calls += 1
                if self.calls == 3:
                    app.capture_stop.set()
                frame = np.full((2, 2, 3), self.calls, dtype=np.uint8)
                return frame, 1.0 if with_timestamp else None

        camera = FakeCamera()
        worker = threading.Thread(
            target=app._capture_worker,
            args=(camera, app.capture_stop),
        )
        worker.start()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(camera.calls, 3)
        np.testing.assert_array_equal(
            app.latest_capture_frame, np.ones((2, 2, 3), dtype=np.uint8)
        )

    def test_capture_worker_buffers_every_source_frame_at_board_scale(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.capture_stop = threading.Event()
        app.capture_lock = threading.Lock()
        app.latest_capture_frame = None
        app.latest_capture_timestamp = None
        app.capture_error = None
        app.source_fps_started = time.perf_counter()
        app.source_fps_count = 0
        app.source_fps_value = 0.0
        app.capture_grid_bounds = (1, 1, 5, 5)
        app.last_board_fingerprint = None
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = None
        app.capture_history_overflow = False

        class FakeCamera:
            def __init__(self) -> None:
                self.frames = [
                    (np.full((6, 6, 3), value, dtype=np.uint8), float(value))
                    for value in (1, 2, 3)
                ]

            def get_latest_frame(
                self, copy: bool = True, with_timestamp: bool = False
            ):
                if self.frames:
                    return self.frames.pop(0)
                app.capture_stop.set()
                return None

        worker = threading.Thread(
            target=app._capture_worker,
            args=(FakeCamera(), app.capture_stop),
        )
        worker.start()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(
            [timestamp for timestamp, _ in app.pre_shuffle_capture_frames],
            [1.0, 2.0, 3.0],
        )
        for value, (_, frame) in enumerate(app.pre_shuffle_capture_frames, start=1):
            decoded = cv2.imdecode(
                np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            np.testing.assert_array_equal(
                decoded, np.full((4, 4, 3), value, dtype=np.uint8)
            )
        self.assertIsNone(app.capture_error)

    def test_capture_worker_appends_each_shuffle_frame_to_active_buffer(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.capture_stop = threading.Event()
        app.capture_lock = threading.Lock()
        app.latest_capture_frame = None
        app.latest_capture_timestamp = None
        app.capture_error = None
        app.source_fps_started = time.perf_counter()
        app.source_fps_count = 0
        app.source_fps_value = 0.0
        app.capture_grid_bounds = (1, 1, 5, 5)
        app.last_board_fingerprint = None
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = []
        app.capture_history_overflow = False

        class FakeCamera:
            def __init__(self) -> None:
                self.frames = [
                    (np.full((6, 6, 3), value, dtype=np.uint8), float(value))
                    for value in (1, 2, 3)
                ]

            def get_latest_frame(
                self, copy: bool = True, with_timestamp: bool = False
            ):
                if self.frames:
                    return self.frames.pop(0)
                app.capture_stop.set()
                return None

        worker = threading.Thread(
            target=app._capture_worker,
            args=(FakeCamera(), app.capture_stop),
        )
        worker.start()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(
            [timestamp for timestamp, _ in app.active_capture_frames],
            [1.0, 2.0, 3.0],
        )
        self.assertFalse(app.capture_history_overflow)

    def test_capture_worker_skips_unchanged_board_images(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.capture_stop = threading.Event()
        app.capture_lock = threading.Lock()
        app.latest_capture_frame = None
        app.latest_capture_timestamp = None
        app.capture_error = None
        app.source_fps_started = time.perf_counter()
        app.source_fps_count = 0
        app.source_fps_value = 0.0
        app.capture_grid_bounds = (1, 1, 5, 5)
        app.last_board_fingerprint = None
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = []
        app.capture_history_overflow = False

        class FakeCamera:
            def __init__(self) -> None:
                self.frames = [
                    (
                        np.full((6, 6, 3), value, dtype=np.uint8),
                        float(index),
                    )
                    for index, value in enumerate((1, 1, 2), start=1)
                ]

            def get_latest_frame(
                self, copy: bool = True, with_timestamp: bool = False
            ):
                if self.frames:
                    return self.frames.pop(0)
                app.capture_stop.set()
                return None

        worker = threading.Thread(
            target=app._capture_worker,
            args=(FakeCamera(), app.capture_stop),
        )
        worker.start()
        worker.join(timeout=1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(
            [timestamp for timestamp, _ in app.active_capture_frames],
            [1.0, 3.0],
        )

    def test_tracking_grid_bounds_keep_shuffle_margin_without_copying_frame(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 0
        app.board_bounds = (200, 120, 600, 420)
        app.window_size = (800, 600)
        frame = np.zeros((600, 800, 3), dtype=np.uint8)

        bounds = app._tracking_grid_bounds(frame)

        self.assertEqual(bounds, (60, 60, 460, 360))

    def test_shuffle_capture_uses_recent_high_rate_source_frames(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 0
        app.monitor_phase = "armed"
        app.faceup_board = make_board(3, 4, 100, True)
        app.faceup_blue_back_mask = blue_back_mask(app.faceup_board, 3, 4)
        app.tracking_grid_bounds = (0, 0, 400, 300)
        app.capture_lock = threading.Lock()
        app.pre_shuffle_capture_frames = deque(
            [
                (float(index), np.full((300, 400, 3), index, dtype=np.uint8))
                for index in range(3)
            ],
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES,
        )
        app.active_capture_frames = None
        app.capture_history_overflow = False
        app.previous_board = app.faceup_board.copy()
        app.shuffle_stable_frames = 0
        app.shuffle_start_streak = 0
        app.capture_ticks = 0
        app.labels_ready = False
        app._set_status = lambda _text: None

        app._monitor_board(
            app.faceup_board,
            app.tracking_grid_bounds,
        )
        first_back = make_board(3, 4, 100, False)
        app._monitor_board(
            first_back,
            app.tracking_grid_bounds,
        )
        app._monitor_board(
            first_back,
            app.tracking_grid_bounds,
        )

        self.assertEqual(app.capture_ticks, 1)
        self.assertEqual(app.monitor_phase, "capturing")
        self.assertEqual(
            [timestamp for timestamp, _ in app.active_capture_frames],
            [0.0, 1.0, 2.0],
        )

    def test_faceup_blue_artwork_does_not_start_shuffle_capture(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.round_index = 0
        app.monitor_phase = "armed"
        app.faceup_board = make_board(3, 4, 100, True)
        app.faceup_blue_back_mask = (True,) + (False,) * 11
        app.tracking_grid_bounds = (0, 0, 400, 300)
        app.capture_lock = threading.Lock()
        app.pre_shuffle_capture_frames = deque(
            maxlen=lucky_panel_app.PRE_SHUFFLE_SOURCE_FRAMES
        )
        app.active_capture_frames = None
        app.capture_history_overflow = False
        app.shuffle_start_streak = 0
        app.previous_board = app.faceup_board.copy()
        app.shuffle_stable_frames = 0
        app.capture_ticks = 0
        app.labels_ready = False
        app._set_status = lambda _text: None
        one_new_blue_card = (True, True) + (False,) * 10

        with patch(
            "lucky_panel_app.blue_back_mask",
            return_value=one_new_blue_card,
        ):
            for _ in range(5):
                app._monitor_board(
                    app.faceup_board,
                    app.tracking_grid_bounds,
                )

        self.assertEqual(app.monitor_phase, "armed")
        self.assertEqual(app.shuffle_start_streak, 0)
        self.assertIsNone(app.active_capture_frames)

    def test_live_recognition_prompts_only_for_unknown_artwork(self) -> None:
        board = make_art_board(
            ["circles", "circles", "grid", "grid", "star", "demon"]
        )
        diagnostics = {}
        labels, unknown_groups = recognize_unknown_cards(
            board,
            2,
            3,
            {"Known circles": [make_art_tile("circles")]},
            diagnostics=diagnostics,
        )

        self.assertEqual(labels[:2], ["Known circles", "Known circles"])
        self.assertEqual(
            [group.indices for group in unknown_groups],
            [(2, 3), (4,), (5,)],
        )
        self.assertIn(2, diagnostics)
        self.assertEqual(diagnostics[2].candidates[0].label, "Known circles")
        self.assertIn("below the 0.42 acceptance threshold", diagnostics[2].reason)

    def test_strong_whole_image_match_resolves_close_local_feature_scores(self) -> None:
        board = make_art_tile("star")
        star_template = board.copy()
        staff_template = make_art_tile("circles")
        board[0, 0, 0] = 3
        star_template[0, 0, 0] = 1
        staff_template[0, 0, 0] = 2

        def fake_descriptors(image: np.ndarray) -> np.ndarray:
            return np.asarray([[image[0, 0, 0]]], dtype=np.float32)

        def fake_local_match(
            _first: np.ndarray, second: np.ndarray
        ) -> float:
            return {1: 0.494, 2: 0.474}[int(second[0, 0])]

        with patch(
            "lucky_panel_app._card_descriptors",
            side_effect=fake_descriptors,
        ), patch(
            "lucky_panel_app._card_match_score",
            side_effect=fake_local_match,
        ):
            labels, unknown_groups = recognize_unknown_cards(
                board,
                1,
                1,
                {"Star": [star_template], "GStaff": [staff_template]},
            )

        self.assertEqual(labels, ["Star"])
        self.assertEqual(unknown_groups, [])

    def test_clear_star_features_break_ambiguous_mislabeled_image_tie(self) -> None:
        board = make_art_tile("star")
        mislabeled_template = make_art_tile("circles")
        star_template = make_art_tile("star")
        board[0, 0, 0] = 3
        mislabeled_template[0, 0, 0] = 1
        star_template[0, 0, 0] = 2

        def fake_descriptors(image: np.ndarray) -> np.ndarray:
            return np.asarray([[image[0, 0, 0]]], dtype=np.float32)

        with patch(
            "lucky_panel_app._card_descriptors",
            side_effect=fake_descriptors,
        ), patch(
            "lucky_panel_app._card_match_score",
            side_effect=lambda _first, second: {1: 0.549, 2: 0.646}[
                int(second[0, 0])
            ],
        ), patch(
            "lucky_panel_app.card_image_similarity_score",
            side_effect=lambda _first, second: {1: 0.970, 2: 0.618}[
                int(second[0, 0, 0])
            ],
        ):
            labels, unknown_groups = recognize_unknown_cards(
                board,
                1,
                1,
                {"L2-Specs": [mislabeled_template], "Star": [star_template]},
            )

        self.assertEqual(labels, ["Star"])
        self.assertEqual(unknown_groups, [])

    def test_name_input_notification_reports_unavailable_toast(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        statuses: list[str] = []
        app._set_status = statuses.append

        with patch("lucky_panel_app.show_name_input_notification") as show_notification:
            app._notify_name_input()
        show_notification.assert_called_once_with()

        with patch(
            "lucky_panel_app.show_name_input_notification",
            side_effect=OSError("toast service unavailable"),
        ):
            app._notify_name_input()
        self.assertIn("toast service unavailable", statuses[-1])

    def test_live_card_library_round_trips_locally(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card_library.npz"
            sample = make_art_tile("star")
            save_card_library({"Gold Star": [sample]}, path)
            library = load_card_library(path)

        self.assertEqual(list(library), ["Gold Star"])
        self.assertEqual(library["Gold Star"][0].shape, (128, 128, 3))

    def test_saved_card_entries_can_be_removed(self) -> None:
        library = {
            "Star": [make_art_tile("star")],
            "Star-1": [make_art_tile("star")],
        }

        updated = remove_card_library_entries(library, {"Star-1"})

        self.assertEqual(list(updated), ["Star"])
        self.assertIn("Star-1", library)
        with self.assertRaisesRegex(ValueError, "missing card entries"):
            remove_card_library_entries(library, {"not saved"})

    def test_saving_an_empty_library_clears_previous_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card_library.npz"
            save_card_library({"Potion": [make_art_tile("circles")]}, path)

            save_card_library({}, path)

            self.assertEqual(load_card_library(path), {})

    def test_new_card_names_reject_existing_and_batch_duplicates(self) -> None:
        self.assertEqual(
            validate_new_card_names(["  Potion   ", "Gold Star"], ["Existing"]),
            ["Potion", "Gold Star"],
        )
        with self.assertRaisesRegex(ValueError, "already used"):
            validate_new_card_names(["potion"], ["Potion"])
        with self.assertRaisesRegex(ValueError, "already used"):
            validate_new_card_names(["Potion", " potion "], [])

    def test_saved_card_names_can_be_renamed_without_duplicates(self) -> None:
        library = {
            "Old Potion": [make_art_tile("circles")],
            "Gold Star": [make_art_tile("star")],
        }

        renamed = rename_card_library(library, {"Old Potion": "New Potion"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card_library.npz"
            save_card_library(renamed, path)
            saved_library = load_card_library(path)

        self.assertEqual(list(renamed), ["New Potion", "Gold Star"])
        self.assertIs(renamed["New Potion"], library["Old Potion"])
        self.assertEqual(list(saved_library), ["New Potion", "Gold Star"])
        with self.assertRaisesRegex(ValueError, "already used"):
            rename_card_library(library, {"Old Potion": "gold star"})

    def test_unknown_card_names_canonicalize_without_saving_samples(self) -> None:
        library = {"Star": [make_art_tile("star")]}
        groups = [UnknownCardGroup((0,), make_art_tile("star"))]

        names = canonicalize_card_group_names(
            list(library),
            [" star "],
            groups,
        )

        self.assertEqual(names, ["Star"])
        self.assertEqual(len(library["Star"]), 1)

    def test_multiple_unknown_groups_can_reuse_one_name_without_saving(self) -> None:
        library = {"Star": [make_art_tile("star")]}
        groups = [
            UnknownCardGroup((0,), make_art_tile("star")),
            UnknownCardGroup((1,), make_art_tile("star")),
        ]

        names = canonicalize_card_group_names(
            list(library),
            ["star", "Star"],
            groups,
        )

        self.assertEqual(names, ["Star", "Star"])
        self.assertEqual(len(library["Star"]), 1)

    def test_unknown_card_selection_does_not_save_to_card_library(self) -> None:
        app = lucky_panel_app.LuckyPanelLiveApp.__new__(
            lucky_panel_app.LuckyPanelLiveApp
        )
        app.faceup_board = np.zeros((120, 120, 3), dtype=np.uint8)
        app.known_templates = {"Star": [make_art_tile("star")]}
        app.unknown_groups = [
            UnknownCardGroup((0,), make_art_tile("star"))
        ]
        app.labels = ["Unknown card 1"]
        app.labels_ready = False
        app.monitor_phase = "labeling"
        app.match_review_button = Mock()
        app._describe_current_labels = lambda: "A1: Star"
        app._set_result_text = Mock()
        app._set_status = Mock()
        dialog = Mock()
        entry = Mock()
        entry.get.return_value = "star"

        with patch("lucky_panel_app.save_card_library") as save_library:
            app._save_unknown_cards(dialog, [entry])

        save_library.assert_not_called()
        self.assertEqual(app.labels, ["Star"])
        self.assertEqual(len(app.known_templates["Star"]), 1)
        self.assertEqual(
            app._set_status.call_args.args[0],
            "Using these card names for this round only; the saved card library "
            "was not changed.",
        )

    def test_retry_keeps_the_current_round(self) -> None:
        from lucky_panel_app import LuckyPanelLiveApp

        app = LuckyPanelLiveApp.__new__(LuckyPanelLiveApp)
        app.flow_state = "error"
        app.round_index = 2
        started: list[bool] = []
        app._start_round = lambda: started.append(True)

        app._start_first_round()

        self.assertEqual(app.round_index, 2)
        self.assertEqual(started, [True])

    def test_special_templates_load_from_local_npz(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "specials.npz"
            sample = make_art_tile("star")
            np.savez_compressed(path, **{SPECIAL_TEMPLATE_KEYS["Gold Star"]: sample})

            templates = load_special_templates(path)

        np.testing.assert_array_equal(templates["Gold Star"], sample)

    def test_tracker_accepts_a_stationary_face_down_grid(self) -> None:
        rows, columns = 3, 4
        front = make_board(rows, columns, 100, True)
        back = make_board(rows, columns, 100, False)
        frames = [front.copy(), front.copy(), back.copy()]
        frames.extend(back.copy() for _ in range(4))
        result = track_shuffle(frames, rows, columns)
        self.assertEqual(result.destinations, tuple(range(rows * columns)))
        self.assertTrue(all(confidence == 1 for confidence in result.confidences))

    def test_tracker_follows_a_two_card_swap(self) -> None:
        background = np.full((740, 740, 3), (50, 40, 30), dtype=np.uint8)
        card = np.full((80, 80, 3), (255, 0, 0), dtype=np.uint8)
        cv2.rectangle(card, (4, 4), (75, 75), (220, 220, 220), 3)
        cv2.circle(card, (40, 40), 21, (240, 240, 240), 3)
        for angle in (0, 45, 90, 135):
            point = (
                40 + int(21 * np.cos(np.deg2rad(angle))),
                40 + int(21 * np.sin(np.deg2rad(angle))),
            )
            cv2.circle(card, point, 3, (30, 60, 220), -1)
        for line in range(1, 5):
            cv2.line(card, (5, line * 13), (75, line * 13), (220, 220, 220), 1)

        grid_bounds = (120, 120, 620, 620)
        slots = ((245, 245), (495, 245), (245, 495), (495, 495))
        front = make_board(2, 2, 250, True)

        def board(centers: tuple[tuple[float, float], ...]) -> np.ndarray:
            frame = background.copy()
            for center_x, center_y in centers:
                x, y = int(center_x - 40), int(center_y - 40)
                frame[y : y + 80, x : x + 80] = card
            return frame

        faceup = background.copy()
        faceup[120:620, 120:620] = front
        frames = [faceup.copy(), faceup.copy()]
        frames.extend((board(slots), board(slots)))
        for step in range(1, 31):
            progress = step / 30
            smooth = (1 - np.cos(np.pi * progress)) / 2
            first = (245 + 250 * smooth, 245 - 185 * np.sin(np.pi * progress))
            second = (495 - 250 * smooth, 245 + 185 * np.sin(np.pi * progress))
            frames.append(board((first, second, *slots[2:])))
        frames.extend(board((slots[1], slots[0], *slots[2:])) for _ in range(4))

        result = track_shuffle(frames, 2, 2, grid_bounds)
        self.assertEqual(result.destinations, (1, 0, 2, 3))
        self.assertTrue(all(confidence > 0.8 for confidence in result.confidences))
        self.assertEqual(result.final_frame.shape, (500, 500, 3))

    def test_tracker_refuses_a_capture_without_face_down_cards(self) -> None:
        frame = make_board(3, 4, 100, False)
        with self.assertRaisesRegex(ValueError, "before the shuffle begins"):
            track_shuffle([frame.copy() for _ in range(5)], 3, 4)

    def test_tracker_refuses_a_partially_revealed_grid(self) -> None:
        frame = make_board(3, 4, 100, False)
        for row in range(3):
            for column in range(4):
                if row == 0 and column < 2:
                    x1, y1 = column * 100 + 5, row * 100 + 5
                    x2, y2 = (column + 1) * 100 - 5, (row + 1) * 100 - 5
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 45, 55), -1)

        self.assertAlmostEqual(blue_back_fraction(frame, 3, 4), 10 / 12)
        with self.assertRaisesRegex(ValueError, "complete card grid"):
            track_shuffle([frame.copy() for _ in range(5)], 3, 4)

    def test_tracker_refuses_frames_after_matching_cards_removed(self) -> None:
        rows, columns = 3, 4
        front = make_board(rows, columns, 100, True)
        back = make_board(rows, columns, 100, False)
        partial = back.copy()
        partial[:100, :200] = (35, 45, 55)
        frames = [front.copy(), front.copy(), back.copy(), back.copy()]
        frames.extend(back.copy() for _ in range(3))
        frames.append(partial)

        with self.assertRaisesRegex(ValueError, "final frame is missing cards"):
            track_shuffle(frames, rows, columns)

    def test_tracker_refuses_a_gameplay_frame_with_revealed_cards(self) -> None:
        rows, columns = 3, 4
        front = make_board(rows, columns, 100, True)
        back = make_board(rows, columns, 100, False)
        partially_revealed = back.copy()
        face_up = make_board(rows, columns, 100, True)
        partially_revealed[:100, :200] = face_up[:100, :200]
        self.assertAlmostEqual(
            blue_back_fraction(partially_revealed, rows, columns), 10 / 12
        )
        self.assertEqual(card_presence_fraction(partially_revealed, rows, columns), 1.0)
        frames = [front.copy(), front.copy(), back.copy()]
        frames.extend(back.copy() for _ in range(3))
        frames.append(partially_revealed)

        with self.assertRaisesRegex(ValueError, "still shows face-up cards"):
            track_shuffle(frames, rows, columns)

    def test_tracker_accepts_one_face_up_special_card_at_settled_grid(self) -> None:
        rows, columns = 3, 4
        face_up = make_board(rows, columns, 100, True)
        frame = make_board(rows, columns, 100, False)
        frame[:100, :100] = face_up[:100, :100]

        self.assertAlmostEqual(blue_back_fraction(frame, rows, columns), 11 / 12)
        self.assertEqual(card_presence_fraction(frame, rows, columns), 1.0)
        frames = [face_up.copy(), face_up.copy(), frame.copy()]
        frames.extend(frame.copy() for _ in range(4))
        result = track_shuffle(frames, rows, columns)
        self.assertEqual(result.destinations, tuple(range(rows * columns)))


if __name__ == "__main__":
    unittest.main()
