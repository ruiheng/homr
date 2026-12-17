import unittest

import numpy as np

from homr.model import InputPredictions, MultiStaff, Staff, StaffPoint
from homr.staff_relations import (
    channels,
    crop_height,
    crop_width,
    extend_systems_by_ink,
    group_staffs,
    horizontal_pairs,
    join_staff_pieces,
    page_inputs,
    vertical_pairs,
)
from training.staff_relations.render_parts import keep_part, remove_lyrics


def make_staff(min_x: float, max_x: float, top: float) -> Staff:
    y = [top + 10 * i for i in range(5)]
    return Staff([StaffPoint(x, y, 0) for x in range(int(min_x), int(max_x) + 1, 10)])


separate = [0.9, 0.05, 0.05]
same_system = [0.1, 0.8, 0.1]
grand_staff = [0.1, 0.2, 0.7]


class TestStaffRelations(unittest.TestCase):
    def test_vertical_pairs_skip_staffs_in_the_same_row(self) -> None:
        staffs = [make_staff(0, 400, 0), make_staff(500, 600, 0), make_staff(0, 600, 100)]
        self.assertEqual(vertical_pairs(staffs), [(0, 2), (1, 2)])

    def test_page_inputs_shapes(self) -> None:
        staffs = [make_staff(100, 800, 100), make_staff(100, 800, 250)]
        image = np.full((500, 1000), 255, dtype=np.uint8)
        mask = np.zeros((500, 1000), dtype=np.uint8)
        predictions = InputPredictions(image, image, mask, mask, mask, mask, mask)
        pairs, crops = page_inputs(predictions, staffs)
        self.assertEqual(pairs, [(0, 1)])
        self.assertEqual(crops.shape, (1, channels, crop_height, crop_width))

    def test_group_staffs(self) -> None:
        staffs = [make_staff(0, 600, 100 * i) for i in range(6)]
        pairs = [(i, i + 1) for i in range(5)]
        probabilities = np.array([same_system, grand_staff, separate, same_system, grand_staff])
        systems = group_staffs(staffs, pairs, probabilities)
        self.assertEqual(
            [[s.is_grandstaff for s in m.staffs] for m in systems], [[False, True]] * 2
        )
        self.assertEqual([m.separate_after for m in systems], [True, False])

    def test_group_staffs_marks_uncertain_separation_false(self) -> None:
        staffs = [make_staff(0, 600, 100 * i) for i in range(4)]
        pairs = [(i, i + 1) for i in range(3)]
        probabilities = np.array([same_system, [0.6, 0.35, 0.05], same_system])
        systems = group_staffs(staffs, pairs, probabilities)
        self.assertEqual([m.separate_after for m in systems], [False, False])

    def test_a_staff_is_in_at_most_one_grand_staff(self) -> None:
        staffs = [make_staff(0, 600, 100 * i) for i in range(3)]
        pairs = [(0, 1), (1, 2)]
        probabilities = np.array([[0.1, 0.3, 0.6], grand_staff])
        systems = group_staffs(staffs, pairs, probabilities)
        self.assertEqual([[s.is_grandstaff for s in m.staffs] for m in systems], [[False, True]])

    def test_keep_part(self) -> None:
        musicxml = (
            '<part-list><score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure><print new-system="yes"/></measure></part>'
            '<part id="P2"><measure/></part>'
        )
        voice = keep_part(musicxml, 0) or ""
        self.assertNotIn("P2", voice)
        self.assertNotIn("new-system", voice)
        self.assertIn('<part id="P1">', voice)
        self.assertIsNone(keep_part('<score-part id="P1"></score-part>', 0))

    def test_remove_lyrics_keeps_the_lyric_font(self) -> None:
        musicxml = (
            '<defaults><lyric-font font-size="10"/></defaults>'
            '<note><pitch/><lyric number="1"><text>la</text></lyric></note>'
        )
        self.assertEqual(
            remove_lyrics(musicxml),
            '<defaults><lyric-font font-size="10"/></defaults><note><pitch/></note>',
        )

    def test_join_staff_pieces(self) -> None:
        staffs = [make_staff(0, 300, 0), make_staff(350, 600, 2), make_staff(0, 600, 100)]
        pairs = horizontal_pairs(staffs)
        self.assertEqual(pairs, [(0, 1)])
        joined = join_staff_pieces(staffs, pairs, np.array([[0.1, 0.9]]))
        self.assertEqual([(s.min_x, s.max_x) for s in joined], [(0, 600), (0, 600)])
        kept = join_staff_pieces(staffs, pairs, np.array([[0.9, 0.1]]))
        self.assertEqual(len(kept), 3)

    def test_grand_staff_merge_preserves_full_union_and_tracks_sibling_curvature(self) -> None:
        # Upper spans full tilted width 100..1800; lower broke early to a short sliver 1500..1800
        upper = Staff([
            StaffPoint(float(x), [100.0 + 0.02 * (x - 100) + 10 * i for i in range(5)], 0.02)
            for x in range(100, 1801, 10)
        ])
        lower = Staff([
            StaffPoint(float(x), [260.0 + 0.02 * (x - 100) + 10 * i for i in range(5)], 0.02)
            for x in range(1500, 1801, 10)
        ])
        merged = upper.merge(lower)
        self.assertTrue(merged.is_grandstaff)
        self.assertEqual(merged.min_x, 100.0)
        self.assertEqual(merged.max_x, 1800.0)
        # Extrapolated lower staff at x=100 tracks the upper staff's 0.02 tilt exactly
        self.assertAlmostEqual(merged.grid[0].y[5], 260.0, delta=0.5)
        self.assertAlmostEqual(merged.grid[-1].y[5], 260.0 + 0.02 * 1700, delta=0.5)

    def test_extend_systems_by_ink_recovers_truncated_staff_without_touching_indents_or_codas(
        self,
    ) -> None:
        s0 = make_staff(240, 1800, 100).merge(make_staff(240, 1800, 220))  # indented first system
        s1 = make_staff(160, 1400, 400).merge(make_staff(160, 1400, 520))  # truncated right end
        s2 = make_staff(160, 1800, 700).merge(make_staff(160, 1800, 820))  # full middle system
        s3 = make_staff(160, 900, 1000).merge(make_staff(160, 900, 1120))  # genuinely short ending

        systems = [MultiStaff([s], []) for s in (s0, s1, s2, s3)]
        ink = np.zeros((1300, 1920), dtype=np.uint8)
        # Paint real ink for each printed system (s0 indented, s1 full 160..1800, s3 ends at 900)
        ink[100:260, 240:1800] = 1
        ink[400:560, 160:1800] = 1
        ink[700:860, 160:1800] = 1
        ink[1000:1160, 160:900] = 1

        extended = extend_systems_by_ink(systems, ink)
        self.assertEqual(
            (extended[0].staffs[0].min_x, extended[0].staffs[0].max_x), (240.0, 1800.0)
        )
        self.assertEqual(extended[1].staffs[0].min_x, 160.0)
        self.assertGreaterEqual(extended[1].staffs[0].max_x, 1790.0)
        self.assertEqual(
            (extended[2].staffs[0].min_x, extended[2].staffs[0].max_x), (160.0, 1800.0)
        )
        self.assertEqual((extended[3].staffs[0].min_x, extended[3].staffs[0].max_x), (160.0, 900.0))

    def test_extend_systems_by_ink_partitions_same_row_neighbors_without_overlap(self) -> None:
        s_ref = make_staff(100, 1200, 100)
        left_disjoint = make_staff(100, 600, 300)
        right_disjoint = make_staff(700, 1200, 300)
        left_overlap = make_staff(100, 620, 500)
        right_overlap = make_staff(600, 1200, 500)

        systems = [
            MultiStaff([s_ref], []),
            MultiStaff([left_disjoint, right_disjoint], []),
            MultiStaff([left_overlap, right_overlap], []),
        ]
        ink = np.zeros((620, 1300), dtype=np.uint8)
        ink[90:160, 100:1200] = 1
        ink[290:360, 100:1200] = 1
        ink[490:560, 100:1200] = 1

        extended = extend_systems_by_ink(systems, ink)
        ext_l, ext_r = sorted(extended[1].staffs, key=lambda s: s.min_x)
        self.assertLessEqual(ext_l.max_x, 650.0)
        self.assertGreaterEqual(ext_r.min_x, 650.0)
        self.assertLessEqual(ext_l.max_x, ext_r.min_x)

        ov_l, ov_r = sorted(extended[2].staffs, key=lambda s: s.min_x)
        self.assertEqual(ov_l.max_x, 620.0)
        self.assertEqual(ov_r.min_x, 600.0)
