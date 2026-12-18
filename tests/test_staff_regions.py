import unittest

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_parsing import _calculate_region, get_tr_omr_canvas_size
from homr.staff_regions import StaffRegions


def _make_staff(x0: float, x1: float, y_top: float, unit: float = 20.0) -> Staff:
    lines = [y_top + unit * i for i in range(5)]
    return Staff([
        StaffPoint(x0, lines, 0),
        StaffPoint(x1, lines, 0),
    ])


def _build_staff(y_min: int, y_max: int) -> Staff:
    step = (y_max - y_min) // 4
    p1 = StaffPoint(0, list(range(y_min, y_max + 1, step)), 0)
    p2 = StaffPoint(100, list(range(y_min, y_max + 1, step)), 0)
    return Staff([p1, p2])


class TestStaffRegions(unittest.TestCase):
    def test_staff_above(self) -> None:
        system1 = MultiStaff([_build_staff(100, 200), _build_staff(300, 400)], [])
        system2 = MultiStaff([_build_staff(500, 600), _build_staff(700, 800)], [])
        regions = StaffRegions([system1, system2])
        self.assertEqual(-1e12, regions.get_start_of_closest_staff_above(_build_staff(100, 140)))
        self.assertEqual(200, regions.get_start_of_closest_staff_above(_build_staff(201, 241)))
        self.assertEqual(400, regions.get_start_of_closest_staff_above(_build_staff(500, 540)))
        self.assertEqual(600, regions.get_start_of_closest_staff_above(_build_staff(633, 673)))
        self.assertEqual(800, regions.get_start_of_closest_staff_above(_build_staff(1000, 1040)))

    def test_staff_below(self) -> None:
        system1 = MultiStaff([_build_staff(100, 200), _build_staff(300, 400)], [])
        system2 = MultiStaff([_build_staff(500, 600), _build_staff(700, 800)], [])
        regions = StaffRegions([system1, system2])
        self.assertEqual(100, regions.get_start_of_closest_staff_below(_build_staff(-40, 0)))
        self.assertEqual(100, regions.get_start_of_closest_staff_below(_build_staff(59, 99)))
        self.assertEqual(700, regions.get_start_of_closest_staff_below(_build_staff(560, 600)))
        self.assertEqual(1e12, regions.get_start_of_closest_staff_below(_build_staff(760, 800)))

    def test_nested_overlapping_staff_keeps_positive_region_and_canvas(self) -> None:
        outer = _make_staff(420.0, 1670.0, 373.0, unit=22.0)
        outer_bottom = _make_staff(420.0, 1670.0, 493.0, unit=22.0)
        grand = outer.merge(outer_bottom)
        nested = _make_staff(140.0, 530.0, 455.0, unit=15.0)
        below = _make_staff(810.0, 1660.0, 697.0, unit=22.0)

        regions = StaffRegions([
            MultiStaff([grand], []),
            MultiStaff([nested], []),
            MultiStaff([below], []),
        ])

        reg = _calculate_region(nested, regions)
        height = int(reg[3] - reg[1])
        width = int(reg[2] - reg[0])
        self.assertGreater(height, 0)
        self.assertGreater(width, 0)
        canvas = get_tr_omr_canvas_size((height, width))
        self.assertTrue(np.all(canvas > 0))

    def test_slightly_overlapping_neighbor_clamps_without_inverting_bounds(self) -> None:
        upper = _make_staff(100.0, 900.0, 100.0, unit=20.0)
        # Overlap slightly with upper's bottom (180.0)
        middle = _make_staff(100.0, 900.0, 175.0, unit=20.0)
        lower = _make_staff(100.0, 900.0, 250.0, unit=20.0)

        regions = StaffRegions([
            MultiStaff([upper], []),
            MultiStaff([middle], []),
            MultiStaff([lower], []),
        ])

        self.assertLessEqual(regions.get_start_of_closest_staff_above(middle), middle.min_y)
        self.assertGreaterEqual(regions.get_start_of_closest_staff_below(middle), middle.max_y)
        reg = _calculate_region(middle, regions)
        self.assertGreater(int(reg[3] - reg[1]), 0)
        self.assertGreater(int(reg[2] - reg[0]), 0)

    def test_calculate_region_subpixel_degenerate_staff_stays_positive_after_int_truncation(
        self,
    ) -> None:
        # Sub-pixel height (<1.0) tightly clamped: int truncation must still yield >= 1px.
        thin = Staff([
            StaffPoint(10.2, [100.2, 100.25, 100.3, 100.35, 100.4], 0),
            StaffPoint(10.4, [100.2, 100.25, 100.3, 100.35, 100.4], 0),
        ])
        above = Staff([
            StaffPoint(0.0, [90.0, 92.5, 95.0, 97.5, 100.2], 0),
            StaffPoint(20.0, [90.0, 92.5, 95.0, 97.5, 100.2], 0),
        ])
        below = Staff([
            StaffPoint(0.0, [100.4, 102.9, 105.4, 107.9, 110.4], 0),
            StaffPoint(20.0, [100.4, 102.9, 105.4, 107.9, 110.4], 0),
        ])
        regions = StaffRegions([
            MultiStaff([above], []),
            MultiStaff([thin], []),
            MultiStaff([below], []),
        ])
        reg = _calculate_region(thin, regions)
        self.assertGreaterEqual(int(reg[2] - reg[0]), 1)
        self.assertGreaterEqual(int(reg[3] - reg[1]), 1)

    def test_top_and_bottom_edge_staffs_get_symmetric_vertical_padding(self) -> None:
        # Top staff sitting at y=10 (unit=20 -> pad_y=80) must extend into negative y (-70)
        # symmetrically with a bottom staff extending past the page bottom.
        top = _make_staff(20.0, 220.0, 10.0, unit=20.0)
        bottom = _make_staff(20.0, 220.0, 410.0, unit=20.0)
        regions = StaffRegions([MultiStaff([top], []), MultiStaff([bottom], [])])

        top_reg = _calculate_region(top, regions)
        bot_reg = _calculate_region(bottom, regions)
        self.assertEqual(int(top.min_y - top_reg[1]), 80)
        self.assertEqual(int(bot_reg[3] - bottom.max_y), 80)
        self.assertLess(int(top_reg[1]), 0)
        self.assertEqual(int(top_reg[3] - top_reg[1]), int(bot_reg[3] - bot_reg[1]))
