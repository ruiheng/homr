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


class TestStaffRegions(unittest.TestCase):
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
