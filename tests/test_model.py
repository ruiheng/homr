import unittest

import numpy as np

from homr.bounding_boxes import BoundingBox, RotatedBoundingBox
from homr.model import Clef, MultiStaff, Staff, StaffPoint


def make_staff(number: int) -> Staff:
    y_points = [10 * i + 100 * float(number) for i in range(5)]
    return Staff([StaffPoint(0.0, y_points, 0)])


def make_connection(number: int) -> RotatedBoundingBox:
    rect = ((float(number), float(number)), (number, number), float(number))
    contours = np.empty((0, 0))
    return RotatedBoundingBox(rect, contours)


class TestModel(unittest.TestCase):
    def test_multi_staff_merge(self) -> None:
        staff1 = MultiStaff(
            [make_staff(1), make_staff(2)], [make_connection(1), make_connection(2)]
        )
        staff2 = MultiStaff(
            [staff1.staffs[1], make_staff(3)], [staff1.connections[1], make_connection(3)]
        )
        result1 = staff1.merge(staff2)
        self.assertEqual(result1.staffs, [staff1.staffs[0], staff1.staffs[1], staff2.staffs[1]])
        self.assertEqual(
            result1.connections,
            [staff1.connections[0], staff1.connections[1], staff2.connections[1]],
        )

        result2 = staff2.merge(staff1)
        self.assertEqual(result2.staffs, [staff1.staffs[0], staff2.staffs[0], staff2.staffs[1]])
        self.assertEqual(
            result2.connections,
            [staff2.connections[0], staff2.connections[1], staff1.connections[0]],
        )

    def test_staff_get_at_binary_search_and_tie_break(self) -> None:
        p0 = StaffPoint(10.0, [100.0, 110.0, 120.0, 130.0, 140.0], 0.0)
        p1 = StaffPoint(20.0, [100.0, 110.0, 120.0, 130.0, 140.0], 0.0)
        p2 = StaffPoint(30.0, [100.0, 110.0, 120.0, 130.0, 140.0], 0.0)
        staff = Staff([p0, p1, p2])
        self.assertIs(staff.get_at(10.0), p0)
        self.assertIs(staff.get_at(15.0), p0)  # equidistant -> earlier point wins
        self.assertIs(staff.get_at(16.0), p1)
        self.assertIs(staff.get_at(29.0), p2)
        self.assertIsNone(staff.get_at(1000.0))

    def test_staff_transform_coordinates_batch_matches_scalar(self) -> None:
        staff = Staff([
            StaffPoint(10.0, [100.0, 110.0, 120.0, 130.0, 140.0], 0.5),
            StaffPoint(50.0, [102.0, 112.0, 122.0, 132.0, 142.0], 0.5),
        ])
        staff.add_symbol(Clef(BoundingBox((12, 100, 24, 140), np.empty((0, 0)))))
        staff.is_grandstaff = True

        def scalar_fn(pt: tuple[float, float]) -> tuple[float, float]:
            return pt[0] * 1.5 + 3.0, pt[1] * 0.5 - 7.0

        def batch_fn(pts: np.ndarray) -> np.ndarray:
            out = pts.copy()
            out[:, 0] = out[:, 0] * 1.5 + 3.0
            out[:, 1] = out[:, 1] * 0.5 - 7.0
            return out

        s_scalar = staff.transform_coordinates(scalar_fn)
        s_batch = staff.transform_coordinates(scalar_fn, batch_transformation=batch_fn)
        self.assertEqual(s_scalar.is_grandstaff, s_batch.is_grandstaff)
        for ps, pb in zip(s_scalar.grid, s_batch.grid, strict=True):
            self.assertAlmostEqual(ps.x, pb.x, places=6)
            for ys, yb in zip(ps.y, pb.y, strict=True):
                self.assertAlmostEqual(ys, yb, places=6)
        self.assertEqual(len(s_scalar.symbols), len(s_batch.symbols))
        self.assertAlmostEqual(
            s_scalar.symbols[0].center[0], s_batch.symbols[0].center[0], places=6
        )
        self.assertAlmostEqual(
            s_scalar.symbols[0].center[1], s_batch.symbols[0].center[1], places=6
        )
