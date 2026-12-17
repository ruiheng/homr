import unittest

import numpy as np

from homr.bounding_boxes import (
    BoundingEllipse,
    RotatedBoundingBox,
    TouchFilter,
    filter_non_overlapping,
)

empty = np.array([])


class TestBoundingBoxes(unittest.TestCase):

    unit_size = 3

    def test_is_overlapping_rotated_box_extrapolated(self) -> None:
        box1 = RotatedBoundingBox(((100, 200), (10, 10), 0), empty)
        touching_box = RotatedBoundingBox(((110, 200), (10, 10), 0), empty)
        samle_line_box = RotatedBoundingBox(((140, 200), (10, 10), 0), empty)
        different_line_box = RotatedBoundingBox(((220, 300), (10, 10), 0), empty)
        self.assertTrue(box1.is_overlapping_extrapolated(touching_box, self.unit_size))
        self.assertTrue(box1.is_overlapping_extrapolated(samle_line_box, self.unit_size))
        self.assertFalse(box1.is_overlapping_extrapolated(different_line_box, self.unit_size))

        box2 = RotatedBoundingBox(((100, 200), (10, 10), 45), empty)
        touching_box = RotatedBoundingBox(((110, 200), (10, 20), 50), empty)
        samle_line_box = RotatedBoundingBox(((110, 200), (10, 10), 45), empty)
        different_line_box = RotatedBoundingBox(((140, 220), (10, 10), 0), empty)
        self.assertTrue(box2.is_overlapping_extrapolated(touching_box, self.unit_size))
        self.assertFalse(box2.is_overlapping_extrapolated(samle_line_box, self.unit_size))
        self.assertTrue(box2.is_overlapping_extrapolated(different_line_box, self.unit_size))

    def test_is_overlapping_rotated_box_with_rotated_box(self) -> None:
        box1 = RotatedBoundingBox(((100, 200), (10, 10), 0), empty)
        touching_box = RotatedBoundingBox(((110, 200), (10, 10), 0), empty)
        inside_box = RotatedBoundingBox(((105, 200), (10, 10), 0), empty)
        far_away_box = RotatedBoundingBox(((200, 200), (10, 10), 0), empty)
        crossing_box = RotatedBoundingBox(((105, 205), (10, 10), 90), empty)

        self.assertTrue(box1.is_overlapping(touching_box))
        self.assertTrue(box1.is_overlapping(inside_box))
        self.assertFalse(box1.is_overlapping(far_away_box))
        self.assertTrue(box1.is_overlapping(crossing_box))

    def test_is_overlapping_rotated_box_with_ellipse(self) -> None:
        box1 = RotatedBoundingBox(((100, 200), (10, 10), 0), empty)
        touching_box = BoundingEllipse(((110, 200), (10, 10), 0), empty)
        inside_box = BoundingEllipse(((105, 200), (10, 10), 0), empty)
        far_away_box = BoundingEllipse(((200, 200), (10, 10), 0), empty)

        self.assertTrue(box1.is_overlapping(touching_box))
        self.assertTrue(box1.is_overlapping(inside_box))
        self.assertFalse(box1.is_overlapping(far_away_box))

        box2 = RotatedBoundingBox(
            ((570.1167602539062, 506.98968505859375), (2, 60), -5.042449951171875), empty
        )
        ellipse2 = BoundingEllipse(((536.93896484375, 470.5845947265625), (13, 17), 5), empty)
        self.assertFalse(box2.is_overlapping(ellipse2))

    def test_filter_non_overlapping_matches_exact_overlap(self) -> None:
        boxes = [
            RotatedBoundingBox(((100, 200), (10, 10), 0), empty),
            RotatedBoundingBox(((110, 200), (10, 10), 0), empty),
            RotatedBoundingBox(((200, 200), (10, 10), 0), empty),
            RotatedBoundingBox(((570, 507), (2, 60), -5), empty),
        ]
        obstacles = [
            BoundingEllipse(((100, 200), (10, 10), 0), empty),
            BoundingEllipse(((537, 471), (13, 17), 5), empty),
        ]
        expected = [b for b in boxes if not b.is_overlapping_with_any(obstacles)]
        self.assertEqual(expected, filter_non_overlapping(boxes, obstacles))

    def test_touch_filter_empty_boxes_and_missing_query_aabb(self) -> None:
        query = RotatedBoundingBox(((100, 200), (10, 10), 0), empty)

        empty_filter = TouchFilter([])
        self.assertEqual([], empty_filter.candidates(query).tolist())
        self.assertEqual([], empty_filter.candidates(query, start=1).tolist())

        boxes = [
            RotatedBoundingBox(((100, 200), (10, 10), 0), empty),
            RotatedBoundingBox(((200, 200), (10, 10), 0), empty),
            RotatedBoundingBox(((105, 200), (10, 10), 0), empty),
        ]
        tf = TouchFilter(boxes)
        self.assertEqual([0, 2], tf.candidates(query).tolist())
        self.assertEqual([2], tf.candidates(query, start=1).tolist())
        self.assertEqual([], tf.candidates(query, start=3).tolist())

        # Query without AABB must conservatively return all candidates from `start`.
        query._aabb = None
        self.assertEqual([0, 1, 2], tf.candidates(query).tolist())
        self.assertEqual([1, 2], tf.candidates(query, start=1).tolist())
