import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, TypeVar

import cv2
import cv2.typing as cvt
import numpy as np

from homr import constants
from homr.image_utils import crop_image
from homr.type_definitions import NDArray


def calculate_edges_of_rotated_rectangle(
    box: cvt.RotatedRect,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    half_size = np.array([box[1][0] / 2, box[1][1] / 2])
    center = box[0]
    top_left = center - half_size
    bottom_left = center + np.array([-half_size[0], half_size[1]])
    top_right = center + np.array([half_size[0], -half_size[1]])
    bottom_right = center + half_size
    return (
        (top_left[0], top_left[1]),
        (bottom_left[0], bottom_left[1]),
        (top_right[0], top_right[1]),
        (bottom_right[0], bottom_right[1]),
    )


def do_polygons_overlap(poly1: cvt.MatLike, poly2: cvt.MatLike) -> bool:
    # A vertex-containment check ("is a corner of one polygon inside the other") is not
    # sufficient: two long, thin, near-parallel rectangles (e.g. two staffs' bounding boxes
    # with slightly opposite rotation) can overlap heavily along their shared middle while
    # every corner of each stays outside the other - the overlap region is bounded by edge
    # crossings, not by either polygon containing the other's vertices. Use a proper convex
    # polygon intersection (both boxPoints-derived polygons here are convex) as the primary
    # check instead of reimplementing edge-intersection tests by hand.
    p1 = poly1 if poly1.dtype == np.float32 else poly1.astype(np.float32)
    p2 = poly2 if poly2.dtype == np.float32 else poly2.astype(np.float32)
    area, _ = cv2.intersectConvexConvex(p1, p2)
    if area > 0:
        return True

    # Two polygons that merely touch (share an edge or corner, zero-width contact) are
    # still considered "overlapping" by callers - intersectConvexConvex reports zero area
    # for that degenerate case, so fall back to the boundary-inclusive vertex check for it.
    for point in p1:
        if cv2.pointPolygonTest(p2, (float(point[0]), float(point[1])), False) >= 0:
            return True
    for point in p2:
        if cv2.pointPolygonTest(p1, (float(point[0]), float(point[1])), False) >= 0:
            return True

    return False


class DebugDrawable(ABC):
    @abstractmethod
    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        pass


class AnyPolygon(DebugDrawable):
    def __init__(self, polygon: Any):
        self.polygon = polygon
        self._poly_f32: NDArray | None = None
        self._aabb: tuple[float, float, float, float] | None = None
        if isinstance(polygon, np.ndarray) and polygon.ndim == 2 and polygon.shape[0] > 0:
            self._poly_f32 = polygon.astype(np.float32)
            self._aabb = (
                float(self._poly_f32[:, 0].min()),
                float(self._poly_f32[:, 1].min()),
                float(self._poly_f32[:, 0].max()),
                float(self._poly_f32[:, 1].max()),
            )


class BoundingBox(AnyPolygon):
    """
    A bounding box in the format of (x1, y1, x2, y2)
    """

    def __init__(self, box: cvt.Rect, contours: cvt.MatLike, debug_id: int = 0):
        self.debug_id = debug_id
        self.contours = contours
        self.box = box
        self.center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        self.size = (box[2] - box[0], box[3] - box[1])
        self.rotated_box = (self.center, self.size, 0)
        self.size = (box[2] - box[0], box[3] - box[1])
        super().__init__(cv2.boxPoints(self.rotated_box).astype(np.int64))

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        cv2.rectangle(
            img,
            (int(self.box[0]), int(self.box[1])),
            (int(self.box[2]), int(self.box[3])),
            color,
            2,
        )

    def extract(self, img: NDArray) -> NDArray:
        return crop_image(img, self.box[0], self.box[1], self.box[2] + 1, self.box[3] + 1)

    def blank_everything_outside_of_box(self, img: NDArray) -> NDArray:
        x1, y1, x2, y2 = self.box
        img = img.copy()
        white_background = np.full_like(img, 255, dtype=np.uint8)
        white_background[y1:y2, x1:x2] = img[y1:y2, x1:x2]
        return white_background

    def increase_size_in_each_dimension(
        self, increase: int, image_size: tuple[int, ...]
    ) -> "BoundingBox":
        return BoundingBox(
            (
                max(self.box[0] - increase, 0),
                max(self.box[1] - increase, 0),
                min(self.box[2] + increase, image_size[1]),
                min(self.box[3] + increase, image_size[0]),
            ),
            self.contours,
            self.debug_id,
        )


class AngledBoundingBox(AnyPolygon):
    def __init__(
        self, box: cvt.RotatedRect, contours: cvt.MatLike, polygon: Any, debug_id: int = 0
    ):
        super().__init__(polygon)
        self.debug_id = debug_id
        self.contours = contours
        angle = box[2]
        self.box: cvt.RotatedRect
        if angle > 135:
            angle = angle - 180
            self.box = ((box[0][0], box[0][1]), (box[1][0], box[1][1]), angle)
        elif angle < -135:
            angle = angle + 180
            self.box = ((box[0][0], box[0][1]), (box[1][0], box[1][1]), angle)
        elif angle > 45:
            angle = angle - 90
            self.box = ((box[0][0], box[0][1]), (box[1][1], box[1][0]), angle)
        elif angle < -45:
            angle = angle + 90
            self.box = ((box[0][0], box[0][1]), (box[1][1], box[1][0]), angle)
        else:
            self.box = ((box[0][0], box[0][1]), (box[1][0], box[1][1]), angle)
        self.center = self.box[0]
        self.size = self.box[1]
        self.angle = self.box[2]
        self.top_left, self.bottom_left, self.top_right, self.bottom_right = (
            calculate_edges_of_rotated_rectangle(self.box)
        )
        self.polygon = polygon

    def is_overlapping(self, other: AnyPolygon) -> bool:
        if not self._can_shapes_possibly_touch(other):
            return False
        p1 = self._poly_f32 if self._poly_f32 is not None else self.polygon
        p2 = other._poly_f32 if other._poly_f32 is not None else other.polygon
        return do_polygons_overlap(p1, p2)

    def is_overlapping_with_any(self, others: Sequence["AngledBoundingBox"]) -> bool:
        for other in others:
            if self.is_overlapping(other):
                return True
        return False

    def _can_shapes_possibly_touch(self, other: "AnyPolygon") -> bool:
        """
        A fast check if the two shapes can possibly touch. If this returns False,
        the two shapes do not touch.
        If this returns True, the two shapes might touch and further checks are necessary.
        """
        if self._aabb is not None and other._aabb is not None:
            ax1, ay1, ax2, ay2 = self._aabb
            bx1, by1, bx2, by2 = other._aabb
            return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)

        # Fallback when polygon AABB is unavailable.
        center1, axes1, _ = self.box
        center2: Sequence[float]
        axes2: Sequence[float]
        if isinstance(other, BoundingBox):
            center2, axes2, _ = (
                other.rotated_box
            )  # (variable) rotated_box: tuple[tuple[float, float], tuple[int, int], Literal[0]]
        elif isinstance(other, AngledBoundingBox):
            center2, axes2, _ = (
                other.box
            )  # (variable) box: tuple[tuple[float, float], tuple[int, int], float]
        else:
            raise ValueError(f"Unknown type {type(other)}")
        major_axis1 = max(axes1)
        major_axis2 = max(axes2)

        distance = ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5
        return distance <= major_axis1 + major_axis2

    def __eq__(self, __value: object) -> bool:
        if isinstance(__value, AngledBoundingBox):
            return self.box == __value.box
        else:
            return False

    def __hash__(self) -> int:
        return hash(self.box)

    def __str__(self) -> str:
        return f"{self.box}"

    def __repr__(self) -> str:
        return str(self)

    @abstractmethod
    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        pass


class RotatedBoundingBox(AngledBoundingBox):
    def __init__(self, box: cvt.RotatedRect, contours: cvt.MatLike, debug_id: int = 0):
        super().__init__(box, contours, cv2.boxPoints(box).astype(np.int64), debug_id)
        self._tan_angle: float = math.tan(self.box[2] * math.pi / 180.0)
        self._half_w: float = self.size[0] // 2

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        box = cv2.boxPoints(self.box).astype(np.int64)
        cv2.drawContours(img, [box], 0, color, 2)

    def is_intersecting(self, other: "RotatedBoundingBox") -> bool:
        if not self._can_shapes_possibly_touch(other):
            return False
        # TODO: How is this different from is_overlapping?
        return cv2.rotatedRectangleIntersection(self.box, other.box)[0] != cv2.INTERSECT_NONE

    def ensure_min_dimension(self, min_width: int, min_height: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (max(self.box[1][0], min_width), max(self.box[1][1], min_height)),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_thicker(self, thickness: int) -> "RotatedBoundingBox":
        if thickness <= 0:
            return self
        # We tried to move the center by int(thickness / 2), however this gave much worse results
        # for some examples
        # That's possibly a case of an ill defined function, but downstream code depends on the
        # behavior which we have today
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0] + thickness, self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def move_to_x_horizontal_by(self, x_delta: int) -> "RotatedBoundingBox":
        new_x = self.center[0] + x_delta
        return RotatedBoundingBox(
            ((new_x, self.center[1]), self.box[1], self.box[2]), self.contours, self.debug_id
        )

    def make_box_taller(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_taller_keep_center(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1] - thickness // 2),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def get_center_extrapolated(self, x: float) -> float:
        return (x - self.box[0][0]) * np.tan(self.box[2] / 180 * np.pi) + self.box[0][1]

    def is_overlapping_extrapolated(self, other: "RotatedBoundingBox", unit_size: float) -> bool:
        # Pick left and right by x-coordinate of the first box corner
        if self.center[0] > other.center[0]:
            left, right = other, self
        else:
            left, right = self, other

        lx, ly = left.center
        rx, ry = right.center
        center_x = (lx + rx) * 0.5

        tolerance = constants.tolerance_for_staff_line_detection(unit_size)
        max_gap = constants.max_line_gap_size(unit_size)

        if center_x - lx - left._half_w > max_gap or rx - center_x - right._half_w > max_gap:
            return False

        left_y = (center_x - lx) * left._tan_angle + ly
        right_y = (center_x - rx) * right._tan_angle + ry

        return abs(left_y - right_y) <= tolerance


class BoundingEllipse(AngledBoundingBox):
    def __init__(self, box: cvt.RotatedRect, contours: cvt.MatLike, debug_id: int = 0):
        super().__init__(
            box,
            contours,
            cv2.ellipse2Poly(
                (int(box[0][0]), int(box[0][1])),
                (int(box[1][0] / 2), int(box[1][1] / 2)),
                int(box[2]),
                0,
                360,
                1,
            ),
            debug_id,
        )

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (0, 0, 255)) -> None:
        cv2.ellipse(img, self.box, color=color, thickness=2)

    def make_box_thicker(self, thickness: int) -> "BoundingEllipse":
        return BoundingEllipse(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0] + thickness, self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )

    def make_box_taller(self, thickness: int) -> "RotatedBoundingBox":
        return RotatedBoundingBox(
            (
                (self.box[0][0], self.box[0][1]),
                (self.box[1][0], self.box[1][1] + thickness),
                self.box[2],
            ),
            self.contours,
            self.debug_id,
        )


def _has_box_valid_size(box: cvt.RotatedRect) -> bool:
    return (
        not math.isnan(box[1][0]) and not math.isnan(box[1][1]) and box[1][0] > 0 and box[1][1] > 0
    )


def create_rotated_bounding_boxes(
    img: NDArray,
    skip_merging: bool = False,
    min_size: tuple[int, int] | None = None,
    max_size: tuple[int, int] | None = None,
    thicken_boxes: int | None = None,
) -> list[RotatedBoundingBox]:
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[RotatedBoundingBox] = []
    for i, countour in enumerate(contours):
        fitBox = cv2.minAreaRect(countour)
        if not _has_box_valid_size(fitBox):
            continue
        box = RotatedBoundingBox(fitBox, countour, debug_id=i)
        if min_size is not None and (box.size[0] < min_size[0] or box.size[1] < min_size[1]):
            continue
        if max_size is not None:
            if max_size[0] > 0 and box.size[0] > max_size[0]:
                continue
            if max_size[1] > 0 and box.size[1] > max_size[1]:
                continue
        boxes.append(box)
    if skip_merging:
        return boxes
    if thicken_boxes is not None:
        boxes = [box.make_box_thicker(thicken_boxes) for box in boxes]
    return _get_box_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def create_rotated_bounding_box(contour: cvt.MatLike, debug_id: int) -> RotatedBoundingBox:
    box = cv2.minAreaRect(contour)
    return RotatedBoundingBox(box, contour, debug_id=debug_id)


def create_lines(
    img: NDArray,
    threshold: int = 100,
    min_line_length: int = 100,
    max_line_gap: int = 10,
    skip_merging: bool = False,
) -> list[RotatedBoundingBox]:
    lines = cv2.HoughLinesP(
        img, 1, np.pi / 180, threshold, minLineLength=min_line_length, maxLineGap=max_line_gap
    )
    if lines is None:
        return []
    boxes = []
    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]
        contour = np.array([[x1, y1], [x2, y2]])
        box = cv2.minAreaRect(contour)
        if box[1][0] > box[1][1]:
            boxes.append(RotatedBoundingBox(box, contour, debug_id=i))
    if skip_merging:
        return boxes
    return _get_box_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def create_bounding_ellipses(
    img: NDArray,
    skip_merging: bool = False,
    min_size: tuple[int, int] | None = None,
    max_size: tuple[int, int] | None = None,
) -> list[BoundingEllipse]:
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for i, countour in enumerate(contours):
        min_length_to_fit_ellipse = 5  # this is a requirement by opencv
        if len(countour) < min_length_to_fit_ellipse:
            continue
        fitBox = cv2.fitEllipse(countour)
        if not _has_box_valid_size(fitBox):
            continue
        box = BoundingEllipse(fitBox, countour, debug_id=i)
        if min_size is not None and (box.size[0] < min_size[0] or box.size[1] < min_size[1]):
            continue
        if max_size is not None and (box.size[0] > max_size[0] or box.size[1] > max_size[1]):
            continue
        boxes.append(box)
    if skip_merging:
        return boxes
    return _get_ellipse_for_whole_group(merge_overlaying_bounding_boxes(boxes))


def _get_ellipse_for_whole_group(groups: list[list[AngledBoundingBox]]) -> list[BoundingEllipse]:
    result = []
    for group in groups:
        complete_contour = np.concatenate([box.contours for box in group])
        box = cv2.minAreaRect(complete_contour)
        result.append(BoundingEllipse(box, complete_contour))
    return result


def _get_box_for_whole_group(groups: list[list[AngledBoundingBox]]) -> list[RotatedBoundingBox]:
    result = []
    for group in groups:
        complete_contour = np.concatenate([box.contours for box in group])
        box = cv2.minAreaRect(complete_contour)
        result.append(RotatedBoundingBox(box, complete_contour))
    return result


class UnionFind:
    def __init__(self, n: int):
        self.parent: list[int] = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        rootX = self.find(x)
        rootY = self.find(y)

        if rootX != rootY:
            # Union by rank to keep the tree flat
            if self.rank[rootX] > self.rank[rootY]:
                self.parent[rootY] = rootX
            elif self.rank[rootX] < self.rank[rootY]:
                self.parent[rootX] = rootY
            else:
                self.parent[rootY] = rootX
                self.rank[rootX] += 1


_BoxT = TypeVar("_BoxT", bound=AngledBoundingBox)


def filter_non_overlapping(boxes: Sequence[_BoxT], obstacles: Sequence[AnyPolygon]) -> list[_BoxT]:
    """Return boxes that do not overlap any obstacle, using vectorized AABB pruning."""
    if not boxes:
        return []
    if not obstacles:
        return list(boxes)
    if not all(o._aabb is not None for o in obstacles):
        return [b for b in boxes if not any(b.is_overlapping(o) for o in obstacles)]

    aabbs = np.array([o._aabb for o in obstacles], dtype=np.float64)
    ox1 = aabbs[:, 0]
    oy1 = aabbs[:, 1]
    ox2 = aabbs[:, 2]
    oy2 = aabbs[:, 3]
    result: list[_BoxT] = []
    for box in boxes:
        if box._aabb is None:
            if not any(box.is_overlapping(o) for o in obstacles):
                result.append(box)
            continue
        ax1, ay1, ax2, ay2 = box._aabb
        cands = np.flatnonzero((ax2 >= ox1) & (ox2 >= ax1) & (ay2 >= oy1) & (oy2 >= ay1))
        if not any(box.is_overlapping(obstacles[int(idx)]) for idx in cands):
            result.append(box)
    return result


class TouchFilter:
    """
    Vectorized AABB touch filter: returns indices of boxes whose axis-aligned bounding
    boxes overlap `box`. Exact polygon overlap checks must follow.
    """

    def __init__(self, boxes: Sequence[AngledBoundingBox]):
        self._n = len(boxes)
        self._has_aabb = self._n > 0 and all(box._aabb is not None for box in boxes)
        if self._has_aabb:
            aabbs = np.array([box._aabb for box in boxes], dtype=np.float64)
            self.x1 = aabbs[:, 0]
            self.y1 = aabbs[:, 1]
            self.x2 = aabbs[:, 2]
            self.y2 = aabbs[:, 3]
        else:
            self.centers = np.array([box.box[0] for box in boxes], dtype=np.float64).reshape(-1, 2)
            self.major_axes = np.array([max(box.box[1]) for box in boxes], dtype=np.float64)

    def candidates(self, box: AngledBoundingBox, start: int = 0) -> NDArray:
        if start >= self._n:
            return np.empty(0, dtype=np.intp)
        if self._has_aabb:
            if box._aabb is None:
                return np.arange(start, self._n, dtype=np.intp)
            ax1, ay1, ax2, ay2 = box._aabb
            mask = (
                (ax2 >= self.x1[start:])
                & (self.x2[start:] >= ax1)
                & (ay2 >= self.y1[start:])
                & (self.y2[start:] >= ay1)
            )
            return np.flatnonzero(mask) + start
        distances = np.hypot(*(self.centers[start:] - box.box[0]).T)
        limit = self.major_axes[start:] + max(box.box[1]) + 1
        return np.flatnonzero(distances <= limit) + start


def merge_overlaying_bounding_boxes(
    boxes: Sequence[AngledBoundingBox],
) -> list[list[AngledBoundingBox]]:
    n = len(boxes)
    uf = UnionFind(n)
    touch_filter = TouchFilter(boxes)
    for i in range(n - 1):
        for j in touch_filter.candidates(boxes[i], i + 1):
            if uf.find(i) != uf.find(j) and boxes[i].is_overlapping(boxes[j]):
                uf.union(i, int(j))

    merged_groups: dict[int, list[AngledBoundingBox]] = {}
    for i in range(n):
        merged_groups.setdefault(uf.find(i), []).append(boxes[i])
    return list(merged_groups.values())
