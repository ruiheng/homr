from abc import abstractmethod
from bisect import bisect_left
from collections.abc import Callable
from enum import Enum

import cv2
import numpy as np
from typing_extensions import Self

from homr import constants
from homr.bounding_boxes import (
    AngledBoundingBox,
    BoundingBox,
    BoundingEllipse,
    DebugDrawable,
    RotatedBoundingBox,
)
from homr.type_definitions import NDArray


class InputPredictions:
    def __init__(
        self,
        original: NDArray,
        preprocessed: NDArray,
        notehead: NDArray,
        symbols: NDArray,
        staff: NDArray,
        clefs_keys: NDArray,
        stems_rest: NDArray,
    ) -> None:
        self.original = original
        self.preprocessed = preprocessed
        self.notehead = notehead
        self.symbols = symbols
        self.staff = staff
        self.stems_rest = stems_rest
        self.clefs_keys = clefs_keys


class SymbolOnStaff(DebugDrawable):
    def __init__(self, center: tuple[float, float]) -> None:
        self.center = center

    @abstractmethod
    def copy(self) -> Self:
        pass

    def transform_coordinates(
        self, transformation: Callable[[tuple[float, float]], tuple[float, float]]
    ) -> Self:
        copy = self.copy()
        copy.center = transformation(self.center)
        return copy


class Accidental(SymbolOnStaff):
    def __init__(self, box: BoundingBox, position: int) -> None:
        super().__init__(box.center)
        self.box = box
        self.position = position

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        self.box.draw_onto_image(img, color)
        cv2.putText(
            img,
            "accidental-" + str(self.position),
            (int(self.box.box[0]), int(self.box.box[1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
            cv2.LINE_AA,
        )

    def __str__(self) -> str:
        return "Accidental(" + str(self.center) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "Accidental":
        return Accidental(self.box, self.position)


class Rest(SymbolOnStaff):
    def __init__(self, box: BoundingBox) -> None:
        super().__init__(box.center)
        self.box = box
        self.has_dot = False

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        self.box.draw_onto_image(img, color)
        cv2.putText(
            img,
            "rest",
            (int(self.box.box[0]), int(self.box.box[1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
            cv2.LINE_AA,
        )

    def __str__(self) -> str:
        return "Rest(" + str(self.center) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "Rest":
        return Rest(self.box)


class StemDirection(Enum):
    UP = 1
    DOWN = 2


class NoteHeadType(Enum):
    HOLLOW = 1
    SOLID = 2

    def __str__(self) -> str:
        if self == NoteHeadType.HOLLOW:
            return "O"
        elif self == NoteHeadType.SOLID:
            return "*"
        else:
            raise Exception("Unknown NoteHeadType")


note_names = ["C", "D", "E", "F", "G", "A", "B"]


class Note(SymbolOnStaff):
    def __init__(
        self,
        box: BoundingEllipse,
        position: int,
        stem: RotatedBoundingBox | None,
        stem_direction: StemDirection | None,
    ):
        super().__init__(box.center)
        self.box = box
        self.position = position
        self.has_dot = False
        self.stem = stem
        self.stem_direction = stem_direction
        self.beams: list[RotatedBoundingBox] = []
        self.flags: list[RotatedBoundingBox] = []

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        self.box.draw_onto_image(img, color)
        dot_string = "." if self.has_dot else ""
        cv2.putText(
            img,
            "note" + dot_string + str(self.position),
            (int(self.box.center[0]), int(self.box.center[1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
            cv2.LINE_AA,
        )
        if self.stem is not None:
            self.stem.draw_onto_image(img, color)
        for beam in self.beams:
            beam.draw_onto_image(img, color)
        for flag in self.flags:
            flag.draw_onto_image(img, color)

    def __str__(self) -> str:
        return "Note(" + str(self.center) + ", " + str(self.position) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "Note":
        return Note(self.box, self.position, self.stem, self.stem_direction)


class BarLine(SymbolOnStaff):
    def __init__(self, box: RotatedBoundingBox, center: tuple[float, float] | None = None):
        super().__init__(box.center if center is None else center)
        self.box = box

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        self.box.draw_onto_image(img, color)

    def __str__(self) -> str:
        return "BarLine(" + str(self.center) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "BarLine":
        return BarLine(self.box, self.center)


class Clef(SymbolOnStaff):
    def __init__(self, box: BoundingBox):
        super().__init__(box.center)
        self.box = box

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        self.box.draw_onto_image(img, color)
        cv2.putText(
            img,
            "clef",
            (self.box.box[0], self.box.box[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
            cv2.LINE_AA,
        )

    def __str__(self) -> str:
        return "Clef(" + str(self.center) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "Clef":
        return Clef(self.box)


class StaffPoint:
    def __init__(self, x: float, y: list[float], angle: float):
        if len(y) % constants.number_of_lines_on_a_staff != 0:
            raise Exception("A staff must consist of 5, 10, ... lines")
        self.x = x
        self.y = y
        self.angle = angle
        self.average_unit_size = np.mean(np.diff(y))

    def merge(self, other: "StaffPoint") -> "StaffPoint":
        if abs(self.x - other.x) > 1e-3:
            raise ValueError("Can't merge points at different positions")
        y = []
        y.extend(self.y)
        y.extend(other.y)
        angle = (self.angle + other.angle) / 2
        return StaffPoint(self.x, sorted(y), angle)

    def find_position_in_unit_sizes(self, box: AngledBoundingBox) -> int:
        center = box.center
        idx_of_closest_y = int(np.argmin(np.abs([y_value - center[1] for y_value in self.y])))
        distance = self.y[idx_of_closest_y] - center[1]
        distance_in_unit_sizes = round(2 * distance / self.average_unit_size)
        position = 2 * (len(self.y) - idx_of_closest_y) + distance_in_unit_sizes - 1
        return position

    def transform_coordinates(
        self, transformation: Callable[[tuple[float, float]], tuple[float, float]]
    ) -> "StaffPoint":
        xy = [transformation((self.x, y_value)) for y_value in self.y]
        average_x = np.mean([x for x, _ in xy])
        return StaffPoint(float(average_x), [y for _, y in xy], self.angle)

    def __str__(self) -> str:
        return "P(" + str(self.x) + "," + str(self.y[2]) + ")"

    def __repr__(self) -> str:
        return str(self)


class Staff(DebugDrawable):
    def __init__(self, grid: list[StaffPoint]):
        self.grid = grid
        self.min_x = grid[0].x
        self.max_x = grid[-1].x
        self.min_y = min([min(p.y) for p in grid])
        self.max_y = max([max(p.y) for p in grid])
        self.average_unit_size = np.median([p.average_unit_size for p in grid])
        self.symbols: list[SymbolOnStaff] = []
        self.is_grandstaff = False
        self.grandstaff_prob = 1.0
        self._y_tolerance = constants.max_number_of_ledger_lines * self.average_unit_size
        self._grid_xs: list[float] = [p.x for p in grid]
        self._grid_sorted: bool = all(
            self._grid_xs[i] <= self._grid_xs[i + 1] for i in range(len(self._grid_xs) - 1)
        )

    def is_on_staff_zone(self, item: AngledBoundingBox) -> bool:
        point = self.get_at(item.center[0])
        if point is None:
            return False
        if (
            item.center[1] > point.y[-1] + self._y_tolerance
            or item.center[1] < point.y[0] - self._y_tolerance
        ):
            return False
        return True

    def merge(self, other: "Staff") -> "Staff":
        """Merge two vertically paired staffs into a grand staff across their full x union.

        When line tracking truncates one staff early (e.g., dense beams or ledger lines),
        its missing x-end is extrapolated from its endpoint while following the sibling
        staff's vertical curvature so neither half of the grand staff is cropped.
        """
        wider, narrower = (
            (self, other)
            if (self.max_x - self.min_x) >= (other.max_x - other.min_x)
            else (other, self)
        )
        extra_xs = [
            p.x for p in narrower.grid if p.x < wider.min_x - 1.0 or p.x > wider.max_x + 1.0
        ]
        xs = np.array(sorted([*(p.x for p in wider.grid), *extra_xs]), dtype=float)

        ys_a, ang_a = _sample_staff_with_sibling(self, other, xs)
        ys_b, ang_b = _sample_staff_with_sibling(other, self, xs)
        grid = [
            StaffPoint(
                float(xs[k]),
                sorted([*ys_a[k].tolist(), *ys_b[k].tolist()]),
                float((ang_a[k] + ang_b[k]) / 2.0),
            )
            for k in range(len(xs))
        ]
        result = Staff(grid)
        result.symbols.extend(self.symbols)
        result.symbols.extend(other.symbols)
        result.is_grandstaff = True
        return result

    def split(self) -> tuple["Staff", "Staff"] | None:
        """
        Inverse of merge: splits a grand staff into its upper and lower staff.
        """
        lines = constants.number_of_lines_on_a_staff
        grid = [p for p in self.grid if len(p.y) == 2 * lines]
        if len(grid) == 0:
            return None
        upper = Staff([StaffPoint(p.x, p.y[:lines], p.angle) for p in grid])
        lower = Staff([StaffPoint(p.x, p.y[lines:], p.angle) for p in grid])
        boundary = float(np.median([(p.y[lines - 1] + p.y[lines]) / 2 for p in grid]))
        for symbol in self.symbols:
            (upper if symbol.center[1] < boundary else lower).add_symbol(symbol)
        return upper, lower

    def add_symbol(self, symbol: SymbolOnStaff) -> None:
        self.symbols.append(symbol)

    def get_at(self, x: float) -> StaffPoint | None:
        if not self.grid:
            return None
        if self._grid_sorted:
            idx = bisect_left(self._grid_xs, x)
            if idx == 0:
                closest_point = self.grid[0]
            elif idx >= len(self.grid):
                closest_point = self.grid[-1]
            else:
                left = self.grid[idx - 1]
                right = self.grid[idx]
                closest_point = left if abs(left.x - x) <= abs(right.x - x) else right
        else:
            closest_point = min(self.grid, key=lambda p: abs(p.x - x))
        if abs(closest_point.x - x) > constants.staff_position_tolerance:
            return None
        return closest_point

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        if len(self.grid) == 0:
            return
        for i in range(len(self.grid[0].y)):
            for j in range(len(self.grid) - 1):
                p1 = self.grid[j]
                p2 = self.grid[j + 1]
                cv2.line(
                    img, (int(p1.x), int(p1.y[i])), (int(p2.x), int(p2.y[i])), color, thickness=2
                )

    def get_notes(self) -> list[Note]:
        result = []
        for symbol in self.symbols:
            if isinstance(symbol, Note):
                result.append(symbol)
        return result

    def with_grid(
        self,
        grid: list[StaffPoint],
        *,
        symbols: list[SymbolOnStaff] | None = None,
    ) -> "Staff":
        """Create a derived Staff with a new grid while preserving all staff metadata."""
        derived = Staff(grid)
        derived.symbols = list(self.symbols) if symbols is None else symbols
        derived.is_grandstaff = self.is_grandstaff
        derived.grandstaff_prob = self.grandstaff_prob
        return derived

    def extend_to_x_range(self, min_x: int, max_x: int) -> "Staff":
        grid = self.grid.copy()

        if min_x >= 0 and min_x < grid[0].x:
            grid.insert(0, StaffPoint(min_x, grid[0].y, grid[0].angle))
        if max_x >= 0 and max_x > grid[-1].x:
            grid.append(StaffPoint(max_x, grid[-1].y, grid[-1].angle))

        return self.with_grid(grid)

    def __str__(self) -> str:
        return "Staff(" + str.join(", ", [str(s) for s in self.symbols]) + ")"

    def __repr__(self) -> str:
        return str(self)

    def copy(self) -> "Staff":
        return self.with_grid(list(self.grid), symbols=[])

    def transform_coordinates(
        self,
        transformation: Callable[[tuple[float, float]], tuple[float, float]],
        *,
        batch_transformation: Callable[[NDArray], NDArray] | None = None,
    ) -> "Staff":
        if batch_transformation is not None:
            grid_lengths = [len(p.y) for p in self.grid]
            coords: list[tuple[float, float]] = [(p.x, y_val) for p in self.grid for y_val in p.y]
            grid_total = len(coords)
            coords.extend(s.center for s in self.symbols)
            transformed = (
                batch_transformation(np.asarray(coords, dtype=np.float64))
                if coords
                else np.empty((0, 2), dtype=np.float64)
            )
            new_grid: list[StaffPoint] = []
            offset = 0
            for point, length in zip(self.grid, grid_lengths, strict=True):
                seg = transformed[offset : offset + length]
                offset += length
                avg_x = float(np.mean(seg[:, 0])) if length > 0 else float(point.x)
                new_grid.append(StaffPoint(avg_x, seg[:, 1].tolist(), point.angle))
            new_symbols: list[SymbolOnStaff] = []
            for idx, symbol in enumerate(self.symbols):
                sym_copy = symbol.copy()
                pt = transformed[grid_total + idx]
                sym_copy.center = (float(pt[0]), float(pt[1]))
                new_symbols.append(sym_copy)
            return self.with_grid(new_grid, symbols=new_symbols)

        return self.with_grid(
            [point.transform_coordinates(transformation) for point in self.grid],
            symbols=[symbol.transform_coordinates(transformation) for symbol in self.symbols],
        )


def _sample_staff_with_sibling(
    staff: Staff, sibling: Staff, xs: NDArray
) -> tuple[NDArray, NDArray]:
    """Interpolate staff line y-positions and angles on `xs`, tracking `sibling` beyond ends."""
    s_xs = np.array([p.x for p in staff.grid], dtype=float)
    s_ys = np.array([p.y for p in staff.grid], dtype=float)
    s_ang = np.array([p.angle for p in staff.grid], dtype=float)

    sib_xs = np.array([p.x for p in sibling.grid], dtype=float)
    sib_center = np.array([(p.y[0] + p.y[-1]) / 2.0 for p in sibling.grid], dtype=float)
    sib_ang = np.array([p.angle for p in sibling.grid], dtype=float)

    sib_at_xs = np.interp(xs, sib_xs, sib_center)
    left_delta = sib_at_xs - float(np.interp(s_xs[0], sib_xs, sib_center))
    right_delta = sib_at_xs - float(np.interp(s_xs[-1], sib_xs, sib_center))
    below = xs < s_xs[0]
    above = xs > s_xs[-1]

    ys = np.empty((len(xs), s_ys.shape[1]), dtype=float)
    for line in range(s_ys.shape[1]):
        base = np.interp(xs, s_xs, s_ys[:, line])
        ys[:, line] = np.where(below, base + left_delta, np.where(above, base + right_delta, base))

    angles = np.where(below | above, np.interp(xs, sib_xs, sib_ang), np.interp(xs, s_xs, s_ang))
    return ys, angles


class MultiStaff(DebugDrawable):
    """
    A grand staff or a staff with multiple voices.
    """

    def __init__(
        self,
        staffs: list[Staff],
        connections: list[RotatedBoundingBox],
        certain: bool = False,
        separate_after: bool = False,
    ) -> None:
        self.staffs = sorted(staffs, key=lambda s: s.min_y)
        self.connections = connections
        # The staff relation model is sure that the staffs of this system belong together
        self.certain = certain
        # The staff relation model is sure that this system is separate from the next one
        self.separate_after = separate_after

    def merge(self, other: "MultiStaff") -> "MultiStaff":
        unique_staffs = []
        unique_connections = []
        for staff in self.staffs + other.staffs:
            if staff not in unique_staffs:
                unique_staffs.append(staff)
        for connection in self.connections + other.connections:
            if connection not in unique_connections:
                unique_connections.append(connection)
        return MultiStaff(unique_staffs, unique_connections)

    def break_apart(self) -> list["MultiStaff"]:
        return [MultiStaff([staff], []) for staff in self.staffs]

    def draw_onto_image(self, img: NDArray, color: tuple[int, int, int] = (255, 0, 0)) -> None:
        for staff in self.staffs:
            staff.draw_onto_image(img, color)
        for connection in self.connections:
            connection.draw_onto_image(img, color)
