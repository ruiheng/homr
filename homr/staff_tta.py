"""
Self-checking Test-Time Augmentation (TTA) for anomalous staffs.

The default TrOMR preprocessing path works cleanly on >90% of staffs, and globally
altering crop margins, aspect ratio, or stroke thickness shifts clean inputs out of
the model's training distribution. Instead, this module evaluates each staff after
the standard first pass using the page's inferred meter (measure duration conservation
and grand-staff hand agreement). Only staffs that exhibit rhythmic anomalies are
re-parsed with complementary preprocessing views, and a candidate replaces the
baseline strictly when it passes structural guards (measure count, note count,
clefs, dual-staff preservation) and strictly reduces anomalies.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import cv2
import numpy as np

from homr import constants
from homr.debug import Debug
from homr.image_utils import crop_image_and_return_new_top
from homr.model import MultiStaff, Staff
from homr.music_xml.tokens import (
    SymbolChord,
    TimeSignature,
    _measure_target_lengths,
    _pure_position_durations,
    _split_measures,
    reconcile_time_signature_tokens,
    split_mixed_chords,
    time_signature_length,
)
from homr.point_mapping import PointMapping, chain, undo_crop, undo_resize
from homr.simple_logging import eprint
from homr.staff_dewarping import dewarp_staff_image
from homr.staff_regions import StaffRegions
from homr.transformer.configs import default_config
from homr.transformer.decoder_inference import DecoderSnapshot, DecodeTraceStep
from homr.transformer.vocabulary import (
    EncodedSymbol,
    is_barline_or_repeat,
    remove_duplicated_symbols,
    sort_token_chords,
)
from homr.triplet_restoration import restore_unmarked_triplets
from homr.type_definitions import NDArray

_TR_OMR_MAX_HEIGHT = default_config.max_height
_TR_OMR_MAX_WIDTH = default_config.max_width
_STRAIGHT_STAFF_DRIFT_PX = 3.0
_MAX_TTA_STAFFS_PER_PAGE = 6
_KV_SNAPSHOT_MARGIN_THRESHOLD = 0.75
_KV_MIN_ALT_PROB = 0.06
_KV_MAX_SNAPSHOTS = 16
_KV_MAX_BRANCHES_PER_STAFF = 6
_KV_MAX_BRANCHES_PER_BAR = 3
_KV_BARLINE_X_TOLERANCE_PX = 40.0
_BEAM_MAX_BARS_PER_STAFF = 2
_BEAM_MAX_ORIG_BAR_LEN = 48
_BEAM_WIDTH = 4
_BEAM_MAX_COMPLETED = 6
_BEAM_MARGIN_THRESHOLD = 0.70
_BEAM_MIN_ALT_PROB = 0.08
_BEAM_MIN_AMBIGUOUS_STEPS = 1


@dataclass(frozen=True)
class StaffTtaSpec:
    """Preprocessing specification for one TTA retry view."""

    name: str
    margin_mult_true: float
    h_stretch: float = 1.0
    erode_ink: int = 0
    use_raw_gray: bool = False


DEFAULT_TTA_SPECS: tuple[StaffTtaSpec, ...] = (
    # View 1: recover wasted horizontal canvas width on grand staffs (using true
    # intra-staff unit size instead of inter-staff gap inflated average_unit_size)
    # with gentle horizontal stretch and anti-aliased INTER_AREA downsampling.
    StaffTtaSpec(
        name="wide_area",
        margin_mult_true=5.0,
        h_stretch=1.20,
        erode_ink=0,
        use_raw_gray=False,
    ),
    # View 2: 1px ink thinning on un-CLAHE'd grayscale + wider canvas, separating
    # thick beams touching staff lines and tightly packed grace/chord heads.
    StaffTtaSpec(
        name="thin_wide_area",
        margin_mult_true=5.0,
        h_stretch=1.15,
        erode_ink=1,
        use_raw_gray=True,
    ),
)


@dataclass(frozen=True)
class StaffScore:
    """Objective rhythm/structure quality metrics for one staff's symbols."""

    bad_total: int
    non_binary: int
    hand_mismatch: int
    bad_upper: int
    measure_count: int
    pitched_notes: int
    has_lower_notes: bool
    leading_clefs: tuple[str, ...]
    has_oversized_bar: bool
    anomalous_bars: tuple[int, ...] = ()

    def rank_key(self) -> tuple[int, int, int, int]:
        return (self.bad_total, self.non_binary, self.hand_mismatch, self.bad_upper)

    def is_clean(self) -> bool:
        return self.bad_total == 0 and self.non_binary == 0 and self.hand_mismatch == 0


def _rhythmic_token_kind(token: str) -> str | None:
    if token.startswith("note_"):
        return "note"
    if token.startswith("rest_") and not token.endswith("m") and "G" not in token:
        return "rest"
    if token == "chord":
        return "chord"
    return None


def is_rhythmic_branch_token(token: str) -> bool:
    """True for rhythm/chord tokens safe to explore during KV-cache branching.

    Excludes non-rhythmic markings (dynamics, octave shifts, voltas, clefs, key/time
    signatures), multirests, grace rests, and barlines so branching never perturbs
    measure structure or decoder state via unrelated ornament flips.
    """
    return _rhythmic_token_kind(token) is not None


def is_compatible_rhythmic_branch(src_rhythm: str, dst_rhythm: str) -> bool:
    """True when forcing `dst_rhythm` at a step whose greedy top-1 is `src_rhythm`
    has valid parallel auxiliary heads (pitch/lift/articulation/slur/position).

    - Same-kind transitions (`note_* -> note_*`, `rest_* -> rest_*`): valid directly.
    - `note_* -> rest_*` / `chord`, `rest_* -> chord`: valid once auxiliary heads are
      coerced to `empty` / `nonote` in `ScoreDecoder._decode_step_symbol`.
    - `rest_*`/`chord -> note_*` and `chord -> rest_*`: disallowed because the parallel
      pitch/position heads were trained to predict `empty`/`nonote` rather than a real
      notehead pitch or staff position.
    """
    src_kind = _rhythmic_token_kind(src_rhythm)
    dst_kind = _rhythmic_token_kind(dst_rhythm)
    if src_kind is None or dst_kind is None:
        return False
    if src_kind == dst_kind:
        return True
    if src_kind == "note" and dst_kind in ("rest", "chord"):
        return True
    return src_kind == "rest" and dst_kind == "chord"


def true_unit_size(staff: Staff) -> float:
    """True intra-staff interline spacing, excluding grand-staff inter-staff gap."""
    lines = constants.number_of_lines_on_a_staff
    diffs: list[float] = []
    for point in staff.grid:
        y = point.y
        if len(y) >= lines and len(y) % lines == 0:
            for start in range(0, len(y), lines):
                diffs.extend(float(d) for d in np.diff(y[start : start + lines]))
        elif len(y) > 1:
            diffs.extend(float(d) for d in np.diff(y))
    if not diffs:
        return float(staff.average_unit_size)
    return float(np.median(diffs))


def is_staff_nearly_straight(staff: Staff, max_drift_px: float = _STRAIGHT_STAFF_DRIFT_PX) -> bool:
    """True when staff vertical drift across x is small enough to skip affine dewarp."""
    if len(staff.grid) < 2:
        return True
    mid_ys = [float(p.y[2]) for p in staff.grid if len(p.y) >= 3]
    if len(mid_ys) < 2:
        return True
    return (max(mid_ys) - min(mid_ys)) <= max_drift_px


def _canvas_dimensions(height: int, eff_width: int) -> tuple[int, int]:
    ratio = float(_TR_OMR_MAX_HEIGHT) / _TR_OMR_MAX_WIDTH
    if height / max(1, eff_width) > ratio:
        w = max(1, int(eff_width / height * _TR_OMR_MAX_HEIGHT))
        return min(_TR_OMR_MAX_WIDTH, w), _TR_OMR_MAX_HEIGHT
    h = max(1, int(height / max(1, eff_width) * _TR_OMR_MAX_WIDTH))
    return _TR_OMR_MAX_WIDTH, min(_TR_OMR_MAX_HEIGHT, h)


def _remove_edge_black_contours(gray: NDArray, unit_size: float) -> NDArray:
    _, thresh = cv2.threshold(gray, 97, 255, cv2.THRESH_BINARY)
    thresh = 255 - thresh
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    threshold = constants.black_spot_removal_threshold(unit_size)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < threshold or h < threshold:
            continue
        if not (x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]):
            continue
        if float(np.mean(thresh[y : y + h, x : x + w])) < 127:
            continue
        gray[y : y + h, x : x + w] = 255
    return gray


def _extract_raw_gray(debug: Debug, preprocessed: NDArray) -> NDArray | None:
    orig = getattr(debug, "original_image", None)
    if orig is None or not isinstance(orig, np.ndarray):
        return None
    if orig.shape[:2] != preprocessed.shape[:2]:
        return None
    if orig.ndim == 2:
        return orig
    if orig.ndim == 3 and orig.shape[2] == 3:
        return cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    if orig.ndim == 3 and orig.shape[2] == 1:
        return orig[:, :, 0]
    return None


def prepare_staff_variant(
    debug: Debug,
    index: int,
    staff: Staff,
    image: NDArray,
    raw_gray: NDArray | None,
    regions: StaffRegions,
    spec: StaffTtaSpec,
) -> tuple[NDArray, Staff, PointMapping]:
    """Build an alternate TrOMR canvas for `staff` with exact coordinate mappings."""
    src_img = raw_gray if (spec.use_raw_gray and raw_gray is not None) else image
    tu = true_unit_size(staff)
    margin_mult = spec.margin_mult_true if staff.is_grandstaff else max(4.0, spec.margin_mult_true)
    x_min = int(round(staff.min_x - 2.0 * tu))
    x_max = int(round(staff.max_x + 2.0 * tu))
    y_min = int(
        round(
            max(
                staff.min_y - margin_mult * tu,
                regions.get_start_of_closest_staff_above(staff),
            )
        )
    )
    y_max = int(
        round(
            min(
                staff.max_y + margin_mult * tu,
                regions.get_start_of_closest_staff_below(staff),
            )
        )
    )
    img_h, img_w = src_img.shape[:2]
    x0 = max(0, min(img_w - 1, x_min))
    y0 = max(0, min(img_h - 1, y_min))
    x1 = max(x0 + 1, min(img_w, x_max))
    y1 = max(y0 + 1, min(img_h, y_max))

    reg_w = x1 - x0
    reg_h = y1 - y0
    eff_w = max(1, int(round(reg_w * spec.h_stretch)))
    canvas_w, canvas_h = _canvas_dimensions(reg_h, eff_w)
    scale_x = canvas_w / reg_w
    scale_y = canvas_h / reg_h
    interp = cv2.INTER_AREA if (scale_x < 1.0 or scale_y < 1.0) else cv2.INTER_LINEAR
    y_offset = (_TR_OMR_MAX_HEIGHT - canvas_h) // 2

    if is_staff_nearly_straight(staff):
        crop = src_img[y0:y1, x0:x1].copy()
        if spec.erode_ink > 0:
            crop = cv2.dilate(crop, np.ones((2, 2), np.uint8), iterations=spec.erode_ink)
        resized = cv2.resize(crop, (canvas_w, canvas_h), interpolation=interp)
        resized = _remove_edge_black_contours(resized, tu * scale_y)

        canvas = np.full((_TR_OMR_MAX_HEIGHT, _TR_OMR_MAX_WIDTH), 255, dtype=np.uint8)
        canvas[y_offset : y_offset + canvas_h, :canvas_w] = resized

        to_page = chain(
            undo_crop(0, -y_offset),
            undo_resize(crop.shape, (canvas_h, canvas_w)),
            undo_crop(x0, y0),
        )

        def to_staff_straight(point: tuple[float, float]) -> tuple[float, float]:
            return (point[0] - x0) * scale_x, (point[1] - y0) * scale_y + y_offset

        def to_staff_straight_batch(points: NDArray) -> NDArray:
            out = np.asarray(points, dtype=np.float64).copy()
            out[:, 0] = (out[:, 0] - x0) * scale_x
            out[:, 1] = (out[:, 1] - y0) * scale_y + y_offset
            return out

        return (
            canvas,
            staff.transform_coordinates(
                to_staff_straight, batch_transformation=to_staff_straight_batch
            ),
            to_page,
        )

    # Curved/skewed page (e.g. camera photo): keep piecewise affine dewarping.
    pad_x = max(10, int(round(10.0 / max(scale_x, 0.1))))
    pad_y = max(50, int(round(50.0 / max(scale_y, 0.1))))
    crop1, tl1 = crop_image_and_return_new_top(
        src_img, x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y
    )
    crop1 = crop1.copy()
    if spec.erode_ink > 0:
        crop1 = cv2.dilate(crop1, np.ones((2, 2), np.uint8), iterations=spec.erode_ink)
    scaled_w = max(1, int(round(crop1.shape[1] * scale_x)))
    scaled_h = max(1, int(round(crop1.shape[0] * scale_y)))
    scaled1 = cv2.resize(crop1, (scaled_w, scaled_h), interpolation=interp)
    actual_sx = scaled_w / crop1.shape[1]
    actual_sy = scaled_h / crop1.shape[0]

    def to_scaled1(point: tuple[float, float]) -> tuple[float, float]:
        return (point[0] - float(tl1[0])) * actual_sx, (point[1] - float(tl1[1])) * actual_sy

    staff_scaled = staff.transform_coordinates(to_scaled1)
    dewarp = dewarp_staff_image(scaled1, staff_scaled, index, debug)
    dewarped = dewarp.dewarp(scaled1)

    reg2_x0 = int(round((x0 - float(tl1[0])) * actual_sx))
    reg2_y0 = int(round((y0 - float(tl1[1])) * actual_sy))
    reg2_x1 = int(round((x1 - float(tl1[0])) * actual_sx))
    reg2_y1 = int(round((y1 - float(tl1[1])) * actual_sy))
    crop2, tl2 = crop_image_and_return_new_top(dewarped, reg2_x0, reg2_y0, reg2_x1, reg2_y1)
    crop2 = _remove_edge_black_contours(crop2.copy(), tu * actual_sy)
    resized = cv2.resize(crop2, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((_TR_OMR_MAX_HEIGHT, _TR_OMR_MAX_WIDTH), 255, dtype=np.uint8)
    canvas[y_offset : y_offset + canvas_h, :canvas_w] = resized

    to_page = chain(
        undo_crop(0, -y_offset),
        undo_resize(crop2.shape, (canvas_h, canvas_w)),
        undo_crop(float(tl2[0]), float(tl2[1])),
        dewarp.undewarp_point,
        undo_resize(crop1.shape, scaled1.shape),
        undo_crop(float(tl1[0]), float(tl1[1])),
    )
    post_sx = canvas_w / crop2.shape[1]
    post_sy = canvas_h / crop2.shape[0]

    def to_staff_curved(point: tuple[float, float]) -> tuple[float, float]:
        dx, dy = dewarp.dewarp_point(to_scaled1(point))
        return (dx - float(tl2[0])) * post_sx, (dy - float(tl2[1])) * post_sy + y_offset

    def to_staff_curved_batch(points: NDArray) -> NDArray:
        scaled = np.asarray(points, dtype=np.float64).copy()
        scaled[:, 0] = (scaled[:, 0] - float(tl1[0])) * actual_sx
        scaled[:, 1] = (scaled[:, 1] - float(tl1[1])) * actual_sy
        warped = dewarp.dewarp_points(scaled)
        warped[:, 0] = (warped[:, 0] - float(tl2[0])) * post_sx
        warped[:, 1] = (warped[:, 1] - float(tl2[1])) * post_sy + y_offset
        return warped

    return (
        canvas,
        staff.transform_coordinates(to_staff_curved, batch_transformation=to_staff_curved_batch),
        to_page,
    )


def _leading_clefs(symbols: list[EncodedSymbol]) -> tuple[str, ...]:
    clefs: list[str] = []
    for sym in symbols:
        if sym.rhythm.startswith(("note", "rest", "measureRest")) or is_barline_or_repeat(sym):
            break
        if sym.rhythm.startswith("clef"):
            clefs.append(sym.rhythm)
    return tuple(clefs)


def _is_whole_measure_rest_position(
    measure: list[SymbolChord], pos: str, expected: Fraction
) -> bool:
    pos_syms = [
        s
        for g in measure
        for s in g.symbols
        if s.position == pos and (s.rhythm.startswith(("note", "rest", "measureRest")))
    ]
    if not pos_syms:
        return False
    if any(s.rhythm.startswith("note") for s in pos_syms):
        return False
    if any(
        s.rhythm == "measureRest" or (s.rhythm.startswith("rest") and s.rhythm.endswith("m"))
        for s in pos_syms
    ):
        return True
    if len(pos_syms) == 1:
        r = pos_syms[0].rhythm
        if r == "rest_1":
            return True
        if r == "rest_2" and expected < Fraction(1, 2):
            return True
    return False


def _measure_barline_is_structural_split(measure: list[SymbolChord]) -> bool:
    return any(
        ("repeat" in s.rhythm or "double" in s.rhythm or "heavy" in s.rhythm)
        for g in measure
        if g.is_barline()
        for s in g.symbols
    )


def _is_binary_subdivision(value: Fraction) -> bool:
    return (value * 16).denominator == 1


def score_staff_measures(
    raw_symbols: list[EncodedSymbol],
    cleaned_measures: list[list[SymbolChord]],
    expected: Fraction,
    is_grandstaff: bool,
    *,
    is_first_staff_in_voice: bool = False,
    is_last_staff_in_voice: bool = False,
) -> StaffScore:
    """Score one staff's cleaned measures against `expected` bar length (in whole notes)."""
    pitched_notes = sum(1 for s in raw_symbols if s.rhythm.startswith("note"))
    has_lower_notes = any(
        s.rhythm.startswith("note") and s.position == "lower" for s in raw_symbols
    )
    clefs = _leading_clefs(raw_symbols)

    # Filter out non-musical leading/trailing barline-only fragments.
    musical_indices = [
        idx
        for idx, m in enumerate(cleaned_measures)
        if any(
            g.is_notes() or g.is_multi_rest() or any(s.rhythm == "measureRest" for s in g.symbols)
            for g in m
        )
    ]
    if not musical_indices or expected <= 0:
        return StaffScore(
            bad_total=0,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=len(musical_indices),
            pitched_notes=pitched_notes,
            has_lower_notes=has_lower_notes,
            leading_clefs=clefs,
            has_oversized_bar=False,
        )

    bad_upper = 0
    bad_lower = 0
    non_binary = 0
    hand_mismatch = 0
    has_oversized_bar = False
    anomalous_bars: list[int] = []
    first_mi = musical_indices[0]
    last_mi = musical_indices[-1]

    for pos_in_list, mi in enumerate(musical_indices):
        measure = cleaned_measures[mi]
        pure = _pure_position_durations(measure)
        upper = (
            expected
            if _is_whole_measure_rest_position(measure, "upper", expected)
            else pure.get("upper")
        )
        lower = (
            (
                expected
                if _is_whole_measure_rest_position(measure, "lower", expected)
                else pure.get("lower")
            )
            if is_grandstaff
            else None
        )

        prev_split = pos_in_list > 0 and _measure_barline_is_structural_split(
            cleaned_measures[musical_indices[pos_in_list - 1]]
        )
        curr_split = _measure_barline_is_structural_split(measure)
        may_be_partial = (
            (is_first_staff_in_voice and mi == first_mi)
            or (is_last_staff_in_voice and mi == last_mi)
            or prev_split
            or curr_split
        )
        if may_be_partial:
            if (
                not is_grandstaff
                and upper is not None
                and 0 < upper < expected
                and upper.denominator <= 8
            ):
                continue
            if (
                is_grandstaff
                and upper is not None
                and lower is not None
                and upper == lower
                and 0 < upper < expected
                and upper.denominator <= 8
            ):
                continue

        bar_is_bad = False
        if upper is not None and upper != expected:
            bad_upper += 1
            bar_is_bad = True
            if not _is_binary_subdivision(upper):
                non_binary += 1
            if upper >= expected * Fraction(9, 5):
                has_oversized_bar = True
        if is_grandstaff and lower is not None and lower != expected:
            bad_lower += 1
            bar_is_bad = True
            if not _is_binary_subdivision(lower):
                non_binary += 1
            if lower >= expected * Fraction(9, 5):
                has_oversized_bar = True
        if is_grandstaff and upper is not None and lower is not None and upper != lower:
            hand_mismatch += 1
            bar_is_bad = True
        if bar_is_bad:
            anomalous_bars.append(pos_in_list)

    return StaffScore(
        bad_total=bad_upper + bad_lower,
        non_binary=non_binary,
        hand_mismatch=hand_mismatch,
        bad_upper=bad_upper,
        measure_count=len(musical_indices),
        pitched_notes=pitched_notes,
        has_lower_notes=has_lower_notes,
        leading_clefs=clefs,
        has_oversized_bar=has_oversized_bar,
        anomalous_bars=tuple(anomalous_bars),
    )


def should_accept_candidate(base: StaffScore, cand: StaffScore) -> bool:
    """True iff `cand` passes structural guards and strictly improves over `base`."""
    if cand.measure_count <= 0:
        return False
    # Measure count guard: must stay identical unless baseline merged two bars
    # across a missed barline.
    if cand.measure_count != base.measure_count:
        if not (base.has_oversized_bar and cand.measure_count == base.measure_count + 1):
            return False
    # Note count guard: prevent dropping notes to artificially hit bar duration.
    if base.pitched_notes > 0:
        min_notes = max(1, int(base.pitched_notes * 0.85) - 2)
        max_notes = int(base.pitched_notes * 1.25) + 4
        if cand.pitched_notes < min_notes or cand.pitched_notes > max_notes:
            return False
    # Clef & dual-staff preservation.
    if base.leading_clefs and cand.leading_clefs != base.leading_clefs:
        return False
    if base.has_lower_notes and not cand.has_lower_notes:
        return False
    # Strict improvement on primary anomaly counts: require strictly fewer bad
    # voice-measures, or equal bad count with strictly fewer non-binary tuplet
    # duration residuals (never swap on a tie or trade one hand for the other).
    if cand.bad_total > base.bad_total:
        return False
    return (
        cand.bad_total < base.bad_total or cand.non_binary < base.non_binary
    ) and cand.rank_key() < base.rank_key()


def _clean_voice_and_split_by_staff(
    staff_entries: list[tuple[int, int, list[EncodedSymbol]]],
    inherited_length: Fraction | None,
) -> tuple[dict[tuple[int, int], list[list[SymbolChord]]], dict[tuple[int, int], Fraction]]:
    """Run page-level cleanup on one voice; return per-staff measures & expected length."""
    combined: list[EncodedSymbol] = []
    for _, _, syms in staff_entries:
        combined.extend(syms)
        combined.append(EncodedSymbol("newline"))
    cleaned = restore_unmarked_triplets(
        reconcile_time_signature_tokens(remove_duplicated_symbols(combined))
    )
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(cleaned)])
    measures = _split_measures(groups)
    targets = _measure_target_lengths(measures, inherited_length)

    # Attribute each measure to the staff index where it ends (splitting on newline tokens).
    per_staff_measures: dict[tuple[int, int], list[list[SymbolChord]]] = {
        (si, pos): [] for si, pos, _ in staff_entries
    }
    per_staff_targets: dict[tuple[int, int], set[Fraction]] = {
        (si, pos): set() for si, pos, _ in staff_entries
    }
    staff_cursor = 0
    for measure, target in zip(measures, targets, strict=True):
        # A measure can start with a `newline` emitted at the end of the previous staff.
        # Advance the cursor whenever a leading newline precedes the measure's content.
        has_content = False
        trailing_newlines = 0
        for group in measure:
            if group.rhythm == "newline":
                if not has_content:
                    staff_cursor = min(staff_cursor + 1, len(staff_entries) - 1)
                else:
                    trailing_newlines += 1
            else:
                has_content = True
        if staff_cursor < len(staff_entries):
            key = (staff_entries[staff_cursor][0], staff_entries[staff_cursor][1])
            per_staff_measures[key].append(measure)
            if target > 0:
                per_staff_targets[key].add(target)
        if trailing_newlines > 0:
            staff_cursor = min(staff_cursor + trailing_newlines, len(staff_entries) - 1)

    expected_by_staff: dict[tuple[int, int], Fraction] = {}
    for key, tset in per_staff_targets.items():
        # Only assign an expected length when the entire staff shares one uniform meter.
        if len(tset) == 1:
            expected_by_staff[key] = next(iter(tset))
    return per_staff_measures, expected_by_staff


RecognizeStaffFn = Callable[
    [int, Staff, NDArray, Staff, PointMapping],
    list[EncodedSymbol],
]

RecognizeStaffBatchFn = Callable[
    [list[tuple[int, Staff, NDArray, Staff, PointMapping]]],
    list[list[EncodedSymbol]],
]

BeamBarFn = Callable[
    [DecoderSnapshot, int, float | None],
    list[tuple[float, list[EncodedSymbol]]],
]


@dataclass
class KvTraceSession:
    """One traced greedy pass with KV snapshots for 1-step branching and bar beam search."""

    raw_symbols: list[EncodedSymbol]
    trace: list[DecodeTraceStep]
    snapshots: dict[int, DecoderSnapshot]
    branch_fn: Callable[[DecoderSnapshot, int, int | None], list[EncodedSymbol]]
    bar_start_snapshots: dict[int, DecoderSnapshot] = field(default_factory=dict)
    beam_bar_fn: BeamBarFn | None = None


KvTraceFn = Callable[
    [NDArray],
    KvTraceSession
    | tuple[
        list[EncodedSymbol],
        list[DecodeTraceStep],
        dict[int, DecoderSnapshot],
        Callable[[DecoderSnapshot, int, int | None], list[EncodedSymbol]],
    ],
]

PostprocessRawFn = Callable[
    [list[EncodedSymbol], NDArray, Staff, PointMapping],
    list[EncodedSymbol],
]


def _symbol_canvas_x(symbol: EncodedSymbol) -> float | None:
    if symbol.coordinates is None or symbol.rhythm == "chord":
        return None
    coords = np.asarray(symbol.coordinates, dtype=np.float64).reshape(-1)
    if len(coords) < 1 or np.isnan(coords[0]):
        return None
    return float(coords[0])


def _raw_musical_bar_spans(
    raw_symbols: list[EncodedSymbol],
) -> list[tuple[int, int, float | None]]:
    """Return inclusive `(start, end, barline_x)` spans for musical measures in `raw_symbols`."""
    spans: list[tuple[int, int, float | None]] = []
    start = 0
    for idx, sym in enumerate(raw_symbols):
        if is_barline_or_repeat(sym):
            segment = raw_symbols[start : idx + 1]
            if any(s.rhythm.startswith(("note", "rest", "measureRest")) for s in segment):
                spans.append((start, idx, _symbol_canvas_x(sym)))
                start = idx + 1
    if start < len(raw_symbols):
        segment = raw_symbols[start:]
        if any(s.rhythm.startswith(("note", "rest", "measureRest")) for s in segment):
            spans.append((start, len(raw_symbols) - 1, None))
    return spans


def _assemble_spliced_symbols(
    raw_symbols: list[EncodedSymbol],
    spans: list[tuple[int, int, float | None]],
    overrides: dict[int, list[EncodedSymbol]],
) -> list[EncodedSymbol]:
    if not overrides or not spans:
        return list(raw_symbols)
    out: list[EncodedSymbol] = []
    cursor = 0
    for bar_idx, (start, end, _) in enumerate(spans):
        if start > cursor:
            out.extend(raw_symbols[cursor:start])
        if bar_idx in overrides:
            out.extend(overrides[bar_idx])
        else:
            out.extend(raw_symbols[start : end + 1])
        cursor = end + 1
    if cursor < len(raw_symbols):
        out.extend(raw_symbols[cursor:])
    return out


def refine_staff_with_kv_branching(
    staff_img: NDArray,
    transformed_staff: Staff,
    staff_to_page: PointMapping,
    base_score: StaffScore,
    kv_trace_fn: KvTraceFn,
    postprocess_fn: PostprocessRawFn,
    score_candidate_fn: Callable[[list[EncodedSymbol]], StaffScore],
    *,
    max_branches: int = _KV_MAX_BRANCHES_PER_STAFF,
    max_branches_per_bar: int = _KV_MAX_BRANCHES_PER_BAR,
    max_beam_bars: int = _BEAM_MAX_BARS_PER_STAFF,
) -> tuple[list[EncodedSymbol] | None, StaffScore, str | None]:
    """Explore low-confidence rhythmic decoder branches inside anomalous bars only."""
    if base_score.is_clean() or (max_branches <= 0 and max_beam_bars <= 0):
        return None, base_score, None

    trace_res = kv_trace_fn(staff_img)
    if isinstance(trace_res, KvTraceSession):
        raw_syms = trace_res.raw_symbols
        trace = trace_res.trace
        snapshots = trace_res.snapshots
        branch_fn = trace_res.branch_fn
        bar_start_snapshots = trace_res.bar_start_snapshots
        beam_bar_fn = trace_res.beam_bar_fn
    else:
        raw_syms, trace, snapshots, branch_fn = trace_res
        bar_start_snapshots = {}
        beam_bar_fn = None

    if not raw_syms or (not snapshots and not bar_start_snapshots):
        return None, base_score, None

    spans = _raw_musical_bar_spans(raw_syms)
    aligned_bars = (
        len(spans) == base_score.measure_count
        and len(base_score.anomalous_bars) > 0
        and not base_score.has_oversized_bar
    )

    best_score = base_score
    best_syms: list[EncodedSymbol] | None = None
    best_desc: list[str] = []
    branches_used = 0

    if aligned_bars:
        committed_bars: dict[int, list[EncodedSymbol]] = {}
        for bar_idx in base_score.anomalous_bars:
            if branches_used >= max_branches or best_score.is_clean():
                break
            if bar_idx not in best_score.anomalous_bars:
                continue
            b_start, b_end, orig_bar_x = spans[bar_idx]
            bar_steps = [
                tr
                for tr in trace[b_start : b_end + 1]
                if tr.step in snapshots and is_rhythmic_branch_token(tr.rhythm)
            ]
            bar_steps.sort(key=lambda tr: tr.margin)
            bar_branches = 0

            for tr in bar_steps:
                if (
                    branches_used >= max_branches
                    or bar_branches >= max_branches_per_bar
                    or bar_idx not in best_score.anomalous_bars
                ):
                    break
                snap = snapshots[tr.step]
                for alt in tr.alternatives:
                    if branches_used >= max_branches or bar_branches >= max_branches_per_bar:
                        break
                    if (
                        not is_compatible_rhythmic_branch(tr.rhythm, alt.rhythm)
                        or alt.prob < _KV_MIN_ALT_PROB
                    ):
                        continue
                    branches_used += 1
                    bar_branches += 1

                    use_bounded = orig_bar_x is not None
                    branched = branch_fn(snap, alt.token_id, 1 if use_bounded else None)
                    cand_raw: list[EncodedSymbol] | None = None
                    new_bar_slice: list[EncodedSymbol] | None = None

                    if use_bounded:
                        candidate_slice = branched[b_start:]
                        if candidate_slice and is_barline_or_repeat(candidate_slice[-1]):
                            cand_x = _symbol_canvas_x(candidate_slice[-1])
                            if (
                                cand_x is None
                                or orig_bar_x is None
                                or abs(cand_x - orig_bar_x) <= _KV_BARLINE_X_TOLERANCE_PX
                            ):
                                new_bar_slice = candidate_slice
                                trial_overrides = dict(committed_bars)
                                trial_overrides[bar_idx] = new_bar_slice
                                cand_raw = _assemble_spliced_symbols(
                                    raw_syms, spans, trial_overrides
                                )
                        if cand_raw is None and not committed_bars:
                            # Barline shifted; retry full tail once if no prior splice.
                            cand_raw = branch_fn(snap, alt.token_id, None)
                    else:
                        new_bar_slice = branched[b_start:]
                        trial_overrides = dict(committed_bars)
                        trial_overrides[bar_idx] = new_bar_slice
                        cand_raw = _assemble_spliced_symbols(raw_syms, spans, trial_overrides)

                    if not cand_raw:
                        continue
                    processed = postprocess_fn(
                        cand_raw, staff_img, transformed_staff, staff_to_page
                    )
                    cand_score = score_candidate_fn(processed)
                    if should_accept_candidate(best_score, cand_score):
                        best_score = cand_score
                        best_syms = processed
                        best_desc.append(f"s{tr.step}:{tr.rhythm}->{alt.rhythm}")
                        if new_bar_slice is not None:
                            committed_bars[bar_idx] = new_bar_slice
                        else:
                            # Full-tail replacement invalidated raw spans; stop further splices.
                            return best_syms, best_score, "+".join(best_desc)
                        if bar_idx not in best_score.anomalous_bars or best_score.is_clean():
                            break

        # Phase B2: Constrained single-bar beam search for bars still anomalous after
        # 1-step KV branching (handles >=2 simultaneous rhythmic errors in one bar).
        if (
            beam_bar_fn is not None
            and max_beam_bars > 0
            and not best_score.is_clean()
            and best_score.anomalous_bars
        ):
            beam_bars_used = 0
            for bar_idx in list(best_score.anomalous_bars):
                if beam_bars_used >= max_beam_bars or best_score.is_clean():
                    break
                if bar_idx >= len(spans) or bar_idx not in best_score.anomalous_bars:
                    continue
                b_start, b_end, orig_bar_x = spans[bar_idx]
                orig_bar_len = b_end - b_start + 1
                if orig_bar_len > _BEAM_MAX_ORIG_BAR_LEN:
                    continue
                start_snap = bar_start_snapshots.get(b_start)
                if start_snap is None:
                    continue
                # Skip beam search if the bar has no low-confidence rhythmic steps at all.
                amb_steps = sum(
                    1
                    for tr in trace[b_start : b_end + 1]
                    if tr.margin < _BEAM_MARGIN_THRESHOLD
                    and any(
                        is_compatible_rhythmic_branch(tr.rhythm, a.rhythm)
                        and a.prob >= _BEAM_MIN_ALT_PROB
                        for a in tr.alternatives
                    )
                )
                if amb_steps < _BEAM_MIN_AMBIGUOUS_STEPS:
                    continue
                beam_bars_used += 1
                orig_sig = [(s.rhythm, s.pitch, s.position) for s in raw_syms[b_start : b_end + 1]]
                max_steps = min(max(orig_bar_len + 10, 24), 56)
                hyps = beam_bar_fn(start_snap, max_steps, orig_bar_x)
                for _avg_lp, hyp_bar in hyps:
                    if not hyp_bar:
                        continue
                    if [(s.rhythm, s.pitch, s.position) for s in hyp_bar] == orig_sig:
                        continue
                    trial_overrides = dict(committed_bars)
                    trial_overrides[bar_idx] = hyp_bar
                    cand_raw = _assemble_spliced_symbols(raw_syms, spans, trial_overrides)
                    processed = postprocess_fn(
                        cand_raw, staff_img, transformed_staff, staff_to_page
                    )
                    cand_score = score_candidate_fn(processed)
                    if should_accept_candidate(best_score, cand_score):
                        best_score = cand_score
                        best_syms = processed
                        committed_bars[bar_idx] = hyp_bar
                        best_desc.append(f"beam:b{bar_idx}")
                        if bar_idx not in best_score.anomalous_bars or best_score.is_clean():
                            break
    else:
        cand_steps = [
            tr for tr in trace if tr.step in snapshots and is_rhythmic_branch_token(tr.rhythm)
        ]
        cand_steps.sort(key=lambda tr: tr.margin)
        for tr in cand_steps:
            if branches_used >= max_branches or best_score.is_clean():
                break
            snap = snapshots[tr.step]
            for alt in tr.alternatives:
                if branches_used >= max_branches:
                    break
                if (
                    not is_compatible_rhythmic_branch(tr.rhythm, alt.rhythm)
                    or alt.prob < _KV_MIN_ALT_PROB
                ):
                    continue
                branches_used += 1
                cand_raw = branch_fn(snap, alt.token_id, None)
                if not cand_raw:
                    continue
                processed = postprocess_fn(cand_raw, staff_img, transformed_staff, staff_to_page)
                cand_score = score_candidate_fn(processed)
                if should_accept_candidate(best_score, cand_score):
                    best_score = cand_score
                    best_syms = processed
                    best_desc = [f"s{tr.step}:{tr.rhythm}->{alt.rhythm}"]
                    if best_score.is_clean():
                        break

    return best_syms, best_score, ("+".join(best_desc) if best_desc else None)


def refine_anomalous_staffs(
    debug: Debug,
    staffs: list[MultiStaff],
    parts: list[tuple[int, ...]],
    raw_results: dict[tuple[int, int], list[EncodedSymbol]],
    image: NDArray,
    regions: StaffRegions,
    recognize_fn: RecognizeStaffFn,
    *,
    inherited_times: list[TimeSignature | None] | None = None,
    specs: tuple[StaffTtaSpec, ...] = DEFAULT_TTA_SPECS,
    max_staffs: int = _MAX_TTA_STAFFS_PER_PAGE,
    prepared_base: dict[tuple[int, int], tuple[NDArray, Staff, PointMapping]] | None = None,
    kv_trace_fn: KvTraceFn | None = None,
    postprocess_fn: PostprocessRawFn | None = None,
    recognize_batch_fn: RecognizeStaffBatchFn | None = None,
) -> dict[tuple[int, int], list[EncodedSymbol]]:
    """Re-parse only staffs with rhythmic anomalies and keep strictly better candidates."""
    if not raw_results or max_staffs <= 0 or (not specs and kv_trace_fn is None):
        return raw_results

    # Map (staff_index, pos) -> flat staff index and Staff object.
    staff_lookup: dict[tuple[int, int], tuple[int, Staff]] = {}
    flat_idx = 0
    for staff_index, row in enumerate(staffs):
        for pos, staff in enumerate(row.staffs):
            staff_lookup[staff_index, pos] = (flat_idx, staff)
            flat_idx += 1

    number_of_voices = max((max(slots) + 1 for slots in parts if slots), default=0)
    voice_keys: dict[int, list[tuple[int, int]]] = {v: [] for v in range(number_of_voices)}
    for staff_index, slots in enumerate(parts):
        for pos, voice in enumerate(slots):
            if (staff_index, pos) in raw_results:
                voice_keys[voice].append((staff_index, pos))

    # Pass 1: score every staff in its page-level voice context.
    anomalous: list[
        tuple[tuple[int, int, int, int], int, tuple[int, int], Fraction, StaffScore]
    ] = []
    for voice, keys in voice_keys.items():
        if not keys:
            continue
        inherited_len = (
            time_signature_length(inherited_times[voice])
            if inherited_times is not None and voice < len(inherited_times)
            else None
        )
        entries = [(si, pos, raw_results[si, pos]) for si, pos in keys]
        per_staff_measures, expected_by_staff = _clean_voice_and_split_by_staff(
            entries, inherited_len
        )
        for idx_in_voice, key in enumerate(keys):
            expected = expected_by_staff.get(key)
            if expected is None or expected <= 0:
                continue
            _, staff = staff_lookup[key]
            score = score_staff_measures(
                raw_results[key],
                per_staff_measures[key],
                expected,
                staff.is_grandstaff,
                is_first_staff_in_voice=(idx_in_voice == 0),
                is_last_staff_in_voice=(idx_in_voice == len(keys) - 1),
            )
            if not score.is_clean() and score.measure_count > 0:
                anomalous.append((score.rank_key(), voice, key, expected, score))

    if not anomalous:
        return raw_results

    # Prioritize the most severe staffs within the per-page budget.
    anomalous.sort(key=lambda item: item[0], reverse=True)
    raw_gray = _extract_raw_gray(debug, image)
    updated = dict(raw_results)
    selected = anomalous[:max_staffs]

    @dataclass
    class _StaffTtaState:
        voice: int
        key: tuple[int, int]
        s_flat_idx: int
        staff: Staff
        base_score: StaffScore
        best_score: StaffScore
        best_syms: list[EncodedSymbol]
        best_spec_name: str | None
        best_prepared: tuple[NDArray, Staff, PointMapping] | None
        score_fn: Callable[[list[EncodedSymbol]], StaffScore]

    states: list[_StaffTtaState] = []
    for _, voice, key, expected, base_score in selected:
        keys = voice_keys[voice]
        idx_in_voice = keys.index(key)
        inherited_len = (
            time_signature_length(inherited_times[voice])
            if inherited_times is not None and voice < len(inherited_times)
            else None
        )
        s_flat_idx, staff = staff_lookup[key]

        def _score_candidate(
            cand_syms: list[EncodedSymbol],
            *,
            _key: tuple[int, int] = key,
            _keys: list[tuple[int, int]] = keys,
            _inherited_len: Fraction | None = inherited_len,
            _expected: Fraction = expected,
            _is_grand: bool = staff.is_grandstaff,
            _idx: int = idx_in_voice,
        ) -> StaffScore:
            trial_entries = [
                (si, pos, cand_syms if (si, pos) == _key else updated[si, pos]) for si, pos in _keys
            ]
            trial_measures, _ = _clean_voice_and_split_by_staff(trial_entries, _inherited_len)
            return score_staff_measures(
                cand_syms,
                trial_measures[_key],
                _expected,
                _is_grand,
                is_first_staff_in_voice=(_idx == 0),
                is_last_staff_in_voice=(_idx == len(_keys) - 1),
            )

        states.append(
            _StaffTtaState(
                voice=voice,
                key=key,
                s_flat_idx=s_flat_idx,
                staff=staff,
                base_score=base_score,
                best_score=base_score,
                best_syms=updated[key],
                best_spec_name=None,
                best_prepared=prepared_base.get(key) if prepared_base is not None else None,
                score_fn=_score_candidate,
            )
        )

    # Run each TTA view across all still-anomalous staffs (batched in parallel when
    # `recognize_batch_fn` is provided), preserving spec priority and clean short-circuiting.
    for spec in specs:
        pending = [st for st in states if not st.best_score.is_clean()]
        if not pending:
            break
        prepared_entries: list[
            tuple[_StaffTtaState, NDArray, Staff, PointMapping]
        ] = []
        for st in pending:
            try:
                var_img, var_staff, var_to_page = prepare_staff_variant(
                    debug, st.s_flat_idx, st.staff, image, raw_gray, regions, spec
                )
                prepared_entries.append((st, var_img, var_staff, var_to_page))
            except Exception as exc:
                eprint(f"TTA variant {spec.name} failed on staff {st.s_flat_idx}: {exc}")

        if not prepared_entries:
            continue

        cand_results: list[list[EncodedSymbol]]
        if recognize_batch_fn is not None and len(prepared_entries) > 1:
            try:
                cand_results = recognize_batch_fn(
                    [
                        (st.s_flat_idx, st.staff, var_img, var_staff, var_to_page)
                        for st, var_img, var_staff, var_to_page in prepared_entries
                    ]
                )
            except Exception as exc:
                eprint(f"TTA batch variant {spec.name} failed: {exc}")
                cand_results = []
                for st, var_img, var_staff, var_to_page in prepared_entries:
                    try:
                        cand_results.append(
                            recognize_fn(st.s_flat_idx, st.staff, var_img, var_staff, var_to_page)
                        )
                    except Exception as inner_exc:
                        eprint(
                            f"TTA variant {spec.name} failed on staff {st.s_flat_idx}: {inner_exc}"
                        )
                        cand_results.append([])
        else:
            cand_results = []
            for st, var_img, var_staff, var_to_page in prepared_entries:
                try:
                    cand_results.append(
                        recognize_fn(st.s_flat_idx, st.staff, var_img, var_staff, var_to_page)
                    )
                except Exception as exc:
                    eprint(f"TTA variant {spec.name} failed on staff {st.s_flat_idx}: {exc}")
                    cand_results.append([])

        for (st, var_img, var_staff, var_to_page), cand_syms in zip(
            prepared_entries, cand_results, strict=True
        ):
            if not cand_syms:
                continue
            cand_score = st.score_fn(cand_syms)
            if should_accept_candidate(st.best_score, cand_score):
                st.best_score = cand_score
                st.best_syms = cand_syms
                st.best_spec_name = spec.name
                st.best_prepared = (var_img, var_staff, var_to_page)
                updated[st.key] = cand_syms

    for st in states:
        if (
            not st.best_score.is_clean()
            and kv_trace_fn is not None
            and postprocess_fn is not None
            and st.best_prepared is not None
        ):
            try:
                kv_syms, kv_score, kv_desc = refine_staff_with_kv_branching(
                    st.best_prepared[0],
                    st.best_prepared[1],
                    st.best_prepared[2],
                    st.best_score,
                    kv_trace_fn,
                    postprocess_fn,
                    st.score_fn,
                )
            except Exception as exc:
                eprint(f"KV branching failed on staff {st.s_flat_idx}: {exc}")
                kv_syms, kv_score, kv_desc = None, st.best_score, None
            if kv_syms is not None and kv_desc is not None:
                st.best_syms = kv_syms
                st.best_score = kv_score
                st.best_spec_name = (
                    f"{st.best_spec_name}+kv({kv_desc})"
                    if st.best_spec_name is not None
                    else f"kv({kv_desc})"
                )

        if st.best_spec_name is not None:
            eprint(
                f"TTA accepted {st.best_spec_name} on staff {st.s_flat_idx}: "
                f"bad {st.base_score.bad_total}->{st.best_score.bad_total}, "
                f"nonBin {st.base_score.non_binary}->{st.best_score.non_binary}, "
                f"mismatch {st.base_score.hand_mismatch}->{st.best_score.hand_mismatch}"
            )
            updated[st.key] = st.best_syms

    return updated
