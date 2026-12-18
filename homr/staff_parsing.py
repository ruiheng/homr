import itertools
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from homr import constants
from homr.debug import Debug
from homr.image_utils import crop_image_padded
from homr.model import MultiStaff, Staff
from homr.music_xml.tokens import (
    TimeSignature,
    reconcile_time_signature_tokens,
    time_signature_length,
)
from homr.number_recognition import read_numbers
from homr.point_mapping import PointMapping, chain, identity, undo_crop, undo_resize
from homr.simple_logging import eprint
from homr.staff_dewarping import StaffDewarping, dewarp_staff_image
from homr.staff_parsing_tromr import (
    filter_grandstaff_symbols,
    get_inference,
    parse_staff_tromr,
)
from homr.staff_regions import StaffRegions
from homr.staff_tta import (
    _BEAM_MARGIN_THRESHOLD,
    _BEAM_MAX_COMPLETED,
    _BEAM_MIN_ALT_PROB,
    _BEAM_WIDTH,
    _KV_BARLINE_X_TOLERANCE_PX,
    _KV_MAX_SNAPSHOTS,
    _KV_MIN_ALT_PROB,
    _KV_SNAPSHOT_MARGIN_THRESHOLD,
    KvTraceSession,
    is_compatible_rhythmic_branch,
    refine_anomalous_staffs,
)
from homr.system_repair import (
    _layout,
    find_false_grandstaff_splits,
    find_missed_grandstaff_merges,
)
from homr.transformer.configs import Config, default_config
from homr.transformer.decoder_inference import DecoderSnapshot
from homr.transformer.staff2score import Staff2Score, TracedStaffPrediction
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.triplet_restoration import restore_unmarked_triplets
from homr.type_definitions import NDArray

tr_omr_max_height = default_config.max_height
tr_omr_max_width = default_config.max_width


def get_tr_omr_canvas_size(
    image_shape: tuple[int, ...], margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    tr_omr_ratio = float(tr_omr_max_height_with_margin) / tr_omr_max_width
    height, width = image_shape[:2]

    # Calculate the new size such that it fits exactly into the
    # tr_omr_max_height and tr_omr_max_width
    # while maintaining the aspect ratio of height and width.

    if height / width > tr_omr_ratio:
        # The height is the limiting factor.
        new_shape = [
            max(1, int(width / height * tr_omr_max_height_with_margin)),
            max(1, tr_omr_max_height_with_margin),
        ]
    else:
        # The width is the limiting factor.
        new_shape = [max(1, tr_omr_max_width), max(1, int(height / width * tr_omr_max_width))]
    return np.array(new_shape)


def _canvas_y_offset(resized_height: int, margin_top: int = 0, margin_bottom: int = 0) -> int:
    tr_omr_max_height_with_margin = tr_omr_max_height - margin_top - margin_bottom
    return (tr_omr_max_height_with_margin - resized_height) // 2 + margin_top


def center_image_on_canvas(
    image: NDArray, canvas_size: NDArray, margin_top: int = 0, margin_bottom: int = 0
) -> NDArray:
    is_grayscale = image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)

    resized = cv2.resize(image, canvas_size)  # type: ignore

    if is_grayscale:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width),
            255,
            dtype=np.uint8,
        )
    else:
        new_image = np.full(
            (tr_omr_max_height, tr_omr_max_width, 3),
            255,
            dtype=np.uint8,
        )

    x_offset = 0
    y_offset = _canvas_y_offset(resized.shape[0], margin_top, margin_bottom)

    new_image[
        y_offset : y_offset + resized.shape[0],
        x_offset : x_offset + resized.shape[1],
    ] = resized

    return new_image


def add_image_into_tr_omr_canvas(image: NDArray) -> NDArray:
    new_shape = get_tr_omr_canvas_size(image.shape)
    new_image = center_image_on_canvas(image, new_shape)
    return new_image


def remove_black_contours_at_edges_of_image(gray: NDArray, unit_size: float) -> NDArray:
    _, thresh = cv2.threshold(gray, 97, 255, cv2.THRESH_BINARY)
    thresh = 255 - thresh
    contours, _hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    threshold = constants.black_spot_removal_threshold(unit_size)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < threshold or h < threshold:
            continue
        is_at_edge_of_image = x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]
        if not is_at_edge_of_image:
            continue
        average_gray_intensity = 127
        is_mostly_dark = np.mean(thresh[y : y + h, x : x + w]) < average_gray_intensity
        if is_mostly_dark:
            continue
        gray[y : y + h, x : x + w] = 255
    return gray


def _calculate_region(staff: Staff, regions: StaffRegions) -> NDArray:
    pad_x = max(1.0, 2 * staff.average_unit_size)
    pad_y = max(1.0, 4 * staff.average_unit_size)
    x_min = staff.min_x - pad_x
    x_max = max(staff.max_x + pad_x, x_min + 1.0)
    y_min = min(
        staff.min_y,
        max(
            staff.min_y - pad_y,
            regions.get_start_of_closest_staff_above(staff),
        ),
    )
    y_max = max(
        staff.max_y,
        min(
            staff.max_y + pad_y,
            regions.get_start_of_closest_staff_below(staff),
        ),
    )
    x_min_i = int(x_min)
    y_min_i = int(y_min)
    x_max_i = max(int(x_max), x_min_i + 1)
    y_max_i = max(int(y_max), y_min_i + 1)
    return np.array([x_min_i, y_min_i, x_max_i, y_max_i])


def prepare_staff_image(
    debug: Debug, index: int, staff: Staff, staff_image: NDArray, regions: StaffRegions
) -> tuple[NDArray, Staff, PointMapping]:
    """
    Returns the staff image for the transformer, the staff in the coordinates of that image
    and a mapping from the coordinates of that image back to the coordinates of the page.
    """
    region = _calculate_region(staff, regions)
    image_dimensions = get_tr_omr_canvas_size(
        (int(region[3] - region[1]), int(region[2] - region[0]))
    )
    scaling_factor = image_dimensions[1] / (region[3] - region[1])
    page_shape = staff_image.shape
    staff_image = cv2.resize(
        staff_image,
        (
            max(1, int(staff_image.shape[1] * scaling_factor)),
            max(1, int(staff_image.shape[0] * scaling_factor)),
        ),
    )
    undo_scaling = undo_resize(page_shape, staff_image.shape)
    region = np.round(region * scaling_factor)
    eprint("Dewarping staff", index)
    region_step1 = np.array(region) + np.array([-10, -50, 10, 50])
    staff_image, top_left = crop_image_padded(staff_image, *region_step1)
    undo_crop1 = undo_crop(*top_left)
    region_step2 = np.array(region) - np.array([*top_left, *top_left])
    top_left = top_left / scaling_factor
    staff = _dewarp_staff(staff, None, top_left, scaling_factor)
    dewarp = dewarp_staff_image(staff_image, staff, index, debug)
    staff_image = dewarp.dewarp(staff_image)
    staff_image, top_left = crop_image_padded(staff_image, *region_step2)
    undo_crop2 = undo_crop(*top_left)

    eprint("Dewarping staff", index, "done")

    staff_image = remove_black_contours_at_edges_of_image(staff_image, staff.average_unit_size)
    before_canvas_shape = staff_image.shape
    staff_image = center_image_on_canvas(staff_image, image_dimensions)
    canvas_content_shape = (int(image_dimensions[1]), int(image_dimensions[0]))
    canvas_y_offset = _canvas_y_offset(canvas_content_shape[0])
    to_page = chain(
        undo_crop(0, -canvas_y_offset),
        undo_resize(before_canvas_shape, canvas_content_shape),
        undo_crop2,
        dewarp.undewarp_point,
        undo_crop1,
        undo_scaling,
    )
    scale_x = canvas_content_shape[1] / before_canvas_shape[1]
    scale_y = canvas_content_shape[0] / before_canvas_shape[0]

    def to_staff_image(point: tuple[float, float]) -> tuple[float, float]:
        x, y = dewarp.dewarp_point(point)
        return (x - top_left[0]) * scale_x, (y - top_left[1]) * scale_y + canvas_y_offset

    def to_staff_image_batch(points: NDArray) -> NDArray:
        warped = dewarp.dewarp_points(points)
        warped[:, 0] = (warped[:, 0] - top_left[0]) * scale_x
        warped[:, 1] = (warped[:, 1] - top_left[1]) * scale_y + canvas_y_offset
        return warped

    staff = staff.transform_coordinates(to_staff_image, batch_transformation=to_staff_image_batch)
    debug.write_image_with_fixed_suffix(f"_staff-{index}_input.jpg", staff_image)
    if debug.debug:
        transformed_staff = staff
        transformed_staff_image = staff_image.copy()
        for symbol in transformed_staff.symbols:
            center = symbol.center
            cv2.circle(transformed_staff_image, (int(center[0]), int(center[1])), 5, (0, 0, 255))
            cv2.putText(
                transformed_staff_image,
                type(symbol).__name__,
                (int(center[0]), int(center[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1,
            )
        debug.write_image_with_fixed_suffix(
            f"_staff-{index}_debug_annotated.jpg", transformed_staff_image
        )
    return staff_image, staff, to_page


def _dewarp_staff(
    staff: Staff, dewarp: StaffDewarping | None, region: NDArray, scaling: float
) -> Staff:
    """
    Applies the same transformation on the staff coordinates as we did on the image.
    """

    def transform_coordinates(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        x -= region[0]
        y -= region[1]
        if dewarp is not None:
            x, y = dewarp.dewarp_point((x, y))
        x = x * scaling
        y = y * scaling
        return x, y

    return staff.transform_coordinates(transform_coordinates)


def _get_symbol_center(symbol: EncodedSymbol) -> tuple[float, float] | None:
    if symbol.coordinates is None or symbol.rhythm.startswith("chord"):
        return None
    center = np.asarray(symbol.coordinates, dtype=np.float64).reshape(-1)
    if len(center) < 2 or math.isnan(center[0]) or math.isnan(center[1]):  # noqa: PLR2004
        return None
    return float(center[0]), float(center[1])


def _postprocess_staff_symbols(
    raw_symbols: list[EncodedSymbol],
    staff_image: NDArray,
    transformed_staff: Staff,
    staff_to_page: PointMapping,
    page_to_input_image: PointMapping = identity,
) -> list[EncodedSymbol]:
    result = filter_grandstaff_symbols(raw_symbols, transformed_staff)
    result = read_numbers(staff_image, result, transformed_staff)
    for symbol in result:
        center = _get_symbol_center(symbol)
        if center is not None:
            symbol.image_coordinates = page_to_input_image(staff_to_page(center))
    return result


def _write_staff_output_debug(
    debug: Debug, index: int, staff_image: NDArray, result: list[EncodedSymbol]
) -> None:
    if not debug.debug:
        return
    result_image = staff_image.copy()
    for i, symbol in enumerate(result):
        center = _get_symbol_center(symbol)
        if center is None:
            continue
        center_int = (int(center[0]), int(center[1]))
        cv2.circle(result_image, center_int, 5, color=(0, 0, 255), thickness=2)
        cv2.putText(
            result_image,
            str(i) + ": " + symbol.rhythm,
            (center_int[0], center_int[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (0, 0, 255),
            1,
        )
    debug.write_image_with_fixed_suffix(f"_staff-{index}_output.jpg", result_image)


def _staff_worker_count(config: Config, task_count: int) -> int:
    """Choose safe CPU concurrency for independent staff TrOMR passes on a shared ORT session."""
    if task_count <= 1 or config.use_gpu_inference or config.use_coreml_encoder:
        return 1
    raw_override = os.environ.get("HOMR_STAFF_WORKERS", "").strip()
    if raw_override:
        try:
            return max(1, min(task_count, int(raw_override)))
        except ValueError:
            pass
    budget = 0
    for key in ("KD_ORT_THREADS", "ORT_INTRA_OP_NUM_THREADS", "OMP_NUM_THREADS"):
        val = os.environ.get(key, "").strip()
        if val:
            try:
                parsed = int(val)
                if parsed > 0:
                    budget = parsed
                    break
            except ValueError:
                pass
    if budget <= 0:
        budget = os.cpu_count() or 1
    return max(1, min(task_count, 4, budget))


def _predict_staff_for_parsing(
    model: Staff2Score,
    staff_image: NDArray,
    *,
    capture_trace: bool,
) -> tuple[list[EncodedSymbol], NDArray, TracedStaffPrediction | None]:
    if capture_trace:
        pred = model.predict_with_trace_and_context(
            staff_image,
            snapshot_margin_threshold=_KV_SNAPSHOT_MARGIN_THRESHOLD,
            min_alt_prob=_KV_MIN_ALT_PROB,
            max_snapshots=_KV_MAX_SNAPSHOTS,
            eligible_pair_fn=is_compatible_rhythmic_branch,
        )
        return pred.symbols, pred.context, pred
    raw_syms, ctx = model.predict_with_context(staff_image)
    return raw_syms, ctx, None


def _recognize_prepared_staff(
    debug: Debug,
    index: int,
    staff_image: NDArray,
    transformed_staff: Staff,
    staff_to_page: PointMapping,
    config: Config,
    page_to_input_image: PointMapping = identity,
    *,
    write_debug: bool = True,
    encoded_contexts: dict[int, tuple[NDArray, NDArray]] | None = None,
    traced_predictions: dict[int, tuple[NDArray, TracedStaffPrediction]] | None = None,
) -> list[EncodedSymbol]:
    eprint("Running TrOmr inference on staff image", index)
    if encoded_contexts is not None or traced_predictions is not None:
        raw_syms, ctx, pred = _predict_staff_for_parsing(
            get_inference(config),
            staff_image,
            capture_trace=(traced_predictions is not None),
        )
        if encoded_contexts is not None:
            encoded_contexts[id(staff_image)] = (staff_image, ctx)
        if traced_predictions is not None and pred is not None:
            traced_predictions[id(staff_image)] = (staff_image, pred)
        result = raw_syms
    else:
        result = parse_staff_tromr(staff_image=staff_image, staff=transformed_staff, config=config)
    result = _postprocess_staff_symbols(
        result, staff_image, transformed_staff, staff_to_page, page_to_input_image
    )
    if write_debug:
        _write_staff_output_debug(debug, index, staff_image, result)
    return result


def _recognize_prepared_batch(
    debug: Debug,
    tasks: list[tuple[tuple[int, int], int, NDArray, Staff, PointMapping]],
    config: Config,
    page_to_input_image: PointMapping,
    encoded_contexts: dict[int, tuple[NDArray, NDArray]],
    *,
    traced_predictions: dict[int, tuple[NDArray, TracedStaffPrediction]] | None = None,
    write_debug: bool = True,
) -> list[tuple[tuple[int, int], int, list[EncodedSymbol], NDArray, Staff, PointMapping]]:
    """Run TrOMR inference across prepared staffs (parallel on CPU), then postprocess in order."""
    if not tasks:
        return []
    workers = _staff_worker_count(config, len(tasks))
    model = get_inference(config)
    capture_trace = traced_predictions is not None

    if workers > 1:
        for _, flat_idx, _, _, _ in tasks:
            eprint("Running TrOmr inference on staff image", flat_idx)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            raw_outputs = list(
                executor.map(
                    lambda item: _predict_staff_for_parsing(
                        model, item[2], capture_trace=capture_trace
                    ),
                    tasks,
                )
            )
    else:
        raw_outputs = []
        for _, flat_idx, staff_image, _, _ in tasks:
            eprint("Running TrOmr inference on staff image", flat_idx)
            raw_outputs.append(
                _predict_staff_for_parsing(model, staff_image, capture_trace=capture_trace)
            )

    completed: list[
        tuple[tuple[int, int], int, list[EncodedSymbol], NDArray, Staff, PointMapping]
    ] = []
    for (key, flat_idx, staff_image, transformed_staff, staff_to_page), (
        raw_syms,
        ctx,
        pred,
    ) in zip(tasks, raw_outputs, strict=True):
        encoded_contexts[id(staff_image)] = (staff_image, ctx)
        if traced_predictions is not None and pred is not None:
            traced_predictions[id(staff_image)] = (staff_image, pred)
        processed = _postprocess_staff_symbols(
            raw_syms, staff_image, transformed_staff, staff_to_page, page_to_input_image
        )
        if write_debug:
            _write_staff_output_debug(debug, flat_idx, staff_image, processed)
        completed.append((key, flat_idx, processed, staff_image, transformed_staff, staff_to_page))
    return completed


def parse_staff_image(
    debug: Debug,
    index: int,
    staff: Staff,
    image: NDArray,
    regions: StaffRegions,
    config: Config,
    page_to_input_image: PointMapping = identity,
) -> list[EncodedSymbol]:
    staff_image, transformed_staff, staff_to_page = prepare_staff_image(
        debug, index, staff, image, regions=regions
    )
    return _recognize_prepared_staff(
        debug,
        index,
        staff_image,
        transformed_staff,
        staff_to_page,
        config,
        page_to_input_image,
    )


def _leading_clef_signature(symbols: list[EncodedSymbol]) -> tuple[str, ...] | None:
    """The leading clef rhythm tokens of a parsed staff, or None if no clef was found."""
    clefs = tuple(
        symbol.rhythm for symbol in _leading_signs(symbols, ("clef",)) if symbol.rhythm != "chord"
    )
    return clefs if len(clefs) > 0 else None


def _slots_in_layout(
    row: tuple[bool, ...],
    layout: tuple[bool, ...],
    row_clefs: list[tuple[str, ...] | None] | None = None,
    slot_clefs: list[tuple[str, ...] | None] | None = None,
) -> tuple[int, ...] | None:
    """
    The staffs of the layout which the staffs of a system are, None if that isn't
    unique, e.g. a system shows only the piano as the voice is hidden. When multiple
    slot assignments match by grand-staff structure alone, leading clefs (e.g. treble
    vs bass) are used to disambiguate them.
    """
    matches = [
        slots
        for slots in itertools.combinations(range(len(layout)), len(row))
        if all(
            layout[slot] == is_grandstaff for slot, is_grandstaff in zip(slots, row, strict=True)
        )
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1 and row_clefs is not None and slot_clefs is not None:
        clef_matches = [
            slots
            for slots in matches
            if all(
                row_clef is None or slot_clefs[slot] is None or row_clef == slot_clefs[slot]
                for slot, row_clef in zip(slots, row_clefs, strict=True)
            )
        ]
        if len(clef_matches) == 1:
            return clef_matches[0]
    return None


def _assign_parts(
    staffs: list[MultiStaff],
    raw_results: dict[tuple[int, int], list[EncodedSymbol]] | None = None,
) -> list[tuple[int, ...]] | None:
    """
    For every system the parts which its staffs belong to, the parts are the staffs
    of the largest system. None if a system doesn't fit into it unambiguously.
    """
    layouts = {_layout(row) for row in staffs}
    largest = max(layouts, key=len)
    if any(len(layout) == len(largest) and layout != largest for layout in layouts):
        return None
    slot_clefs: list[tuple[str, ...] | None] | None = None
    if raw_results is not None:
        slot_clefs = []
        for slot in range(len(largest)):
            counts = Counter(
                clef
                for staff_index, row in enumerate(staffs)
                if _layout(row) == largest
                if (clef := _leading_clef_signature(raw_results.get((staff_index, slot), [])))
                is not None
            )
            if len(counts) == 0:
                slot_clefs.append(None)
            else:
                (most_common_clef, count), *others = counts.most_common(2)
                slot_clefs.append(None if others and others[0][1] == count else most_common_clef)
    result = []
    for staff_index, row in enumerate(staffs):
        row_clefs = (
            [
                _leading_clef_signature(raw_results.get((staff_index, pos), []))
                for pos in range(len(row.staffs))
            ]
            if raw_results is not None
            else None
        )
        slots = _slots_in_layout(_layout(row), largest, row_clefs, slot_clefs)
        if slots is None:
            return None
        result.append(slots)
    return result


def _leading_signs(symbols: list[EncodedSymbol], prefixes: tuple[str, ...]) -> list[EncodedSymbol]:
    """
    The clefs, keys or time signatures (by prefix) before the first note or rest,
    with the chord tokens which join them.
    """
    result: list[EncodedSymbol] = []
    for symbol in symbols:
        if symbol.rhythm.startswith(("note", "rest", "measureRest")) or "barline" in symbol.rhythm:
            break
        if symbol.rhythm.startswith(prefixes):
            if result and result[-1].rhythm.startswith(prefixes):
                if any(r.rhythm.startswith("clef") for r in (result[-1], symbol)):
                    result.append(EncodedSymbol("chord"))
            result.append(symbol)
    return result


def _measure_rests_like(
    symbols: list[EncodedSymbol], is_grandstaff: bool, clefs: list[EncodedSymbol] | None = None
) -> list[EncodedSymbol]:
    """
    Rests for a staff which is hidden in a system: one per measure of the symbols
    another staff of the system has, with the same barlines. It starts with the clefs
    of the hidden staff, if known, and the key and time signature of the shown staff,
    so the hidden part has them from its first measure on.
    """
    positions = ["upper", "lower"] if is_grandstaff else ["upper"]
    result: list[EncodedSymbol] = list(clefs or [])
    result.extend(
        s for s in _leading_signs(symbols, ("keySignature", "timeSignature")) if s.rhythm != "chord"
    )
    in_measure = False
    for symbol in symbols:
        if symbol.rhythm.startswith(("note", "rest")) and not in_measure:
            for i, position in enumerate(positions):
                if i > 0:
                    result.append(EncodedSymbol("chord"))
                result.append(EncodedSymbol("measureRest", position=position))
            in_measure = True
        elif "barline" in symbol.rhythm or "repeat" in symbol.rhythm:
            result.append(EncodedSymbol(symbol.rhythm))
            in_measure = False
    return result


def _clean_up_voice(
    symbols: list[EncodedSymbol],
    *,
    inherited_time: TimeSignature | None = None,
) -> list[EncodedSymbol]:
    initial_length = time_signature_length(inherited_time)
    return restore_unmarked_triplets(
        reconcile_time_signature_tokens(
            remove_duplicated_symbols(symbols, initial_length=initial_length)
        ),
        initial_length=initial_length,
    )


def parse_staffs(
    debug: Debug,
    staffs: list[MultiStaff],
    image: NDArray,
    config: Config,
    selected_staff: int = -1,
    page_to_input_image: PointMapping = identity,
    inherited_times: list[TimeSignature | None] | None = None,
    *,
    enable_tta: bool = True,
) -> list[list[EncodedSymbol]]:
    """
    Dewarps each staff and then runs it through an algorithm which extracts
    the rhythm and pitch information.

    page_to_input_image maps the coordinates of image back to the image the user provided,
    it's used to fill EncodedSymbol.image_coordinates.
    """
    i = 0
    raw_results: dict[tuple[int, int], list[EncodedSymbol]] = {}
    prepared_base: dict[tuple[int, int], tuple[NDArray, Staff, PointMapping]] = {}
    encoded_contexts: dict[int, tuple[NDArray, NDArray]] = {}
    traced_predictions: dict[int, tuple[NDArray, TracedStaffPrediction]] | None = (
        {} if (enable_tta and selected_staff < 0) else None
    )
    regions = StaffRegions(staffs)
    initial_tasks: list[tuple[tuple[int, int], int, NDArray, Staff, PointMapping]] = []
    for staff_index, row in enumerate(staffs):
        for pos, staff in enumerate(row.staffs):
            if selected_staff >= 0 and staff_index != selected_staff:
                eprint("Ignoring staff due to selected_staff argument", i)
                i += 1
                continue
            staff_image, transformed_staff, staff_to_page = prepare_staff_image(
                debug, i, staff, image, regions=regions
            )
            initial_tasks.append(
                ((staff_index, pos), i, staff_image, transformed_staff, staff_to_page)
            )
            i += 1

    for (
        key,
        flat_idx,
        result_staff,
        staff_image,
        transformed_staff,
        staff_to_page,
    ) in _recognize_prepared_batch(
        debug,
        initial_tasks,
        config,
        page_to_input_image,
        encoded_contexts,
        traced_predictions=traced_predictions,
    ):
        if len(result_staff) == 0:
            eprint("Skipping empty staff", flat_idx)
            continue
        raw_results[key] = result_staff
        prepared_base[key] = (staff_image, transformed_staff, staff_to_page)

    if selected_staff < 0 and raw_results:
        merges = find_missed_grandstaff_merges(staffs, raw_results)
        if merges:
            from homr.staff_relations import _merge_grand_staff  # noqa: PLC0415

            merge_by_start = dict(merges)
            new_staffs: list[MultiStaff] = []
            reparse_targets: list[int] = []
            old_to_new: dict[tuple[int, int], tuple[int, int]] = {}
            si = 0
            while si < len(staffs):
                if si in merge_by_start:
                    end = merge_by_start[si]
                    if end == si + 1:
                        upper, lower = staffs[si].staffs[0], staffs[si].staffs[1]
                        sep_after = staffs[si].separate_after
                    else:
                        upper, lower = staffs[si].staffs[0], staffs[si + 1].staffs[0]
                        sep_after = staffs[si + 1].separate_after
                    merged_staff = _merge_grand_staff(upper, lower)
                    new_si = len(new_staffs)
                    new_staffs.append(
                        MultiStaff([merged_staff], [], certain=False, separate_after=sep_after)
                    )
                    reparse_targets.append(new_si)
                    si = end
                else:
                    new_si = len(new_staffs)
                    new_staffs.append(staffs[si])
                    for pos in range(len(staffs[si].staffs)):
                        old_to_new[si, pos] = (new_si, pos)
                    si += 1

            eprint(
                f"Repaired {len(reparse_targets)} missed grand-staff brace(s) via clef confirmation"
            )
            new_raw: dict[tuple[int, int], list[EncodedSymbol]] = {}
            new_prep: dict[tuple[int, int], tuple[NDArray, Staff, PointMapping]] = {}
            for old_key, new_key in old_to_new.items():
                if old_key in raw_results:
                    new_raw[new_key] = raw_results[old_key]
                if old_key in prepared_base:
                    new_prep[new_key] = prepared_base[old_key]
            staffs = new_staffs
            regions = StaffRegions(staffs)
            reparse_tasks: list[tuple[tuple[int, int], int, NDArray, Staff, PointMapping]] = []
            for new_si in reparse_targets:
                merged_staff = staffs[new_si].staffs[0]
                staff_image, transformed_staff, staff_to_page = prepare_staff_image(
                    debug, i, merged_staff, image, regions=regions
                )
                reparse_tasks.append(
                    ((new_si, 0), i, staff_image, transformed_staff, staff_to_page)
                )
                i += 1
            for (
                key,
                _,
                result_staff,
                staff_image,
                transformed_staff,
                staff_to_page,
            ) in _recognize_prepared_batch(
                debug,
                reparse_tasks,
                config,
                page_to_input_image,
                encoded_contexts,
                traced_predictions=traced_predictions,
            ):
                if len(result_staff) > 0:
                    new_raw[key] = result_staff
                    new_prep[key] = (staff_image, transformed_staff, staff_to_page)
            raw_results = new_raw
            prepared_base = new_prep

        splits = find_false_grandstaff_splits(staffs, raw_results)
        if splits:
            split_set = set(splits)
            new_staffs_s: list[MultiStaff] = []
            reparse_s_targets: list[int] = []
            old_to_new_s: dict[tuple[int, int], tuple[int, int]] = {}
            for si, row in enumerate(staffs):
                if si in split_set:
                    halves = row.staffs[0].split()
                    if halves is not None:
                        upper_s, lower_s = halves
                        u_idx = len(new_staffs_s)
                        new_staffs_s.append(
                            MultiStaff([upper_s], [], certain=False, separate_after=True)
                        )
                        l_idx = len(new_staffs_s)
                        new_staffs_s.append(
                            MultiStaff(
                                [lower_s], [], certain=False, separate_after=row.separate_after
                            )
                        )
                        reparse_s_targets.extend([u_idx, l_idx])
                        continue
                new_si = len(new_staffs_s)
                new_staffs_s.append(row)
                for pos in range(len(row.staffs)):
                    old_to_new_s[si, pos] = (new_si, pos)

            if reparse_s_targets:
                eprint(
                    f"Split {len(reparse_s_targets) // 2} low-confidence same-clef grand-staff merge(s)"
                )
                new_raw_s: dict[tuple[int, int], list[EncodedSymbol]] = {}
                new_prep_s: dict[tuple[int, int], tuple[NDArray, Staff, PointMapping]] = {}
                for old_key, new_key in old_to_new_s.items():
                    if old_key in raw_results:
                        new_raw_s[new_key] = raw_results[old_key]
                    if old_key in prepared_base:
                        new_prep_s[new_key] = prepared_base[old_key]
                staffs = new_staffs_s
                regions = StaffRegions(staffs)
                reparse_s_tasks: list[
                    tuple[tuple[int, int], int, NDArray, Staff, PointMapping]
                ] = []
                for new_si in reparse_s_targets:
                    single_staff = staffs[new_si].staffs[0]
                    staff_image, transformed_staff, staff_to_page = prepare_staff_image(
                        debug, i, single_staff, image, regions=regions
                    )
                    reparse_s_tasks.append(
                        ((new_si, 0), i, staff_image, transformed_staff, staff_to_page)
                    )
                    i += 1
                for (
                    key,
                    _,
                    result_staff,
                    staff_image,
                    transformed_staff,
                    staff_to_page,
                ) in _recognize_prepared_batch(
                    debug,
                    reparse_s_tasks,
                    config,
                    page_to_input_image,
                    encoded_contexts,
                    traced_predictions=traced_predictions,
                ):
                    if len(result_staff) > 0:
                        new_raw_s[key] = result_staff
                        new_prep_s[key] = (staff_image, transformed_staff, staff_to_page)
                raw_results = new_raw_s
                prepared_base = new_prep_s

    parts = [tuple(range(len(row.staffs))) for row in staffs]
    if len({len(staff.staffs) for staff in staffs}) > 1:
        # The voices are read across systems, a system with fewer staffs hides some
        assigned = _assign_parts(staffs, raw_results)
        if assigned is None:
            eprint("The layout changes on the page, reading every staff on its own")
            flat_symbols: list[EncodedSymbol] = []
            for staff_index, row in enumerate(staffs):
                for pos in range(len(row.staffs)):
                    symbols = raw_results.get((staff_index, pos))
                    if symbols is None:
                        continue
                    flat_symbols.extend(symbols)
                    flat_symbols.append(EncodedSymbol("newline"))
            inh = inherited_times[0] if inherited_times else None
            return [_clean_up_voice(flat_symbols, inherited_time=inh)]
        else:
            eprint("Staffs are hidden in some systems, parts of the systems:", assigned)
            parts = assigned

    if enable_tta and selected_staff < 0 and raw_results:

        def _kv_trace(staff_img: NDArray) -> KvTraceSession:
            model = get_inference(config)
            cached_pred = (
                traced_predictions.get(id(staff_img)) if traced_predictions is not None else None
            )
            if cached_pred is not None and cached_pred[0] is staff_img:
                pred = cached_pred[1]
                context = pred.context
                syms = pred.symbols
                trace = pred.trace
                snaps = pred.snapshots
                bar_starts = pred.bar_start_snapshots
            else:
                cached = encoded_contexts.get(id(staff_img))
                if cached is not None and cached[0] is staff_img:
                    context = cached[1]
                else:
                    context = model.encode_context(staff_img)
                bar_starts = {}
                syms, trace, snaps = model.decoder.generate_with_trace(
                    context,
                    snapshot_margin_threshold=_KV_SNAPSHOT_MARGIN_THRESHOLD,
                    min_alt_prob=_KV_MIN_ALT_PROB,
                    max_snapshots=_KV_MAX_SNAPSHOTS,
                    eligible_pair_fn=is_compatible_rhythmic_branch,
                    bar_start_snapshots=bar_starts,
                    omit_cross_kv=True,
                )

            cross_kv_box: list[list[NDArray | None] | None] = [None]

            def _get_cross_kv() -> list[NDArray | None]:
                if cross_kv_box[0] is None:
                    cross_kv_box[0] = model.decoder.compute_cross_kv(context)
                return cross_kv_box[0]

            return KvTraceSession(
                raw_symbols=syms,
                trace=trace,
                snapshots=snaps,
                branch_fn=lambda snap, forced_id, stop_bars: model.decoder.branch_from_snapshot(
                    snap,
                    forced_id,
                    context=context,
                    stop_after_barlines=stop_bars,
                    cross_kv=_get_cross_kv() if snap.cross_kv_omitted else None,
                ),
                bar_start_snapshots=bar_starts,
                beam_bar_fn=lambda snap, max_steps, orig_x: model.decoder.beam_search_bar(
                    snap,
                    context=context,
                    beam_width=_BEAM_WIDTH,
                    max_steps=max_steps,
                    max_completed=_BEAM_MAX_COMPLETED,
                    branch_margin_threshold=_BEAM_MARGIN_THRESHOLD,
                    min_alt_prob=_BEAM_MIN_ALT_PROB,
                    eligible_pair_fn=is_compatible_rhythmic_branch,
                    expected_barline_x=orig_x,
                    barline_x_tol=_KV_BARLINE_X_TOLERANCE_PX,
                    cross_kv=_get_cross_kv() if snap.cross_kv_omitted else None,
                ),
            )

        def _tta_recognize_batch(
            batch: list[tuple[int, Staff, NDArray, Staff, PointMapping]],
        ) -> list[list[EncodedSymbol]]:
            tasks = [
                ((0, pos), idx, var_img, var_staff, var_to_page)
                for pos, (idx, _orig_staff, var_img, var_staff, var_to_page) in enumerate(batch)
            ]
            completed = _recognize_prepared_batch(
                debug,
                tasks,
                config,
                page_to_input_image,
                encoded_contexts,
                traced_predictions=traced_predictions,
                write_debug=False,
            )
            return [item[2] for item in completed]

        try:
            raw_results = refine_anomalous_staffs(
                debug,
                staffs,
                parts,
                raw_results,
                image,
                regions,
                lambda idx, _orig_staff, var_img, var_staff, var_to_page: _recognize_prepared_staff(
                    debug,
                    idx,
                    var_img,
                    var_staff,
                    var_to_page,
                    config,
                    page_to_input_image,
                    write_debug=False,
                    encoded_contexts=encoded_contexts,
                    traced_predictions=traced_predictions,
                ),
                inherited_times=inherited_times,
                prepared_base=prepared_base,
                kv_trace_fn=_kv_trace,
                postprocess_fn=lambda syms, s_img, s_tr, s_tp: _postprocess_staff_symbols(
                    syms, s_img, s_tr, s_tp, page_to_input_image
                ),
                recognize_batch_fn=_tta_recognize_batch,
            )
        finally:
            if traced_predictions is not None:
                traced_predictions.clear()
            encoded_contexts.clear()

    # For simplicity we call every staff in a multi staff a voice,
    # even if it's part of a grand staff.
    number_of_voices = max(len(staff.staffs) for staff in staffs)
    layout = next(_layout(row) for row in staffs if len(row.staffs) == number_of_voices)
    results: dict[tuple[int, int], list[EncodedSymbol]] = {}
    for staff_index, slots in enumerate(parts):
        for pos, voice in enumerate(slots):
            symbols = raw_results.get((staff_index, pos))
            if symbols is not None:
                results[staff_index, voice] = symbols

    voices = []
    for voice in range(number_of_voices):
        result_for_voice = []
        for staff_index, slots in enumerate(parts):
            symbols = results.get((staff_index, voice))
            shown = [results[staff_index, v] for v in slots if (staff_index, v) in results]
            if voice not in slots and len(shown) > 0:
                clefs = next(
                    (
                        _leading_signs(results[key], ("clef",))
                        for key in sorted(results)
                        if key[1] == voice
                    ),
                    None,
                )
                symbols = _measure_rests_like(shown[0], layout[voice], clefs)
            if symbols is None:
                continue
            result_for_voice.extend(symbols)
            result_for_voice.append(EncodedSymbol("newline"))

        inh = inherited_times[voice] if inherited_times and voice < len(inherited_times) else None
        voices.append(_clean_up_voice(result_for_voice, inherited_time=inh))
    return voices
