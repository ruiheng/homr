import os
import unittest
from fractions import Fraction
from unittest.mock import patch

import cv2
import numpy as np

from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.music_xml import model as xml_model
from homr.music_xml.builder import PartBuilder
from homr.music_xml.tokens import SymbolChord, _split_measures, split_mixed_chords
from homr.segmentation.inference_segnet import (
    _extract_gray_patch_3ch,
    _segnet_worker_count,
    extract_patch,
)
from homr.staff_regions import StaffRegions
from homr.staff_tta import (
    KvTraceSession,
    StaffScore,
    StaffTtaSpec,
    is_compatible_rhythmic_branch,
    is_rhythmic_branch_token,
    is_staff_nearly_straight,
    prepare_staff_variant,
    refine_anomalous_staffs,
    refine_staff_with_kv_branching,
    score_staff_measures,
    should_accept_candidate,
    true_unit_size,
)
from homr.transformer.configs import default_config
from homr.transformer.decoder_inference import (
    DecoderSnapshot,
    DecodeTraceStep,
    RhythmCandidate,
    ScoreDecoder,
)
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote, sort_token_chords


def _make_grand_staff(
    *,
    y_top: float = 200.0,
    unit: float = 15.0,
    gap: float = 150.0,
    curve_px: float = 0.0,
) -> Staff:
    upper_pts: list[StaffPoint] = []
    lower_pts: list[StaffPoint] = []
    for i, x in enumerate(range(100, 1501, 100)):
        dy = curve_px * (1.0 - ((i - 7) / 7.0) ** 2) if curve_px else 0.0
        upper_pts.append(StaffPoint(float(x), [y_top + dy + k * unit for k in range(5)], 0.0))
        y_low = y_top + 4 * unit + gap + dy
        lower_pts.append(StaffPoint(float(x), [y_low + k * unit for k in range(5)], 0.0))
    return Staff(upper_pts).merge(Staff(lower_pts))


def _make_bar(
    upper_rhythms: list[str],
    lower_rhythms: list[str] | None = None,
    barline: str = "barline",
) -> list[EncodedSymbol]:
    upper_pitches = ["C5", "D5", "E5", "F5", "G5", "A5", "B5"]
    lower_pitches = ["C3", "D3", "E3", "F3", "G3", "A3", "B3"]
    syms: list[EncodedSymbol] = []
    if lower_rhythms is None:
        for i, r in enumerate(upper_rhythms):
            syms.append(EncodedSymbol(r, upper_pitches[i % len(upper_pitches)], position="upper"))
    else:
        n = max(len(upper_rhythms), len(lower_rhythms))
        for i in range(n):
            emitted = False
            if i < len(upper_rhythms):
                syms.append(
                    EncodedSymbol(
                        upper_rhythms[i], upper_pitches[i % len(upper_pitches)], position="upper"
                    )
                )
                emitted = True
            if i < len(lower_rhythms):
                if emitted:
                    syms.append(EncodedSymbol("chord"))
                syms.append(
                    EncodedSymbol(
                        lower_rhythms[i], lower_pitches[i % len(lower_pitches)], position="lower"
                    )
                )
    syms.append(EncodedSymbol(barline))
    return syms


def _measures_from(syms: list[EncodedSymbol]) -> list[list[SymbolChord]]:
    return _split_measures(split_mixed_chords([SymbolChord(s) for s in sort_token_chords(syms)]))


class TestStaffTtaGeometry(unittest.TestCase):
    def test_true_unit_size_ignores_grand_staff_gap(self) -> None:
        staff = _make_grand_staff(unit=16.0, gap=180.0)
        self.assertGreater(staff.average_unit_size, 30.0)
        self.assertAlmostEqual(true_unit_size(staff), 16.0, places=3)

    def test_is_staff_nearly_straight(self) -> None:
        self.assertTrue(is_staff_nearly_straight(_make_grand_staff(curve_px=0.0)))
        self.assertTrue(is_staff_nearly_straight(_make_grand_staff(curve_px=2.0)))
        self.assertFalse(is_staff_nearly_straight(_make_grand_staff(curve_px=12.0)))

    def test_prepare_staff_variant_roundtrip_straight_and_curved(self) -> None:
        page = np.full((900, 1700), 255, dtype=np.uint8)
        orig_bgr = np.full((900, 1700, 3), 255, dtype=np.uint8)
        debug = Debug(orig_bgr, "dummy.png", debug=False)
        spec = StaffTtaSpec("wide_area", margin_mult_true=5.0, h_stretch=1.20)

        for curve in (0.0, 12.0):
            staff = _make_grand_staff(y_top=200.0, unit=16.0, gap=140.0, curve_px=curve)
            regions = StaffRegions([MultiStaff([staff], [])])
            canvas, transformed, to_page = prepare_staff_variant(
                debug, 0, staff, page, page, regions, spec
            )
            self.assertEqual(canvas.shape, (256, 1280))
            # Check center staff grid points map back accurately to page coordinates.
            mid_idx = len(staff.grid) // 2
            orig_pt = (staff.grid[mid_idx].x, staff.grid[mid_idx].y[2])
            staff_pt = (transformed.grid[mid_idx].x, transformed.grid[mid_idx].y[2])
            mapped = to_page(staff_pt)
            self.assertAlmostEqual(mapped[0], orig_pt[0], delta=1.5)
            self.assertAlmostEqual(mapped[1], orig_pt[1], delta=1.5)


class TestStaffTtaScoringAndGuards(unittest.TestCase):
    def test_clean_pickup_and_whole_rest_exemptions(self) -> None:
        # 3/4 bar with 1-beat matching pickup + clean bar + whole rest bar.
        syms = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4"], ["note_4"]),
            *_make_bar(["note_4"] * 3, ["note_4"] * 3),
            *_make_bar(["rest_1"], ["note_2."]),
        ]
        score = score_staff_measures(
            syms,
            _measures_from(syms),
            Fraction(3, 4),
            is_grandstaff=True,
            is_first_staff_in_voice=True,
        )
        self.assertTrue(score.is_clean())
        self.assertEqual(score.measure_count, 3)

    def test_detects_triplet_drop_and_hand_mismatch(self) -> None:
        # 4/4 bar: upper has 3 quarters + 2 eighth-triplets (11/12), lower has 4 quarters.
        syms = [
            *_make_bar(
                ["note_4", "note_4", "note_4", "note_12", "note_12"],
                ["note_4"] * 4,
            ),
        ]
        score = score_staff_measures(syms, _measures_from(syms), Fraction(1, 1), is_grandstaff=True)
        self.assertFalse(score.is_clean())
        self.assertEqual(score.bad_total, 1)
        self.assertEqual(score.non_binary, 1)
        self.assertEqual(score.hand_mismatch, 1)

    def test_accept_guards_reject_ties_note_drops_and_clef_changes(self) -> None:
        base = StaffScore(
            bad_total=2,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=1,
            measure_count=4,
            pitched_notes=20,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=False,
        )
        # Strict improvement passes.
        good = StaffScore(
            bad_total=0,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=4,
            pitched_notes=21,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=False,
        )
        self.assertTrue(should_accept_candidate(base, good))

        # Tie trading RH for LH (bad_total still 2, non_binary still 0) is rejected.
        tie = StaffScore(
            bad_total=2,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=4,
            pitched_notes=20,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=False,
        )
        self.assertFalse(should_accept_candidate(base, tie))

        # Dropping half the notes to hit bar length is rejected.
        dropped = StaffScore(
            bad_total=0,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=4,
            pitched_notes=10,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=False,
        )
        self.assertFalse(should_accept_candidate(base, dropped))

        # Changed clef is rejected.
        bad_clef = StaffScore(
            bad_total=0,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=4,
            pitched_notes=20,
            has_lower_notes=True,
            leading_clefs=("clef_F4", "clef_F4"),
            has_oversized_bar=False,
        )
        self.assertFalse(should_accept_candidate(base, bad_clef))

        # Measure count mismatch is rejected unless baseline had an oversized bar.
        extra_bar = StaffScore(
            bad_total=0,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=0,
            measure_count=5,
            pitched_notes=20,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=False,
        )
        self.assertFalse(should_accept_candidate(base, extra_bar))
        base_oversized = StaffScore(
            bad_total=1,
            non_binary=0,
            hand_mismatch=0,
            bad_upper=1,
            measure_count=4,
            pitched_notes=20,
            has_lower_notes=True,
            leading_clefs=("clef_G2", "clef_F4"),
            has_oversized_bar=True,
        )
        self.assertTrue(should_accept_candidate(base_oversized, extra_bar))


class TestRefineAnomalousStaffs(unittest.TestCase):
    def test_clean_page_skips_tta_with_zero_calls(self) -> None:
        page = np.full((900, 1700), 255, dtype=np.uint8)
        debug = Debug(page, "clean.png", debug=False)
        st0 = _make_grand_staff(y_top=120.0)
        st1 = _make_grand_staff(y_top=520.0)
        ms = [MultiStaff([st0], []), MultiStaff([st1], [])]
        clean_row = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("timeSignature_4/4"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
        ]
        raw = {(0, 0): clean_row, (1, 0): clean_row[4:]}
        calls: list[int] = []

        def fake_rec(
            idx: int, _orig: Staff, _img: np.ndarray, _s: Staff, _tp: object
        ) -> list[EncodedSymbol]:
            calls.append(idx)
            return []

        out = refine_anomalous_staffs(
            debug, ms, [(0,), (0,)], raw, page, StaffRegions(ms), fake_rec
        )
        self.assertEqual(calls, [])
        self.assertEqual(out, raw)

    def test_retries_only_bad_staff_and_short_circuits_on_clean_fix(self) -> None:
        page = np.full((900, 1700), 255, dtype=np.uint8)
        debug = Debug(page, "mixed.png", debug=False)
        st0 = _make_grand_staff(y_top=120.0)
        st1 = _make_grand_staff(y_top=520.0)
        ms = [MultiStaff([st0], []), MultiStaff([st1], [])]
        clean_s0 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("timeSignature_4/4"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
        ]
        bad_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
            *_make_bar(["note_4", "note_4", "note_8", "note_8", "note_8"], ["note_4"] * 4),
        ]
        fixed_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
            *_make_bar(
                ["note_4", "note_4", "note_8", "note_8", "note_8", "note_8"], ["note_4"] * 4
            ),
        ]
        raw = {(0, 0): clean_s0, (1, 0): bad_s1}
        calls: list[int] = []

        def fake_rec(
            idx: int, _orig: Staff, _img: np.ndarray, _s: Staff, _tp: object
        ) -> list[EncodedSymbol]:
            calls.append(idx)
            return fixed_s1

        out = refine_anomalous_staffs(
            debug, ms, [(0,), (0,)], raw, page, StaffRegions(ms), fake_rec
        )
        # Only staff 1 was retried, and only once (short-circuited after View 1 became clean).
        self.assertEqual(calls, [1])
        self.assertEqual(out[0, 0], clean_s0)
        self.assertEqual(out[1, 0], fixed_s1)

    def test_parallel_tta_batches_spec_rounds_and_short_circuits_clean_staff(self) -> None:
        page = np.full((1200, 1700), 255, dtype=np.uint8)
        debug = Debug(page, "batch_tta.png", debug=False)
        st0 = _make_grand_staff(y_top=120.0)
        st1 = _make_grand_staff(y_top=520.0)
        ms = [MultiStaff([st0], []), MultiStaff([st1], [])]
        bad_s0 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("timeSignature_4/4"),
            *_make_bar(["note_4", "note_4", "note_4"], ["note_4"] * 4),
        ]
        bad_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4", "note_4", "note_4"], ["note_4"] * 4),
        ]
        fixed_s0 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("timeSignature_4/4"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
        ]
        fixed_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
        ]
        raw = {(0, 0): bad_s0, (1, 0): bad_s1}
        batch_rounds: list[list[int]] = []
        single_calls: list[int] = []

        def fake_batch(
            batch: list[tuple[int, Staff, np.ndarray, Staff, object]],
        ) -> list[list[EncodedSymbol]]:
            idxs = [item[0] for item in batch]
            batch_rounds.append(idxs)
            # Round 1 fixes staff 0 only; staff 1 stays anomalous for Round 2.
            return [fixed_s0 if idx == 0 else bad_s1 for idx in idxs]

        def fake_single(
            idx: int, _orig: Staff, _img: np.ndarray, _s: Staff, _tp: object
        ) -> list[EncodedSymbol]:
            single_calls.append(idx)
            return fixed_s1

        out = refine_anomalous_staffs(
            debug,
            ms,
            [(0,), (0,)],
            raw,
            page,
            StaffRegions(ms),
            fake_single,
            recognize_batch_fn=fake_batch,
        )
        # Round 1 batched both [0, 1]; Round 2 only ran staff 1 via single fallback.
        self.assertEqual(len(batch_rounds), 1)
        self.assertEqual(sorted(batch_rounds[0]), [0, 1])
        self.assertEqual(single_calls, [1])
        self.assertEqual(out[0, 0], fixed_s0)
        self.assertEqual(out[1, 0], fixed_s1)


def _with_barline_x(bar: list[EncodedSymbol], x: float) -> list[EncodedSymbol]:
    out = list(bar)
    last = out[-1]
    out[-1] = EncodedSymbol(
        last.rhythm,
        last.pitch,
        last.lift,
        last.articulation,
        last.slur,
        last.position,
        coordinates=np.array([[x, 128.0]], dtype=np.float32),
    )
    return out


class TestKvBranching(unittest.TestCase):
    def test_is_rhythmic_branch_token_filters_non_rhythmic(self) -> None:
        for ok in ("note_16", "note_24", "note_32G", "rest_8", "rest_16.", "chord"):
            self.assertTrue(is_rhythmic_branch_token(ok), ok)
        for bad in (
            "barline",
            "dynamic_f",
            "dynamic_p",
            "octaveShift_8va",
            "octaveShiftStop",
            "voltaStart",
            "clef_G2",
            "keySignature_1",
            "timeSignature/4",
            "rest_2m",
            "rest_8G",
            "repeatEnd",
            "bolddoublebarline",
            "EOS",
        ):
            self.assertFalse(is_rhythmic_branch_token(bad), bad)

    def test_fixes_multiple_anomalous_bars_independently_and_skips_clean_bars(self) -> None:
        header = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        # Bar 0: bad (missing 1 eighth in upper); Bar 1: clean; Bar 2: bad (missing 1 eighth).
        bar0_bad = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8"], ["note_4"] * 4), 400.0
        )
        bar1_clean = _with_barline_x(_make_bar(["note_4"] * 4, ["note_4"] * 4), 800.0)
        bar2_bad = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8"], ["note_4"] * 4), 1200.0
        )
        raw_syms = header + bar0_bad + bar1_clean + bar2_bad

        bar0_good = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8", "note_8"], ["note_4"] * 4),
            405.0,
        )
        bar2_good = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8", "note_8"], ["note_4"] * 4),
            1195.0,
        )

        # Put snapshots at step in bar0, very low margin step in clean bar1, and step in bar2.
        st_bar0 = len(header) + 2
        st_bar1 = len(header) + len(bar0_bad) + 1
        st_bar2 = len(header) + len(bar0_bad) + len(bar1_clean) + 2
        trace = [
            DecodeTraceStep(
                step=i,
                rhythm=s.rhythm,
                position=s.position,
                margin=0.99,
                alternatives=(),
            )
            for i, s in enumerate(raw_syms)
        ]
        trace[st_bar0] = DecodeTraceStep(
            step=st_bar0,
            rhythm="note_8",
            position="upper",
            margin=0.20,
            alternatives=(RhythmCandidate(token_id=101, rhythm="note_4", prob=0.25),),
        )
        trace[st_bar1] = DecodeTraceStep(
            step=st_bar1,
            rhythm="note_4",
            position="upper",
            margin=0.01,  # Lowest margin overall, but inside clean bar 1!
            alternatives=(RhythmCandidate(token_id=102, rhythm="note_8", prob=0.45),),
        )
        trace[st_bar2] = DecodeTraceStep(
            step=st_bar2,
            rhythm="note_8",
            position="upper",
            margin=0.30,
            alternatives=(RhythmCandidate(token_id=103, rhythm="note_4", prob=0.20),),
        )
        snaps = {
            st: DecoderSnapshot(
                step=st, cache=[], prefix_symbols=raw_syms[:st], last_tokens=(0,) * 5
            )
            for st in (st_bar0, st_bar1, st_bar2)
        }
        branched_steps: list[tuple[int, int | None]] = []

        def fake_branch(
            snap: DecoderSnapshot, forced_id: int, stop_bars: int | None
        ) -> list[EncodedSymbol]:
            branched_steps.append((snap.step, stop_bars))
            if snap.step == st_bar0 and forced_id == 101:
                return header + bar0_good
            if snap.step == st_bar2 and forced_id == 103:
                return header + bar0_bad + bar1_clean + bar2_good
            return raw_syms

        staff = _make_grand_staff()
        dummy_img = np.full((256, 1280), 255, dtype=np.uint8)
        base_score = score_staff_measures(
            raw_syms, _measures_from(raw_syms), Fraction(1, 1), is_grandstaff=True
        )
        self.assertEqual(base_score.anomalous_bars, (0, 2))

        fixed, final_score, desc = refine_staff_with_kv_branching(
            dummy_img,
            staff,
            lambda pt: pt,
            base_score,
            lambda _img: (raw_syms, trace, snaps, fake_branch),
            lambda syms, _img, _st, _tp: syms,
            lambda syms: score_staff_measures(
                syms, _measures_from(syms), Fraction(1, 1), is_grandstaff=True
            ),
        )
        self.assertIsNotNone(fixed)
        self.assertTrue(final_score.is_clean())
        self.assertIsNotNone(desc)
        # Clean bar 1 must never be branched; both bad bars fixed with bar-bounded decode (stop=1).
        self.assertEqual(branched_steps, [(st_bar0, 1), (st_bar2, 1)])

    def test_shifted_barline_falls_back_to_full_tail_decode(self) -> None:
        header = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        bar0_bad = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8"], ["note_4"] * 4), 400.0
        )
        bar1_clean = _with_barline_x(_make_bar(["note_4"] * 4, ["note_4"] * 4), 800.0)
        raw_syms = header + bar0_bad + bar1_clean

        bar0_shifted = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8", "note_8", "note_8"], ["note_4"] * 4),
            550.0,  # Shifted by +150px (> 40px tolerance)
        )
        full_good = header + bar0_shifted + bar1_clean

        st = len(header) + 2
        trace = [DecodeTraceStep(i, s.rhythm, s.position, 0.99, ()) for i, s in enumerate(raw_syms)]
        trace[st] = DecodeTraceStep(
            st, "note_8", "upper", 0.25, (RhythmCandidate(201, "note_4", 0.30),)
        )
        snaps = {st: DecoderSnapshot(st, [], raw_syms[:st], (0,) * 5)}
        calls: list[int | None] = []

        def fake_branch(
            _snap: DecoderSnapshot, _fid: int, stop_bars: int | None
        ) -> list[EncodedSymbol]:
            calls.append(stop_bars)
            return (header + bar0_shifted) if stop_bars == 1 else full_good

        base_score = score_staff_measures(
            raw_syms, _measures_from(raw_syms), Fraction(1, 1), is_grandstaff=True
        )
        fixed, final_score, _ = refine_staff_with_kv_branching(
            np.full((256, 1280), 255, dtype=np.uint8),
            _make_grand_staff(),
            lambda pt: pt,
            base_score,
            lambda _img: (raw_syms, trace, snaps, fake_branch),
            lambda syms, _img, _st, _tp: syms,
            lambda syms: score_staff_measures(
                syms, _measures_from(syms), Fraction(1, 1), is_grandstaff=True
            ),
        )
        self.assertEqual(calls, [1, None])
        self.assertIsNotNone(fixed)
        self.assertTrue(final_score.is_clean())

    def test_refine_anomalous_staffs_skips_kv_when_image_tta_fixes_staff(self) -> None:
        page = np.full((900, 1700), 255, dtype=np.uint8)
        debug = Debug(page, "mixed.png", debug=False)
        st0 = _make_grand_staff(y_top=120.0)
        st1 = _make_grand_staff(y_top=520.0)
        ms = [MultiStaff([st0], []), MultiStaff([st1], [])]
        clean_s0 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("timeSignature_4/4"),
            *_make_bar(["note_4"] * 4, ["note_4"] * 4),
        ]
        bad_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(["note_4", "note_4", "note_8", "note_8", "note_8"], ["note_4"] * 4),
        ]
        fixed_s1 = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
            *_make_bar(
                ["note_4", "note_4", "note_8", "note_8", "note_8", "note_8"], ["note_4"] * 4
            ),
        ]
        raw = {(0, 0): clean_s0, (1, 0): bad_s1}
        kv_calls = 0

        def fake_kv(_img: np.ndarray):
            nonlocal kv_calls
            kv_calls += 1
            return ([], [], {}, lambda _s, _f, _b: [])

        out = refine_anomalous_staffs(
            debug,
            ms,
            [(0,), (0,)],
            raw,
            page,
            StaffRegions(ms),
            lambda _i, _o, _img, _s, _tp: fixed_s1,
            prepared_base={(1, 0): (np.full((256, 1280), 255, dtype=np.uint8), st1, lambda p: p)},
            kv_trace_fn=fake_kv,
            postprocess_fn=lambda syms, _img, _st, _tp: syms,
        )
        self.assertEqual(kv_calls, 0)
        self.assertEqual(out[1, 0], fixed_s1)

    def test_single_bar_beam_search_recovers_multi_error_bar_after_1step_fails(self) -> None:
        header = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        # Bar 0: TWO simultaneous rhythm errors (2 quarters misread as 2 eighths -> 3/4).
        bar0_bad = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_8", "note_8"], ["note_4"] * 4), 400.0
        )
        bar1_clean = _with_barline_x(_make_bar(["note_4"] * 4, ["note_4"] * 4), 800.0)
        raw_syms = header + bar0_bad + bar1_clean
        bar0_good = _with_barline_x(_make_bar(["note_4"] * 4, ["note_4"] * 4), 402.0)

        st0 = len(header) + 2
        st1 = len(header) + 4
        trace = [DecodeTraceStep(i, s.rhythm, s.position, 0.99, ()) for i, s in enumerate(raw_syms)]
        trace[st0] = DecodeTraceStep(
            st0, "note_8", "upper", 0.20, (RhythmCandidate(10, "note_4", 0.30),)
        )
        trace[st1] = DecodeTraceStep(
            st1, "note_8", "upper", 0.25, (RhythmCandidate(10, "note_4", 0.28),)
        )
        snaps = {st: DecoderSnapshot(st, [], raw_syms[:st], (0,) * 5) for st in (st0, st1)}
        bar_starts = {
            0: DecoderSnapshot(0, [], [], (1, 0, 0, 0, 0)),
            len(header) + len(bar0_bad): DecoderSnapshot(
                len(header) + len(bar0_bad), [], raw_syms[: len(header) + len(bar0_bad)], (0,) * 5
            ),
        }
        beam_calls: list[tuple[int, float | None]] = []

        # 1-step branch only fixes ONE of the two eighths (still bad: 3.5/4), so Phase B1 rejects.
        bar0_half_fixed = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_4", "note_8"], ["note_4"] * 4), 400.0
        )

        def fake_branch(
            _snap: DecoderSnapshot, _fid: int, _stop: int | None
        ) -> list[EncodedSymbol]:
            return header + bar0_half_fixed

        def fake_beam(
            snap: DecoderSnapshot, _max_steps: int, orig_x: float | None
        ) -> list[tuple[float, list[EncodedSymbol]]]:
            beam_calls.append((snap.step, orig_x))
            return [(-0.05, header + bar0_bad), (-0.12, header + bar0_good)]

        base_score = score_staff_measures(
            raw_syms, _measures_from(raw_syms), Fraction(1, 1), is_grandstaff=True
        )
        fixed, final_score, desc = refine_staff_with_kv_branching(
            np.full((256, 1280), 255, dtype=np.uint8),
            _make_grand_staff(),
            lambda pt: pt,
            base_score,
            lambda _img: KvTraceSession(
                raw_symbols=raw_syms,
                trace=trace,
                snapshots=snaps,
                branch_fn=fake_branch,
                bar_start_snapshots=bar_starts,
                beam_bar_fn=fake_beam,
            ),
            lambda syms, _img, _st, _tp: syms,
            lambda syms: score_staff_measures(
                syms, _measures_from(syms), Fraction(1, 1), is_grandstaff=True
            ),
        )
        self.assertIsNotNone(fixed)
        self.assertTrue(final_score.is_clean())
        self.assertEqual(desc, "beam:b0")
        self.assertEqual(beam_calls, [(0, 400.0)])

    def test_single_bar_beam_search_skipped_when_1step_kv_already_cleans_staff(self) -> None:
        header = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        bar0_bad = _with_barline_x(
            _make_bar(["note_4", "note_4", "note_4", "note_8"], ["note_4"] * 4), 400.0
        )
        bar0_good = _with_barline_x(_make_bar(["note_4"] * 4, ["note_4"] * 4), 400.0)
        raw_syms = header + bar0_bad
        st0 = len(header) + 6
        trace = [DecodeTraceStep(i, s.rhythm, s.position, 0.99, ()) for i, s in enumerate(raw_syms)]
        trace[st0] = DecodeTraceStep(
            st0, "note_8", "upper", 0.20, (RhythmCandidate(10, "note_4", 0.30),)
        )
        beam_called = False

        def fake_beam(
            _snap: DecoderSnapshot, _max_steps: int, _orig_x: float | None
        ) -> list[tuple[float, list[EncodedSymbol]]]:
            nonlocal beam_called
            beam_called = True
            return []

        base_score = score_staff_measures(
            raw_syms, _measures_from(raw_syms), Fraction(1, 1), is_grandstaff=True
        )
        fixed, final_score, desc = refine_staff_with_kv_branching(
            np.full((256, 1280), 255, dtype=np.uint8),
            _make_grand_staff(),
            lambda pt: pt,
            base_score,
            lambda _img: KvTraceSession(
                raw_symbols=raw_syms,
                trace=trace,
                snapshots={st0: DecoderSnapshot(st0, [], raw_syms[:st0], (0,) * 5)},
                branch_fn=lambda _s, _f, _b: header + bar0_good,
                bar_start_snapshots={0: DecoderSnapshot(0, [], [], (1, 0, 0, 0, 0))},
                beam_bar_fn=fake_beam,
            ),
            lambda syms, _img, _st, _tp: syms,
            lambda syms: score_staff_measures(
                syms, _measures_from(syms), Fraction(1, 1), is_grandstaff=True
            ),
        )
        self.assertIsNotNone(fixed)
        self.assertTrue(final_score.is_clean())
        self.assertFalse(beam_called)
        self.assertEqual(desc, f"s{st0}:note_8->note_4")

    def test_is_compatible_rhythmic_branch_enforces_aux_head_contract(self) -> None:
        for src, dst in (
            ("note_8", "note_16"),
            ("note_4", "note_4."),
            ("rest_8", "rest_4"),
            ("note_8", "rest_8"),
            ("note_8", "chord"),
            ("rest_8", "chord"),
        ):
            self.assertTrue(is_compatible_rhythmic_branch(src, dst), f"{src}->{dst}")
        for src, dst in (
            ("rest_8", "note_8"),
            ("chord", "note_8"),
            ("chord", "rest_8"),
            ("note_8", "rest_8G"),
            ("note_8", "barline"),
            ("barline", "note_8"),
        ):
            self.assertFalse(is_compatible_rhythmic_branch(src, dst), f"{src}->{dst}")

    def test_branch_and_beam_coerce_aux_heads_and_preserve_leading_repeat_start(self) -> None:
        cfg = default_config

        def _make_stub_decoder() -> ScoreDecoder:
            dec = ScoreDecoder.__new__(ScoreDecoder)
            dec.config = cfg
            dec.max_seq_len = 32
            dec.eos_token = cfg.eos_token
            dec.device = "cpu"
            dec.device_id = 0
            dec.output_names = []
            dec.inv_rhythm_vocab = {v: k for k, v in cfg.rhythm_vocab.items()}
            dec.inv_pitch_vocab = {v: k for k, v in cfg.pitch_vocab.items()}
            dec.inv_lift_vocab = {v: k for k, v in cfg.lift_vocab.items()}
            dec.inv_articulation_vocab = {v: k for k, v in cfg.articulation_vocab.items()}
            dec.inv_slur_vocab = {v: k for k, v in cfg.slur_vocab.items()}
            dec.inv_position_vocab = {v: k for k, v in cfg.position_vocab.items()}
            dec.pitch_nonote_id = cfg.pitch_vocab[nonote]
            dec.pitch_empty_id = cfg.pitch_vocab[empty]
            dec.lift_nonote_id = cfg.lift_vocab[nonote]
            dec.lift_empty_id = cfg.lift_vocab[empty]
            dec.art_nonote_id = cfg.articulation_vocab[nonote]
            dec.art_empty_id = cfg.articulation_vocab[empty]
            dec.slur_nonote_id = cfg.slur_vocab[nonote]
            dec.slur_empty_id = cfg.slur_vocab[empty]
            dec.pos_nonote_id = cfg.position_vocab[nonote]
            dec.init_cache = lambda cache_len=0: ([], [], [])  # type: ignore[method-assign]
            return dec

        def _logits(size: int, peak: int, second: tuple[int, float] | None = None) -> np.ndarray:
            arr = np.full(size, -20.0, dtype=np.float32)
            arr[peak] = 2.0
            if second is not None:
                arr[second[0]] = second[1]
            return arr

        # 1) branch_from_snapshot forcing note_8 -> rest_8 and note_8 -> chord
        for forced_tok, exp_pitch, exp_pos in (
            ("rest_8", empty, "upper"),
            ("chord", nonote, nonote),
        ):
            dec = _make_stub_decoder()
            seen_last_tokens: list[tuple[int, int, int, int, int]] = []

            def _run_branch(step, last_tokens, _ctx, cache, _kin, _on, _log=seen_last_tokens):
                _log.append(last_tokens)
                if step == 0:
                    return (
                        cache,
                        _logits(len(cfg.rhythm_vocab), cfg.rhythm_vocab["note_8"]),
                        _logits(len(cfg.pitch_vocab), cfg.pitch_vocab["C5"]),
                        _logits(len(cfg.lift_vocab), cfg.lift_vocab["#"]),
                        _logits(len(cfg.position_vocab), cfg.position_vocab["upper"]),
                        _logits(len(cfg.articulation_vocab), cfg.articulation_vocab["accent"]),
                        _logits(len(cfg.slur_vocab), cfg.slur_vocab["slurStart"]),
                        np.array([[100.0, 50.0]], dtype=np.float32),
                    )
                return (
                    cache,
                    _logits(len(cfg.rhythm_vocab), cfg.eos_token),
                    _logits(len(cfg.pitch_vocab), cfg.pitch_vocab[nonote]),
                    _logits(len(cfg.lift_vocab), cfg.lift_vocab[nonote]),
                    _logits(len(cfg.position_vocab), cfg.position_vocab[nonote]),
                    _logits(len(cfg.articulation_vocab), cfg.articulation_vocab[nonote]),
                    _logits(len(cfg.slur_vocab), cfg.slur_vocab[nonote]),
                    np.array([[200.0, 50.0]], dtype=np.float32),
                )

            dec._run_step = _run_branch  # type: ignore[method-assign]
            snap = DecoderSnapshot(step=0, cache=[], prefix_symbols=[], last_tokens=(1, 0, 0, 0, 0))
            out = dec.branch_from_snapshot(
                snap, cfg.rhythm_vocab[forced_tok], context=np.zeros((1, 2, 4), dtype=np.float32)
            )
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].rhythm, forced_tok)
            self.assertEqual(out[0].pitch, exp_pitch)
            self.assertEqual(out[0].lift, exp_pitch)
            self.assertEqual(out[0].articulation, exp_pitch)
            self.assertEqual(out[0].slur, exp_pitch)
            self.assertEqual(out[0].position, exp_pos)
            # Autoregressive feedback fed to step 1 must also carry coerced aux token IDs
            self.assertEqual(len(seen_last_tokens), 2)
            self.assertEqual(
                seen_last_tokens[1],
                (
                    cfg.rhythm_vocab[forced_tok],
                    cfg.pitch_vocab[exp_pitch],
                    cfg.lift_vocab[exp_pitch],
                    cfg.articulation_vocab[exp_pitch],
                    cfg.slur_vocab[exp_pitch],
                ),
            )

        # 2) beam_search_bar: leading repeatStart must NOT drop the beam; note->rest coerces
        #    aux heads while rest->note is blocked by is_compatible_rhythmic_branch.
        dec = _make_stub_decoder()

        def _run_beam(step, _last_tokens, _ctx, cache, _kin, _on):
            if step == 0:
                return (
                    cache,
                    _logits(len(cfg.rhythm_vocab), cfg.rhythm_vocab["repeatStart"]),
                    _logits(len(cfg.pitch_vocab), cfg.pitch_vocab[nonote]),
                    _logits(len(cfg.lift_vocab), cfg.lift_vocab[nonote]),
                    _logits(len(cfg.position_vocab), cfg.position_vocab[nonote]),
                    _logits(len(cfg.articulation_vocab), cfg.articulation_vocab[nonote]),
                    _logits(len(cfg.slur_vocab), cfg.slur_vocab[nonote]),
                    np.array([[20.0, 50.0]], dtype=np.float32),
                )
            if step == 1:
                # Top-1 note_8 (C5), close alt rest_8 -> allowed & must coerce pitch to "_"
                return (
                    cache,
                    _logits(
                        len(cfg.rhythm_vocab),
                        cfg.rhythm_vocab["note_8"],
                        (cfg.rhythm_vocab["rest_8"], 1.5),
                    ),
                    _logits(len(cfg.pitch_vocab), cfg.pitch_vocab["C5"]),
                    _logits(len(cfg.lift_vocab), cfg.lift_vocab["#"]),
                    _logits(len(cfg.position_vocab), cfg.position_vocab["upper"]),
                    _logits(len(cfg.articulation_vocab), cfg.articulation_vocab["accent"]),
                    _logits(len(cfg.slur_vocab), cfg.slur_vocab[empty]),
                    np.array([[100.0, 50.0]], dtype=np.float32),
                )
            if step == 2:
                # Top-1 rest_4, close alt note_4 -> disallowed (would emit empty-pitch note)
                return (
                    cache,
                    _logits(
                        len(cfg.rhythm_vocab),
                        cfg.rhythm_vocab["rest_4"],
                        (cfg.rhythm_vocab["note_4"], 1.5),
                    ),
                    _logits(len(cfg.pitch_vocab), cfg.pitch_vocab[empty]),
                    _logits(len(cfg.lift_vocab), cfg.lift_vocab[empty]),
                    _logits(len(cfg.position_vocab), cfg.position_vocab["upper"]),
                    _logits(len(cfg.articulation_vocab), cfg.articulation_vocab[empty]),
                    _logits(len(cfg.slur_vocab), cfg.slur_vocab[empty]),
                    np.array([[200.0, 50.0]], dtype=np.float32),
                )
            return (
                cache,
                _logits(len(cfg.rhythm_vocab), cfg.rhythm_vocab["barline"]),
                _logits(len(cfg.pitch_vocab), cfg.pitch_vocab[nonote]),
                _logits(len(cfg.lift_vocab), cfg.lift_vocab[nonote]),
                _logits(len(cfg.position_vocab), cfg.position_vocab[nonote]),
                _logits(len(cfg.articulation_vocab), cfg.articulation_vocab[nonote]),
                _logits(len(cfg.slur_vocab), cfg.slur_vocab[nonote]),
                np.array([[300.0, 50.0]], dtype=np.float32),
            )

        dec._run_step = _run_beam  # type: ignore[method-assign]
        snap0 = DecoderSnapshot(step=0, cache=[], prefix_symbols=[], last_tokens=(1, 0, 0, 0, 0))
        hyps = dec.beam_search_bar(
            snap0,
            context=np.zeros((1, 2, 4), dtype=np.float32),
            eligible_pair_fn=is_compatible_rhythmic_branch,
            expected_barline_x=300.0,
        )
        # Exactly 2 completed bars: [repeatStart, note_8, rest_4, barline] and
        # [repeatStart, rest_8, rest_4, barline]; rest_4->note_4 was blocked.
        self.assertEqual(len(hyps), 2)
        bar_rhythms = [[s.rhythm for s in bar] for _, bar in hyps]
        self.assertIn(["repeatStart", "note_8", "rest_4", "barline"], bar_rhythms)
        self.assertIn(["repeatStart", "rest_8", "rest_4", "barline"], bar_rhythms)
        rest_bar = next(bar for _, bar in hyps if bar[1].rhythm == "rest_8")
        self.assertEqual(rest_bar[1].pitch, empty)
        self.assertEqual(rest_bar[1].lift, empty)
        self.assertEqual(rest_bar[1].articulation, empty)
        self.assertEqual(rest_bar[1].position, "upper")

    def test_builder_never_renders_rest_rhythm_as_pitched_note(self) -> None:
        voice = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("timeSignature4/4"),
            EncodedSymbol(
                "rest_4", pitch="C5", lift="#", articulation=empty, slur=empty, position="upper"
            ),
            EncodedSymbol(
                "note_4", pitch="E5", lift=empty, articulation=empty, slur=empty, position="upper"
            ),
            EncodedSymbol(
                "note_2", pitch="G5", lift=empty, articulation=empty, slur=empty, position="upper"
            ),
            EncodedSymbol("barline"),
        ]
        part = xml_model.Part("P1", "Piano")
        measures = PartBuilder(voice, part, None, None).build()
        notes = [it for it in measures[0].items if isinstance(it, xml_model.Note)]
        self.assertIsNone(notes[0].pitch)
        self.assertEqual(notes[0].type, "quarter")
        pitched = [n for n in notes if n.pitch is not None]
        self.assertEqual([n.pitch.step for n in pitched if n.pitch is not None], ["E", "G"])

    def test_deferred_cross_kv_and_empty_context_step_contract(self) -> None:
        cfg = default_config
        dec = ScoreDecoder.__new__(ScoreDecoder)
        dec.config = cfg
        dec.max_seq_len = 16
        dec.eos_token = cfg.eos_token
        dec.device = "cpu"
        dec.device_id = 0
        dec.output_names = []
        dec.inv_rhythm_vocab = {v: k for k, v in cfg.rhythm_vocab.items()}
        dec.inv_pitch_vocab = {v: k for k, v in cfg.pitch_vocab.items()}
        dec.inv_lift_vocab = {v: k for k, v in cfg.lift_vocab.items()}
        dec.inv_articulation_vocab = {v: k for k, v in cfg.articulation_vocab.items()}
        dec.inv_slur_vocab = {v: k for k, v in cfg.slur_vocab.items()}
        dec.inv_position_vocab = {v: k for k, v in cfg.position_vocab.items()}
        dec.pitch_nonote_id = cfg.pitch_vocab[nonote]
        dec.pitch_empty_id = cfg.pitch_vocab[empty]
        dec.lift_nonote_id = cfg.lift_vocab[nonote]
        dec.lift_empty_id = cfg.lift_vocab[empty]
        dec.art_nonote_id = cfg.articulation_vocab[nonote]
        dec.art_empty_id = cfg.articulation_vocab[empty]
        dec.slur_nonote_id = cfg.slur_vocab[nonote]
        dec.slur_empty_id = cfg.slur_vocab[empty]
        dec.pos_nonote_id = cfg.position_vocab[nonote]

        class _FakeOrtVal:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def numpy(self) -> np.ndarray:
                return self._arr

        cross_k = np.full((1, 8, 4, 2), 7.0, dtype=np.float32)
        cross_v = np.full((1, 8, 4, 2), 9.0, dtype=np.float32)
        dec.init_cache = lambda cache_len=0: (  # type: ignore[method-assign]
            [_FakeOrtVal(np.zeros((1, 8, 0, 2), dtype=np.float32)) for _ in range(4)],
            ["c0", "c1", "c2", "c3"],
            ["o0", "o1", "o2", "o3"],
        )

        seen_ctx_lens: list[int] = []
        seen_branch_caches: list[list[np.ndarray]] = []

        def _logits(size: int, peak: int, second: tuple[int, float] | None = None) -> np.ndarray:
            arr = np.full(size, -20.0, dtype=np.float32)
            arr[peak] = 2.0
            if second is not None:
                arr[second[0]] = second[1]
            return arr

        def _run_step(step, _last, ctx, cache, _kin, _on):
            seen_ctx_lens.append(int(ctx.shape[1]))
            if step >= 1 and hasattr(cache[2], "numpy"):
                seen_branch_caches.append([c.numpy() for c in cache])
            next_self = np.full((1, 8, step + 1, 2), float(step + 1), dtype=np.float32)
            next_cache = [
                _FakeOrtVal(next_self),
                _FakeOrtVal(next_self),
                _FakeOrtVal(cross_k),
                _FakeOrtVal(cross_v),
            ]
            if step == 0:
                r = _logits(len(cfg.rhythm_vocab), cfg.rhythm_vocab["note_4"])
            elif step == 1:
                r = _logits(
                    len(cfg.rhythm_vocab),
                    cfg.rhythm_vocab["note_8"],
                    (cfg.rhythm_vocab["note_4"], 1.5),
                )
            else:
                r = _logits(len(cfg.rhythm_vocab), cfg.eos_token)
            return (
                next_cache,
                r,
                _logits(len(cfg.pitch_vocab), cfg.pitch_vocab["C5"]),
                _logits(len(cfg.lift_vocab), cfg.lift_vocab[empty]),
                _logits(len(cfg.position_vocab), cfg.position_vocab["upper"]),
                _logits(len(cfg.articulation_vocab), cfg.articulation_vocab[empty]),
                _logits(len(cfg.slur_vocab), cfg.slur_vocab[empty]),
                np.array([[50.0, 50.0]], dtype=np.float32),
            )

        dec._run_step = _run_step  # type: ignore[method-assign]
        ctx = np.ones((1, 4, 8), dtype=np.float32)
        bar_starts: dict[int, DecoderSnapshot] = {}
        syms, _trace, snaps = dec.generate_with_trace(
            ctx,
            bar_start_snapshots=bar_starts,
            omit_cross_kv=True,
        )
        self.assertEqual([s.rhythm for s in syms], ["note_4", "note_8"])
        # Step 0 receives full context (len=4); step >= 1 receives empty context (len=0).
        self.assertEqual(seen_ctx_lens, [4, 0, 0])
        self.assertIn(1, snaps)
        snap1 = snaps[1]
        self.assertTrue(snap1.cross_kv_omitted)
        self.assertIsNotNone(snap1.cache[0])
        self.assertIsNotNone(snap1.cache[1])
        self.assertIsNone(snap1.cache[2])
        self.assertIsNone(snap1.cache[3])

        # Rehydrate via compute_cross_kv and branch cleanly.
        cross_kv = dec.compute_cross_kv(ctx)
        self.assertTrue(np.array_equal(cross_kv[2], cross_k))
        self.assertTrue(np.array_equal(cross_kv[3], cross_v))
        seen_branch_caches.clear()
        branched = dec.branch_from_snapshot(
            snap1, cfg.rhythm_vocab["note_4"], context=ctx, cross_kv=cross_kv
        )
        self.assertEqual([s.rhythm for s in branched], ["note_4", "note_4"])
        self.assertTrue(np.array_equal(seen_branch_caches[0][2], cross_k))
        self.assertTrue(np.array_equal(seen_branch_caches[0][3], cross_v))

    def test_segnet_gray_patch_matches_bgr_extract_and_worker_count(self) -> None:
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, size=(350, 340), dtype=np.uint8)
        bgr_chw = np.transpose(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (2, 0, 1)).astype(np.float32)
        for y, x in [(0, 0), (30, 20), (300, 290)]:
            got = _extract_gray_patch_3ch(gray, y, x, 320)
            exp = extract_patch(bgr_chw, y, x, 320)
            self.assertTrue(np.array_equal(got, exp))

        self.assertEqual(1, _segnet_worker_count(use_gpu_inference=True))
        with patch.dict(os.environ, {"KD_ORT_THREADS": "4"}, clear=True):
            self.assertEqual(4, _segnet_worker_count(use_gpu_inference=False))
        with patch.dict(os.environ, {"KD_ORT_THREADS": "4", "HOMR_SEGNET_WORKERS": "2"}, clear=True):
            self.assertEqual(2, _segnet_worker_count(use_gpu_inference=False))


if __name__ == "__main__":
    unittest.main()
