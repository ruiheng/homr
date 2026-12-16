import unittest
from fractions import Fraction

import numpy as np

from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.music_xml.tokens import SymbolChord, _split_measures, split_mixed_chords
from homr.staff_regions import StaffRegions
from homr.staff_tta import (
    StaffScore,
    StaffTtaSpec,
    is_staff_nearly_straight,
    prepare_staff_variant,
    refine_anomalous_staffs,
    score_staff_measures,
    should_accept_candidate,
    true_unit_size,
)
from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords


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


if __name__ == "__main__":
    unittest.main()
