import unittest
from fractions import Fraction

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.music_xml.builder import PartBuilder
from homr.music_xml.model import Part
from homr.music_xml.tokens import (
    group_into_chords,
    reconcile_time_signature_tokens,
)
from homr.staff_relations import (
    GRAND_STAFF,
    SAME_SYSTEM,
    SEPARATE,
    extend_systems_by_ink,
    group_staffs,
)
from homr.system_repair import find_false_grandstaff_splits
from homr.transformer.vocabulary import EncodedSymbol


def _mk_single_staff(x0: float, x1: float, y0: float, unit: float = 10.0) -> Staff:
    ys = [y0 + k * unit for k in range(5)]
    return Staff([StaffPoint(x0, ys, 0.0), StaffPoint(x1, ys, 0.0)])


def _mk_grand_staff(
    x0: float, x1: float, y0: float, prob: float = 1.0, unit: float = 10.0
) -> Staff:
    u = _mk_single_staff(x0, x1, y0, unit)
    l = _mk_single_staff(x0, x1, y0 + 10 * unit, unit)
    merged = u.merge(l)
    merged.grandstaff_prob = prob
    return merged


def _sym(rhythm: str, pitch: str = "_", pos: str = "upper") -> EncodedSymbol:
    blank = "." if pitch == "." else "_"
    return EncodedSymbol(rhythm, pitch, blank, blank, blank, pos)


class TestGroupStaffsHardening(unittest.TestCase):
    def test_rejected_grand_staff_and_width_mismatch_do_not_merge_systems(self) -> None:
        # Three 2-staff piano rows: top two narrow (920px, illustration on right), bottom wide (1430px).
        staffs = [
            _mk_single_staff(220, 1140, 200),
            _mk_single_staff(220, 1140, 320),
            _mk_single_staff(220, 1140, 500),
            _mk_single_staff(220, 1140, 620),
            _mk_single_staff(220, 1650, 800),
            _mk_single_staff(220, 1650, 920),
        ]
        pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
        probs = np.array(
            [
                [0.00, 0.00, 1.00],  # real grand staff 1
                [0.41, 0.06, 0.54],  # rejected grand staff between rows 1 & 2 (SAME_SYSTEM=0.06 < SEPARATE=0.41)
                [0.00, 0.00, 1.00],  # real grand staff 2
                [0.29, 0.64, 0.07],  # width-incompatible (920 vs 1430 = 0.64 < 0.78)
                [0.00, 0.00, 1.00],  # real grand staff 3
            ],
            dtype=np.float32,
        )
        grouped = group_staffs(staffs, pairs, probs)
        self.assertEqual([len(row.staffs) for row in grouped], [1, 1, 1])
        self.assertTrue(all(row.staffs[0].is_grandstaff for row in grouped))
        self.assertAlmostEqual(grouped[0].staffs[0].grandstaff_prob, 1.0, places=4)

    def test_parallel_width_compatible_system_still_merges(self) -> None:
        staffs = [
            _mk_single_staff(200, 1400, 200),  # voice
            _mk_single_staff(200, 1400, 380),  # piano RH
            _mk_single_staff(200, 1400, 500),  # piano LH
        ]
        pairs = [(0, 1), (1, 2)]
        probs = np.array(
            [
                [0.05, 0.90, 0.05],  # SAME_SYSTEM beats SEPARATE, widths match
                [0.00, 0.00, 1.00],  # grand staff
            ],
            dtype=np.float32,
        )
        grouped = group_staffs(staffs, pairs, probs)
        self.assertEqual([len(row.staffs) for row in grouped], [2])
        self.assertFalse(grouped[0].staffs[0].is_grandstaff)
        self.assertTrue(grouped[0].staffs[1].is_grandstaff)


class TestFalseGrandstaffSplits(unittest.TestCase):
    def test_splits_low_confidence_same_clef_grandstaff(self) -> None:
        g = _mk_grand_staff(160, 1400, 150, prob=0.58)
        staffs = [MultiStaff([g], [])]
        raw = {
            (0, 0): [
                _sym("clef_F4", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ]
        }
        self.assertEqual(find_false_grandstaff_splits(staffs, raw), [0])

    def test_keeps_high_confidence_or_standard_grandstaff_page(self) -> None:
        # High-confidence brace (0.95) on a real double-bass-clef piano line must NOT split
        g_hi = _mk_grand_staff(160, 1400, 150, prob=0.95)
        raw_hi = {
            (0, 0): [
                _sym("clef_F4", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ]
        }
        self.assertEqual(find_false_grandstaff_splits([MultiStaff([g_hi], [])], raw_hi), [])

        # Presence of another standard (G2, F4) grand staff on the page protects same-clef lines
        g_std = _mk_grand_staff(160, 1400, 150, prob=0.99)
        g_low = _mk_grand_staff(160, 1400, 500, prob=0.60)
        raw_mix = {
            (0, 0): [
                _sym("clef_G2", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ],
            (1, 0): [
                _sym("clef_F4", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ],
        }
        self.assertEqual(
            find_false_grandstaff_splits([MultiStaff([g_std], []), MultiStaff([g_low], [])], raw_mix),
            [],
        )

    def test_extend_systems_by_ink_preserves_grandstaff_prob_for_false_split(self) -> None:
        # Low-confidence grand staff truncated on the right, alongside a full-width reference staff.
        g_short = _mk_grand_staff(160, 800, 100, prob=0.58)
        g_full = _mk_grand_staff(160, 1200, 400, prob=0.95)
        ink = np.zeros((700, 1300), dtype=np.uint8)
        # Continuous staff ink extending g_short from x=800 to x=1180 on its upper staff band.
        ink[100:145, 790:1185] = 1
        extended = extend_systems_by_ink([MultiStaff([g_short], []), MultiStaff([g_full], [])], ink)
        ext_short = extended[0].staffs[0]
        self.assertGreater(ext_short.max_x, 1100.0)
        self.assertTrue(ext_short.is_grandstaff)
        self.assertAlmostEqual(ext_short.grandstaff_prob, 0.58, places=4)
        raw = {
            (0, 0): [
                _sym("clef_F4", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ],
            (1, 0): [
                _sym("clef_F4", pos="upper"),
                _sym("chord", ".", "."),
                _sym("clef_F4", pos="lower"),
            ],
        }
        self.assertEqual(find_false_grandstaff_splits(extended, raw), [0])

    def test_staff_derived_methods_preserve_metadata(self) -> None:
        g = _mk_grand_staff(160, 800, 100, prob=0.62)
        ext = g.extend_to_x_range(120, 900)
        self.assertTrue(ext.is_grandstaff)
        self.assertAlmostEqual(ext.grandstaff_prob, 0.62, places=4)
        copied = g.copy()
        self.assertTrue(copied.is_grandstaff)
        self.assertAlmostEqual(copied.grandstaff_prob, 0.62, places=4)
        t_scalar = g.transform_coordinates(lambda pt: (pt[0] + 5.0, pt[1] + 2.0))
        self.assertTrue(t_scalar.is_grandstaff)
        self.assertAlmostEqual(t_scalar.grandstaff_prob, 0.62, places=4)
        t_batch = g.transform_coordinates(
            lambda pt: pt,
            batch_transformation=lambda pts: pts + np.array([5.0, 2.0]),
        )
        self.assertTrue(t_batch.is_grandstaff)
        self.assertAlmostEqual(t_batch.grandstaff_prob, 0.62, places=4)


class TestDoubleAllaBreveAndLeadingBarRest(unittest.TestCase):
    def _make_bar_4_2(self, upper_whole_rest: bool = False) -> list[EncodedSymbol]:
        if upper_whole_rest:
            return [
                _sym("rest_1", "_", "upper"),
                _sym("chord", ".", "."),
                _sym("note_1", "E3", "lower"),
                _sym("note_2", "F3", "lower"),
                _sym("note_2", "A3", "lower"),
                _sym("barline", ".", "."),
            ]
        return [
            _sym("note_2", "C4", "upper"),
            _sym("chord", ".", "."),
            _sym("note_2", "E3", "lower"),
            _sym("note_2", "E4", "upper"),
            _sym("chord", ".", "."),
            _sym("note_2", "G3", "lower"),
            _sym("note_2", "D4", "upper"),
            _sym("chord", ".", "."),
            _sym("note_2", "F3", "lower"),
            _sym("note_2", "C4", "upper"),
            _sym("chord", ".", "."),
            _sym("note_2", "E3", "lower"),
            _sym("barline", ".", "."),
        ]

    def test_upgrades_2_2_to_4_2_even_with_whole_rest_bars(self) -> None:
        voice: list[EncodedSymbol] = [
            _sym("clef_G2", "_", "upper"),
            _sym("chord", ".", "."),
            _sym("clef_F4", "_", "lower"),
            _sym("timeSignature2/2", ".", "."),
        ]
        # 2 bars with upper whole rest (=1.0) alongside 2.0 lower voice + 4 full 4/2 bars
        voice.extend(self._make_bar_4_2(upper_whole_rest=True))
        voice.extend(self._make_bar_4_2(upper_whole_rest=True))
        for _ in range(4):
            voice.extend(self._make_bar_4_2(upper_whole_rest=False))

        reconciled = reconcile_time_signature_tokens(voice)
        ts_toks = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts_toks, ["timeSignature/2"])

        part = Part("P1", True)
        PartBuilder(reconciled, part, None, None).build()
        times = [
            (it.beats, it.beat_type)
            for it in part.measures[0].items
            if it.__class__.__name__ == "Time"
        ]
        self.assertEqual(times, [("4", "2")])

    def test_does_not_upgrade_4_4_to_8_4(self) -> None:
        voice: list[EncodedSymbol] = [
            _sym("clef_G2", "_", "upper"),
            _sym("timeSignature4/4", ".", "."),
        ]
        for _ in range(5):
            voice.extend(self._make_bar_4_2(upper_whole_rest=False))
        reconciled = reconcile_time_signature_tokens(voice)
        ts_toks = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts_toks, ["timeSignature4/4"])

    def test_splits_leading_bar_rest_into_sibling_voice_and_pads_missing_opening_rest(self) -> None:
        # Bach BWV 890 m.1: 3/4 bar with rest_2. wrongly tagged upper2 before 5 eighth notes on upper2
        voice: list[EncodedSymbol] = [
            _sym("clef_G2", "_", "upper"),
            _sym("chord", ".", "."),
            _sym("clef_F4", "_", "lower"),
            _sym("timeSignature3/4", ".", "."),
            _sym("rest_2.", "_", "upper2"),
            _sym("chord", ".", "."),
            _sym("rest_2.", "_", "lower"),
            _sym("note_8", "C5", "upper2"),
            _sym("note_8", "B4", "upper2"),
            _sym("note_8", "A4", "upper2"),
            _sym("note_8", "B4", "upper2"),
            _sym("note_8", "F4", "upper2"),
            _sym("barline", ".", "."),
        ]
        groups = group_into_chords(voice)
        upper_syms = [s for g in groups if g.is_notes() for s in g.timed() if s.position == "upper"]
        upper2_syms = [
            (g.start, s.rhythm)
            for g in groups
            if g.is_notes()
            for s in g.timed()
            if s.position == "upper2"
        ]
        self.assertEqual([s.rhythm for s in upper_syms], ["rest_2."])
        self.assertEqual(
            upper2_syms,
            [
                (Fraction(0), "rest_8"),
                (Fraction(1, 8), "note_8"),
                (Fraction(2, 8), "note_8"),
                (Fraction(3, 8), "note_8"),
                (Fraction(4, 8), "note_8"),
                (Fraction(5, 8), "note_8"),
            ],
        )

    def test_splits_leading_bar_rest_simultaneously_on_both_staves_at_same_group(self) -> None:
        # Both upper2 and lower2 start with a full-bar rest followed by 5 eighth notes starting together.
        voice: list[EncodedSymbol] = [
            _sym("clef_G2", "_", "upper"),
            _sym("chord", ".", "."),
            _sym("clef_F4", "_", "lower"),
            _sym("timeSignature3/4", ".", "."),
            _sym("rest_2.", "_", "upper2"),
            _sym("chord", ".", "."),
            _sym("rest_2.", "_", "lower2"),
            _sym("note_8", "C5", "upper2"),
            _sym("chord", ".", "."),
            _sym("note_8", "E3", "lower2"),
            _sym("note_8", "B4", "upper2"),
            _sym("chord", ".", "."),
            _sym("note_8", "D3", "lower2"),
            _sym("note_8", "A4", "upper2"),
            _sym("chord", ".", "."),
            _sym("note_8", "C3", "lower2"),
            _sym("note_8", "B4", "upper2"),
            _sym("chord", ".", "."),
            _sym("note_8", "D3", "lower2"),
            _sym("note_8", "F4", "upper2"),
            _sym("chord", ".", "."),
            _sym("note_8", "B2", "lower2"),
            _sym("barline", ".", "."),
        ]
        groups = group_into_chords(voice)
        by_pos = {
            pos: [
                (g.start, s.rhythm)
                for g in groups
                if g.is_notes()
                for s in g.timed()
                if s.position == pos
            ]
            for pos in ("upper", "upper2", "lower", "lower2")
        }
        self.assertEqual(by_pos["upper"], [(Fraction(0), "rest_2.")])
        self.assertEqual(by_pos["lower"], [(Fraction(0), "rest_2.")])
        expected_entering = [
            (Fraction(0), "rest_8"),
            (Fraction(1, 8), "note_8"),
            (Fraction(2, 8), "note_8"),
            (Fraction(3, 8), "note_8"),
            (Fraction(4, 8), "note_8"),
            (Fraction(5, 8), "note_8"),
        ]
        self.assertEqual(by_pos["upper2"], expected_entering)
        self.assertEqual(by_pos["lower2"], expected_entering)

        part = Part("P1", True)
        PartBuilder(voice, part, None, None).build()
        self.assertEqual(len(part.measures), 1)

    def test_does_not_split_when_sibling_voice_already_occupied(self) -> None:
        voice: list[EncodedSymbol] = [
            _sym("timeSignature3/4", ".", "."),
            _sym("rest_2.", "_", "upper"),
            _sym("chord", ".", "."),
            _sym("rest_2.", "_", "upper2"),
            _sym("note_8", "C5", "upper2"),
            _sym("barline", ".", "."),
        ]
        groups = group_into_chords(voice)
        upper2_rhythms = [
            s.rhythm for g in groups if g.is_notes() for s in g.timed() if s.position == "upper2"
        ]
        self.assertEqual(upper2_rhythms, ["rest_2.", "note_8"])


if __name__ == "__main__":
    unittest.main()
