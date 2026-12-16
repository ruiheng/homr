# ruff: noqa: E501

import unittest
from fractions import Fraction

from homr.transformer.vocabulary import (
    EncodedSymbol,
    kern_to_symbol_duration,
    remove_duplicated_symbols,
)
from training.transformer.training_vocabulary import (
    read_token_lines,
    token_lines_to_str,
)


def from_rhythm(rhythm: str) -> EncodedSymbol:
    return EncodedSymbol(rhythm)


def remove_tuplet(rhythm: str) -> str:
    return EncodedSymbol(rhythm).remove_tuplet().rhythm


def get_duration(rhythm: str) -> Fraction:
    return EncodedSymbol(rhythm).get_duration().fraction


class TestVocabulary(unittest.TestCase):
    def test_is_tuplet(self) -> None:
        self.assertTrue(from_rhythm("note_12").is_tuplet())
        self.assertTrue(from_rhythm("note_12.").is_tuplet())
        self.assertFalse(from_rhythm("note_4").is_tuplet())
        self.assertTrue(from_rhythm("note_28").is_tuplet())
        self.assertTrue(from_rhythm("note_20").is_tuplet())
        self.assertFalse(from_rhythm("note_16").is_tuplet())
        self.assertFalse(from_rhythm("note_32").is_tuplet())
        self.assertFalse(from_rhythm("clef_F4").is_tuplet())
        self.assertTrue(from_rhythm("rest_12").is_tuplet())
        self.assertFalse(from_rhythm("rest_4").is_tuplet())

    def test_remove_tuplet(self) -> None:
        self.assertEqual(remove_tuplet("note_12"), "note_8")
        self.assertEqual(remove_tuplet("note_12."), "note_8.")
        self.assertEqual(remove_tuplet("note_4"), "note_4")
        self.assertEqual(remove_tuplet("note_28"), "note_16")
        self.assertEqual(remove_tuplet("note_20"), "note_16")
        self.assertEqual(remove_tuplet("note_16"), "note_16")
        self.assertEqual(remove_tuplet("note_32"), "note_32")
        self.assertEqual(remove_tuplet("clef_F4"), "clef_F4")
        self.assertEqual(remove_tuplet("rest_12"), "rest_8")
        self.assertEqual(remove_tuplet("rest_4"), "rest_4")

    def test_remove_redudant_clefs_keys_and_time_signatures(self) -> None:
        symbols = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_F4", position="lower"),
            EncodedSymbol("keySignature_0"),
            EncodedSymbol("timeSignature_/4"),
            EncodedSymbol("note_4"),
            EncodedSymbol("keySignature_0"),
            EncodedSymbol("timeSignature_/4"),
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_G2", position="lower"),
        ]
        result = remove_duplicated_symbols(symbols)
        self.assertEqual(
            result,
            [
                EncodedSymbol("clef_G2", position="upper"),
                EncodedSymbol("clef_F4", position="lower"),
                EncodedSymbol("keySignature_0"),
                EncodedSymbol("timeSignature_/4"),
                EncodedSymbol("note_4"),
                EncodedSymbol("clef_G2", position="lower"),
            ],
        )

    def test_time_signatures_with_another_numerator_are_kept(self) -> None:
        symbols = [
            EncodedSymbol("timeSignature4/2"),
            EncodedSymbol("note_1"),
            EncodedSymbol("timeSignature3/2"),
            EncodedSymbol("note_1"),
            EncodedSymbol("timeSignature3/2"),
        ]
        result = remove_duplicated_symbols(symbols)
        self.assertEqual(
            [s.rhythm for s in result],
            ["timeSignature4/2", "note_1", "timeSignature3/2", "note_1"],
        )

    def test_remove_duplicates_in_chord(self) -> None:
        tokens_str = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_12 B5 _ _ slurStop upper&note_12 G5 _ _ slurStart_slurStop upper&note_12 B5 _ _ slurStop upper
note_12 G5 _ _ _ upper&note_12 D5 # staccato _ upper
note_12 D5 # _ _ upper&note_12 B4 _ staccato _ upper&note_24 D5 # _ _ upper
note_2 B4 _ _ slurStart_slurStop upper&note_4 G4 _ _ _ upper&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
note_4 A4 _ _ _ upper&note_4 F4 # slurStop _ upper&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
barline . . . . ."""
        tokens = read_token_lines(tokens_str.splitlines())
        result = remove_duplicated_symbols(tokens)
        expected = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_12 B5 _ _ slurStart_slurStop upper&note_12 G5 _ _ _ upper
note_12 G5 _ staccato _ upper&note_12 D5 # _ _ upper
note_12 D5 # staccato _ upper&note_12 B4 _ _ _ upper
note_2 B4 _ _ slurStart_slurStop upper&note_4 G4 _ _ _ upper&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
note_4 A4 _ slurStop _ upper&note_4 F4 # _ _ upper&note_4 B3 _ _ _ lower&note_4 D3 # _ _ lower
barline . . . . ."""

        self.maxDiff = None
        self.assertEqual(token_lines_to_str(result), expected)

    def test_durations(self) -> None:
        self.assertEqual(get_duration("note_0"), Fraction(1))
        self.assertEqual(get_duration("note_1"), Fraction(1))
        self.assertEqual(get_duration("note_2"), Fraction(1, 2))
        self.assertEqual(get_duration("note_4"), Fraction(1, 4))
        self.assertEqual(get_duration("note_8"), Fraction(1, 8))
        self.assertEqual(get_duration("note_16"), Fraction(1, 16))
        self.assertEqual(get_duration("note_2."), Fraction(3, 4))
        self.assertEqual(get_duration("note_4."), Fraction(3, 8))
        self.assertEqual(get_duration("note_8."), Fraction(3, 16))
        self.assertEqual(get_duration("note_16."), Fraction(3, 32))
        self.assertEqual(get_duration("note_4.."), Fraction(7, 16))
        self.assertEqual(get_duration("note_12"), Fraction(1, 12))

    def test_remove_incorrect_tuplets(self) -> None:
        tokens = [
            EncodedSymbol("clef_G2", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_1", ".", ".", ".", "."),
            EncodedSymbol("note_8", "F4", "#", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "slurStop", "upper"),
            EncodedSymbol("note_24", "E4", "_", "slurStart", "upper"),
            EncodedSymbol("note_24", "F4", "#", "_", "upper"),
            EncodedSymbol("note_12", "G4", "_", "tieStart", "upper"),
            EncodedSymbol("note_4", "G4", "_", "slurStop_tieStop", "upper"),
            EncodedSymbol("note_8", "F4", "#", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "slurStop", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_1", "D4", "_", "_", "upper"),
            EncodedSymbol("chord", ".", ".", ".", "."),
            EncodedSymbol("rest_0", "D4", "_", "_", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_4", "F4", "#", "slurStop_tieStart", "upper"),
            EncodedSymbol("note_8", "F4", "#", "tieStop", "upper"),
            EncodedSymbol("note_16", "G4", "_", "slurStart", "upper"),
            EncodedSymbol("note_16", "F4", "#", "_", "upper"),
            EncodedSymbol("note_16", "E4", "_", "_", "upper"),
            EncodedSymbol("note_16", "F4", "#", "_", "upper"),
            EncodedSymbol("note_8", "D4", "_", "slurStop", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_2.", "D5", "_", "_", "upper"),
            EncodedSymbol("note_4", "F4", "N", "_", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
        ]
        result = remove_duplicated_symbols(tokens)
        expected = [
            EncodedSymbol("clef_G2", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_1", ".", ".", ".", "."),
            EncodedSymbol("note_8", "F4", "#", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "slurStop", "upper"),
            EncodedSymbol("note_16", "E4", "_", "slurStart", "upper"),
            EncodedSymbol("note_16", "F4", "#", "_", "upper"),
            EncodedSymbol("note_8", "G4", "_", "tieStart", "upper"),
            EncodedSymbol("note_4", "G4", "_", "slurStop_tieStop", "upper"),
            EncodedSymbol("note_8", "F4", "#", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "slurStop", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_1", "D4", "_", "_", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_4", "F4", "#", "slurStop_tieStart", "upper"),
            EncodedSymbol("note_8", "F4", "#", "tieStop", "upper"),
            EncodedSymbol("note_16", "G4", "_", "slurStart", "upper"),
            EncodedSymbol("note_16", "F4", "#", "_", "upper"),
            EncodedSymbol("note_16", "E4", "_", "_", "upper"),
            EncodedSymbol("note_16", "F4", "#", "_", "upper"),
            EncodedSymbol("note_8", "D4", "_", "slurStop", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
            EncodedSymbol("note_2.", "D5", "_", "_", "upper"),
            EncodedSymbol("note_4", "F4", "N", "_", "upper"),
            EncodedSymbol("barline", ".", ".", ".", "."),
        ]

        self.assertEqual(token_lines_to_str(result), token_lines_to_str(expected))

    def test_remove_spurious_tuplets_in_polyphonic_measure(self) -> None:
        # Three 6/4 measures:
        # m1: normal 6/4 baseline
        # m2: upper has 3 spurious note_6 (5/4 total) interleaved with lower 6x note_4 (6/4)
        # m3: upper2 has 1 isolated spurious note_6 (17/12 total) while upper & lower are 6/4
        def sym(rhythm: str, pitch: str, pos: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", pos)

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        ch = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        m1 = [
            sym("note_2.", "B4", "upper"),
            ch,
            sym("note_2.", "G3", "lower"),
            sym("note_2", "B4", "upper"),
            ch,
            sym("note_2.", "E3", "lower"),
            sym("note_4", "B4", "upper"),
            bar,
        ]
        m2 = [
            sym("note_4", "E5", "upper"),
            ch,
            sym("note_4", "G2", "lower"),
            sym("note_4", "D5", "upper"),
            ch,
            sym("note_4", "B2", "lower"),
            sym("note_4", "E5", "upper"),
            ch,
            sym("note_4", "E3", "lower"),
            sym("note_6", "B4", "upper"),
            ch,
            sym("note_4", "G3", "lower"),
            sym("note_6", "A4", "upper"),
            sym("note_4", "B3", "lower"),
            sym("note_6", "G4", "upper"),
            ch,
            sym("note_4", "E3", "lower"),
            bar,
        ]
        m3 = [
            sym("note_2.", "B4", "upper"),
            ch,
            sym("note_4", "B3", "upper2"),
            ch,
            sym("note_2.", "G3", "lower"),
            sym("note_4", "A4", "upper2"),
            sym("note_6", "G4", "upper2"),
            sym("note_2", "B4", "upper"),
            ch,
            sym("note_4", "F4", "upper2"),
            ch,
            sym("note_2.", "E3", "lower"),
            sym("note_4", "E4", "upper2"),
            sym("note_4", "B4", "upper"),
            ch,
            sym("note_4", "D4", "upper2"),
            bar,
        ]
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            ch,
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("keySignature_-3", ".", ".", ".", ".", "."),
        ]
        result = remove_duplicated_symbols(header + m1 + m2 + m3)
        self.assertFalse(any(s.is_tuplet() for s in result))

    def test_preserve_real_triplet_voice_while_cleaning_other_voice(self) -> None:
        # 4/4 measures: lower plays genuine quarter-beat triplets (12x note_12 = 1 whole),
        # while upper in m2 has an isolated spurious note_6. Only upper should be stripped.
        def sym(rhythm: str, pitch: str, pos: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", pos)

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        ch = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        m1 = [sym("note_1", "C5", "upper"), ch, sym("note_1", "C3", "lower"), bar]
        m2 = [
            sym("note_4", "E5", "upper"),
            ch,
            sym("note_12", "C3", "lower"),
            sym("note_12", "E3", "lower"),
            sym("note_12", "G3", "lower"),
            sym("note_6", "F5", "upper"),
            ch,
            sym("note_12", "C3", "lower"),
            sym("note_12", "E3", "lower"),
            sym("note_12", "G3", "lower"),
            sym("note_4", "G5", "upper"),
            ch,
            sym("note_12", "C3", "lower"),
            sym("note_12", "E3", "lower"),
            sym("note_12", "G3", "lower"),
            sym("note_4", "A5", "upper"),
            ch,
            sym("note_12", "C3", "lower"),
            sym("note_12", "E3", "lower"),
            sym("note_12", "G3", "lower"),
            bar,
        ]
        m3 = [sym("note_1", "D5", "upper"), ch, sym("note_1", "G2", "lower"), bar]
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            ch,
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
        ]
        result = remove_duplicated_symbols(header + m1 + m2 + m3)
        upper_rhythms = [
            s.rhythm for s in result if s.position == "upper" and s.rhythm.startswith("note")
        ]
        lower_triplets = [s for s in result if s.position == "lower" and s.rhythm == "note_12"]
        self.assertEqual(
            upper_rhythms, ["note_1", "note_4", "note_4", "note_4", "note_4", "note_1"]
        )
        self.assertEqual(len(lower_triplets), 12)

    def test_only_keep_lower_staff_if_there_is_a_clef(self) -> None:
        tokens = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_1", ".", ".", ".", ".", "."),
            EncodedSymbol("note_8", "F4", "#", "_", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "_", "slurStop", "upper"),
            EncodedSymbol("note_24", "E4", "_", "_", "slurStart", "upper"),
            EncodedSymbol("note_24", "F4", "#", "_", "_", "lower"),
        ]
        result = remove_duplicated_symbols(tokens)
        expected = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_1", ".", ".", ".", ".", "."),
            EncodedSymbol("note_8", "F4", "#", "_", "slurStart", "upper"),
            EncodedSymbol("note_8", "E4", "_", "_", "slurStop", "upper"),
            EncodedSymbol("note_24", "E4", "_", "_", "slurStart", "upper"),
            EncodedSymbol("note_24", "F4", "#", "_", "_", "upper"),
        ]

        self.assertEqual(token_lines_to_str(result), token_lines_to_str(expected))

    def test_only_keep_lower_staff_if_there_is_a_clef_per_line(self) -> None:
        tokens = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("note_4", "E4", "_", "_", "_", "lower"),
            *[EncodedSymbol("note_4", "C5", "_", "_", "_", "upper")] * 4,
            EncodedSymbol("newline"),
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("note_4", "G2", "_", "_", "_", "lower"),
        ]
        result = remove_duplicated_symbols(tokens)
        expected = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("note_4", "E4", "_", "_", "_", "upper"),
            *[EncodedSymbol("note_4", "C5", "_", "_", "_", "upper")] * 4,
            EncodedSymbol("newline"),
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("note_4", "G2", "_", "_", "_", "lower"),
        ]

        self.assertEqual(token_lines_to_str(result), token_lines_to_str(expected))

    def test_tuplet_duration(self) -> None:
        for kern in ["6", "12"]:
            duration = kern_to_symbol_duration(kern)
            self.assertEqual(duration.normal_notes, 2)
            self.assertEqual(duration.actual_notes, 3)

    def test_normal_duration(self) -> None:
        for kern in ["2", "4", "8"]:
            duration = kern_to_symbol_duration(kern)
            self.assertEqual(duration.normal_notes, 1)
            self.assertEqual(duration.actual_notes, 1)

    def test_multirest_count_is_no_tuplet(self) -> None:
        for count in ["3", "5", "7", "12", "15"]:
            rest = EncodedSymbol(f"rest_{count}m")
            self.assertFalse(rest.is_tuplet())
            self.assertEqual(rest.remove_tuplet().rhythm, f"rest_{count}m")
        self.assertEqual(EncodedSymbol("rest_12").remove_tuplet().rhythm, "rest_8")

    def test_partial_beamed_triplet_completed_and_singleton_stripped(self) -> None:
        def sym(rhythm: str, pitch: str, slur: str = "_") -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", slur, "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        header = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper")]
        # m1: baseline 4/4
        m1 = [sym("note_1", "C5"), bar]
        # m2: 1/4 + partial beamed 3-note triplet (note_8 + note_12 + note_12) + 1/4 + 1/4
        m2 = [
            sym("note_4", "G4"),
            sym("note_8", "F4", "beamStart"),
            sym("note_12", "E4", "beamContinue"),
            sym("note_12", "D4", "beamStop"),
            sym("note_4", "E4"),
            sym("note_4", "A3"),
            bar,
        ]
        # m3: real 8th triplet + quarter + stray singleton 8th triplet (note_12) + quarter + eighth
        m3 = [
            sym("note_12", "G5", "beamStart"),
            sym("note_12", "F5", "beamContinue"),
            sym("note_12", "E5", "beamStop"),
            sym("note_4", "F5"),
            sym("note_12", "G5"),
            sym("note_4", "A5"),
            sym("note_8", "F5"),
            bar,
        ]
        m4 = [sym("note_1", "C5"), bar]
        result = remove_duplicated_symbols(header + m1 + m2 + m3 + m4)
        by_bar: list[list[str]] = [[]]
        for s in result:
            if s.rhythm == "barline":
                by_bar.append([])
            elif s.rhythm.startswith("note"):
                by_bar[-1].append(s.rhythm)
        # m2 completed partial triplet to 3x note_12 (exact 4/4)
        self.assertEqual(by_bar[1], ["note_4", "note_12", "note_12", "note_12", "note_4", "note_4"])
        # m3 kept the real 3-note triplet and stripped only the stray singleton note_12 -> note_8
        self.assertEqual(
            by_bar[2], ["note_12", "note_12", "note_12", "note_4", "note_8", "note_4", "note_8"]
        )

    def test_as_triplet_bounds_to_supported_durations(self) -> None:
        self.assertEqual(
            EncodedSymbol("note_1", "C5", "_", "_", "_", "upper").as_triplet().rhythm, "note_1"
        )
        self.assertEqual(
            EncodedSymbol("note_128", "C5", "_", "_", "_", "upper").as_triplet().rhythm, "note_128"
        )
        self.assertEqual(
            EncodedSymbol("note_2", "C5", "_", "_", "_", "upper").as_triplet().rhythm, "note_3"
        )
        self.assertEqual(
            EncodedSymbol("note_8", "C5", "_", "_", "_", "upper").as_triplet().rhythm, "note_12"
        )
        self.assertEqual(
            EncodedSymbol("note_64", "C5", "_", "_", "_", "upper").as_triplet().rhythm, "note_96"
        )

    def test_incomplete_two_note_tuplet_tail_is_stripped(self) -> None:
        def sym(rhythm: str, pitch: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        header = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper")]
        # 3/4 baselines
        m_base = [sym("note_4", "C5"), sym("note_4", "D5"), sym("note_4", "E5"), bar]
        # 5x note_6 (3.333 beats in 3/4): first 3 complete a 2-beat triplet, trailing 2 are invalid
        m_five = [
            sym("note_6", "A4"),
            sym("note_6", "B4"),
            sym("note_6", "C5"),
            sym("note_6", "D5"),
            sym("note_6", "E5"),
            bar,
        ]
        # 1x note_4 + 2x note_6 (2.333 beats in 3/4): trailing 2 note_6 must be stripped -> 3x note_4
        m_two = [sym("note_4", "C4"), sym("note_6", "D3"), sym("note_6", "C4"), bar]
        result = remove_duplicated_symbols(header + m_five + m_two + m_base + m_base)
        by_bar: list[list[str]] = [[]]
        for s in result:
            if s.rhythm == "barline":
                by_bar.append([])
            elif s.rhythm.startswith("note"):
                by_bar[-1].append(s.rhythm)
        self.assertEqual(by_bar[0], ["note_6", "note_6", "note_6", "note_4", "note_4"])
        self.assertEqual(by_bar[1], ["note_4", "note_4", "note_4"])

    def test_partial_sextuplet_beam_group_is_completed(self) -> None:
        def sym(rhythm: str, pitch: str, slur: str = "_") -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", slur, "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        header = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper")]
        # 2/4 baselines
        m_base = [sym("note_2", "C5"), bar]
        # Two 6-note 16th-triplet beam groups in 2/4: first note of each group missed its 3:2 tag
        # (1x note_16 + 5x note_24 per beat -> 25/48 per beat, 25/24 per bar instead of 1/2).
        g1 = [
            sym("note_16", "D5", "beamStart"),
            sym("note_24", "G5", "beamContinue"),
            sym("note_24", "A5", "beamContinue"),
            sym("note_24", "G5", "beamContinue"),
            sym("note_24", "A5", "beamContinue"),
            sym("note_24", "G5", "beamStop"),
        ]
        g2 = [
            sym("note_16", "D5", "beamStart"),
            sym("note_24", "F5", "beamContinue"),
            sym("note_24", "A5", "beamContinue"),
            sym("note_24", "F5", "beamContinue"),
            sym("note_24", "A5", "beamContinue"),
            sym("note_24", "F5", "beamStop"),
        ]
        # Another 6-note group missing 3 triplet tags (raw = 9/16, power-of-two denominator > 1/2)
        g3 = [
            sym("note_24", "D4", "beamStart"),
            sym("note_24", "C4", "beamContinue"),
            sym("note_24", "D4", "beamContinue"),
            sym("note_16", "C4", "beamContinue"),
            sym("note_16", "D4", "beamContinue"),
            sym("note_16", "C4", "beamStop"),
        ]
        g4 = [
            sym("note_24", "D4", "beamStart"),
            sym("note_24", "C4", "beamContinue"),
            sym("note_24", "D4", "beamContinue"),
            sym("note_24", "C4", "beamContinue"),
            sym("note_24", "D4", "beamContinue"),
            sym("note_24", "C4", "beamStop"),
        ]
        result = remove_duplicated_symbols(
            header + m_base + g1 + g2 + [bar] + g3 + g4 + [bar] + m_base + m_base
        )
        by_bar: list[list[str]] = [[]]
        for s in result:
            if s.rhythm == "barline":
                by_bar.append([])
            elif s.rhythm.startswith("note"):
                by_bar[-1].append(s.rhythm)
        self.assertEqual(by_bar[1], ["note_24"] * 12)
        self.assertEqual(by_bar[2], ["note_24"] * 12)

    def test_explicit_time_signature_overrides_poisoned_raw_median_in_6_8(self) -> None:
        """Majority false triplets in 6/8 poison raw median to 5/8; explicit 6/8 recovers them."""

        def sym(rhythm: str, pitch: str, pos: str = "upper") -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", pos)

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        chord = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            chord,
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("timeSignature6/8", ".", ".", ".", ".", "."),
        ]
        # 3 out of 4 bars have false note_12 in upper (5/8) and lower (1/2) -> raw median = 5/8,
        # while plain (tuplet-stripped) median = 3/4 == explicit 6/8.
        m_poison = [
            sym("note_4.", "F4", "upper"),
            chord,
            sym("note_12", "F3", "lower"),
            sym("note_12", "A3", "lower"),
            sym("note_12", "C4", "lower"),
            sym("note_12", "F4", "upper"),
            chord,
            sym("note_12", "F3", "lower"),
            sym("note_12", "G4", "upper"),
            chord,
            sym("note_12", "A3", "lower"),
            sym("note_12", "A4", "upper"),
            chord,
            sym("note_12", "C4", "lower"),
            bar,
        ]
        m_clean = [
            sym("note_4.", "A4", "upper"),
            chord,
            sym("note_4.", "F3", "lower"),
            sym("note_4.", "C5", "upper"),
            chord,
            sym("note_4.", "C4", "lower"),
            bar,
        ]
        result = remove_duplicated_symbols(header + m_poison + m_poison + m_poison + m_clean)
        note_rhythms = [s.rhythm for s in result if s.rhythm.startswith("note")]
        self.assertNotIn("note_12", note_rhythms)

    def test_bogus_explicit_time_signature_does_not_strip_real_triplets(self) -> None:
        """A misread 5/4 time signature on a 4/4 page (plain median 1 != 5/4) must not strip triplets."""

        def sym(rhythm: str, pitch: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("timeSignature5/4", ".", ".", ".", ".", "."),
        ]
        m_44 = [
            sym("note_4", "C5"),
            sym("note_4", "D5"),
            sym("note_4", "E5"),
            sym("note_4", "F5"),
            bar,
        ]
        m_trip = [
            sym("note_4", "C5"),
            sym("note_4", "D5"),
            sym("note_4", "E5"),
            sym("note_12", "F5"),
            sym("note_12", "G5"),
            sym("note_12", "A5"),
            bar,
        ]
        result = remove_duplicated_symbols(header + m_44 + m_44 + m_trip + m_44)
        self.assertEqual([s.rhythm for s in result if s.rhythm == "note_12"], ["note_12"] * 3)

    def test_barline_glued_in_note_chord_still_splits_measure(self) -> None:
        """A stray chord gluing note + barline must split cleanly so each bar cleans independently."""

        def sym(rhythm: str, pitch: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        chord = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("timeSignature4/4", ".", ".", ".", ".", "."),
        ]
        m_44 = [sym("note_2", "C5"), sym("note_2", "G5"), bar]
        # m16 pattern: note_4. + note_8 + 4x note_12 glued with chord+barline (raw 5/6, plain 1)
        for glued_tail in (
            [sym("note_12", "F4"), chord, bar],
            [bar, chord, sym("note_12", "F4")],
        ):
            m16 = [
                sym("note_4.", "D5"),
                sym("note_8", "B4"),
                sym("note_12", "C5"),
                sym("note_12", "A4"),
                sym("note_12", "E4"),
                *glued_tail,
            ]
            result = remove_duplicated_symbols(header + m_44 + m16 + m_44)
            by_bar: list[list[str]] = [[]]
            for s in result:
                if s.rhythm == "barline":
                    by_bar.append([])
                elif s.rhythm.startswith("note"):
                    by_bar[-1].append(s.rhythm)
            self.assertEqual(
                by_bar[1], ["note_4.", "note_8", "note_8", "note_8", "note_8", "note_8"]
            )

    def test_split_barline_chord_folds_following_barline_and_preserves_repeat_pair(self) -> None:
        """Splitting a glued barline collapses a redundant following barline, keeping repeat pairs."""
        note = EncodedSymbol("note_1", "C5", "_", "_", "_", "upper")
        chord = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        rep_end = EncodedSymbol("repeatEnd", ".", ".", ".", ".", ".")
        rep_start = EncodedSymbol("repeatStart", ".", ".", ".", ".", ".")
        header = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper")]

        # [note, repeatEnd] followed by [barline] -> single repeatEnd, no empty measure
        res1 = remove_duplicated_symbols([*header, note, chord, rep_end, bar, note, bar])
        self.assertEqual(
            [s.rhythm for s in res1], ["clef_G2", "note_1", "repeatEnd", "note_1", "barline"]
        )

        # [note, repeatEnd, barline] glued in one chord -> single repeatEnd
        res2 = remove_duplicated_symbols([*header, note, chord, rep_end, chord, bar, note, bar])
        self.assertEqual(
            [s.rhythm for s in res2], ["clef_G2", "note_1", "repeatEnd", "note_1", "barline"]
        )

        # [note, repeatEnd] followed by [repeatStart] -> both kept (opposite sides of boundary)
        res3 = remove_duplicated_symbols([*header, note, chord, rep_end, rep_start, note, bar])
        self.assertEqual(
            [s.rhythm for s in res3],
            ["clef_G2", "note_1", "repeatEnd", "repeatStart", "note_1", "barline"],
        )

    def test_same_measure_non_explicit_time_sig_does_not_clear_explicit_6_8(self) -> None:
        """A lower-staff `timeSignature/8` in the same measure must not erase `timeSignature6/8`."""

        def sym(rhythm: str, pitch: str, pos: str = "upper") -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", pos)

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        chord = EncodedSymbol("chord", ".", ".", ".", ".", ".")
        header = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            chord,
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("timeSignature6/8", ".", ".", ".", ".", "."),
            EncodedSymbol("timeSignature/8", ".", ".", ".", ".", "."),
        ]
        m_poison = [
            sym("note_4.", "F4", "upper"),
            chord,
            sym("note_12", "F3", "lower"),
            sym("note_12", "A3", "lower"),
            sym("note_12", "C4", "lower"),
            sym("note_12", "F4", "upper"),
            chord,
            sym("note_12", "F3", "lower"),
            sym("note_12", "G4", "upper"),
            chord,
            sym("note_12", "A3", "lower"),
            sym("note_12", "A4", "upper"),
            chord,
            sym("note_12", "C4", "lower"),
            bar,
        ]
        m_clean = [
            sym("note_4.", "A4", "upper"),
            chord,
            sym("note_4.", "F3", "lower"),
            sym("note_4.", "C5", "upper"),
            chord,
            sym("note_4.", "C4", "lower"),
            bar,
        ]
        result = remove_duplicated_symbols(header + m_poison + m_poison + m_poison + m_clean)
        self.assertNotIn("note_12", [s.rhythm for s in result if s.rhythm.startswith("note")])

    def test_isolated_single_bar_non_explicit_time_sig_falls_back_to_page_median(self) -> None:
        """A stray `timeSignature/4` isolating 1 corrupted bar must still clean its false tuplets."""

        def sym(rhythm: str, pitch: str) -> EncodedSymbol:
            return EncodedSymbol(rhythm, pitch, "_", "_", "_", "upper")

        bar = EncodedSymbol("barline", ".", ".", ".", ".", ".")
        header = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper")]
        m_44 = [sym("note_2", "C5"), sym("note_2", "G5"), bar]
        m_corrupt = [
            EncodedSymbol("timeSignature/4", ".", ".", ".", ".", "."),
            sym("note_4.", "D5"),
            sym("note_8", "B4"),
            sym("note_12", "C5"),
            sym("note_12", "A4"),
            sym("note_12", "E4"),
            sym("note_12", "F4"),
            bar,
        ]
        result = remove_duplicated_symbols(header + m_44 + m_44 + m_44 + m_corrupt)
        self.assertNotIn("note_12", [s.rhythm for s in result if s.rhythm.startswith("note")])
