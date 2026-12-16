import unittest
from fractions import Fraction

from homr.transformer.vocabulary import EncodedSymbol, _fix_over_eager_tuplets, sort_token_chords
from homr.triplet_restoration import (
    _expected_measure_lengths,
    _split_into_measures,
    restore_unmarked_triplets,
)


def _read_token_lines(lines: list[str]) -> list[EncodedSymbol]:
    """Torch-free parser matching ``training_vocabulary.read_token_lines`` for tests."""
    result: list[EncodedSymbol] = []
    for line in lines:
        for i, entry in enumerate(line.split("&")):
            if "tieSlur" in entry:
                continue
            parts = entry.strip().split()
            if len(parts) == 6:
                rhythm, pitch, lift, articulation, slur, position = parts
            elif len(parts) == 5:
                rhythm, pitch, lift, articulation, slur = parts
                position = "upper"
            else:
                rhythm, pitch, lift, articulation = parts
                slur = "."
                position = "upper"
            if i > 0:
                result.append(EncodedSymbol("chord"))
            result.append(EncodedSymbol(rhythm, pitch, lift, articulation, slur, position))
    return result


HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . ."""

BARLINE = "barline . . . . ."

# Two beats: three eighths in the right hand against one quarter in the left, twice.
THREES_AGAINST_QUARTERS = """note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper&note_4 G2 _ _ _ lower
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# Two beats that add up as they are: two eighths in the right hand against each quarter in the left.
PAIRS_AGAINST_QUARTERS = """note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper&note_4 G2 _ _ _ lower
note_8 F5 _ _ _ upper
barline . . . . ."""

# As THREES_AGAINST_QUARTERS, with the hands swapped.
THREES_IN_THE_LEFT_HAND = """note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 E3 _ _ _ lower
note_8 G3 _ _ _ lower
note_4 D5 _ _ _ upper&note_8 B2 _ _ _ lower
note_8 D3 _ _ _ lower
note_8 G3 _ _ _ lower
barline . . . . ."""


# As THREES_AGAINST_QUARTERS, with a second voice in the right hand moving along in thirds.
THREES_IN_TWO_VOICES = """note_8 E5 _ _ _ upper&note_8 C5 _ _ _ upper2&note_4 C3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 D5 _ _ _ upper2
note_8 G5 _ _ _ upper&note_8 E5 _ _ _ upper2
note_8 A5 _ _ _ upper&note_8 F5 _ _ _ upper2&note_4 G2 _ _ _ lower
note_8 G5 _ _ _ upper&note_8 E5 _ _ _ upper2
note_8 F5 _ _ _ upper&note_8 D5 _ _ _ upper2
barline . . . . ."""


# Six eighths in the right hand against one half note in the left: one triplet alone would not
# make the hands meet, two do.
SIX_AGAINST_A_HALF = """note_8 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# The right hand on its own: nothing in the measure says how long its six eighths take.
SIX_ALONE = """note_8 C5 _ _ _ upper
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# Both hands play eighths together: the measure makes sense as it is, and it would as triplets too.
EIGHTHS_IN_BOTH_HANDS = """note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
barline . . . . ."""


# As THREES_AGAINST_QUARTERS, but the right hand is silent.
THREE_RESTS_AGAINST_QUARTERS = """rest_8 _ _ _ _ upper&note_4 C3 _ _ _ lower
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper&note_4 G2 _ _ _ lower
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper
barline . . . . ."""


def _voice(*parts: str) -> list[EncodedSymbol]:
    return _read_token_lines("\n".join(parts).splitlines())


def _rhythms(symbols: list[EncodedSymbol], position: str) -> list[str]:
    return [
        s.rhythm
        for s in symbols
        if s.position == position and s.rhythm.startswith(("note", "rest"))
    ]


class TestTripletRestoration(unittest.TestCase):
    def test_three_equal_notes_against_one_beat_become_a_triplet(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_notes_that_fill_their_beats_are_left_alone(self) -> None:
        voice = _voice(HEADER, *[PAIRS_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 12)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_triplets_are_found_in_either_hand(self) -> None:
        voice = _voice(HEADER, *[THREES_IN_THE_LEFT_HAND] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_4"] * 6)
        self.assertEqual(_rhythms(result, "lower"), ["note_12"] * 18)

    def test_voices_which_move_together_become_triplets_together(self) -> None:
        voice = _voice(HEADER, *[THREES_IN_TWO_VOICES] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "upper2"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_threes_in_a_row_against_one_long_note_become_triplets_together(self) -> None:
        voice = _voice(HEADER, *[SIX_AGAINST_A_HALF] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_2"] * 3)

    def test_a_page_with_triplets_in_only_two_places_is_left_alone(self) -> None:
        # One or two odd measures are more likely misread in some other way
        voice = _voice(
            HEADER,
            THREES_AGAINST_QUARTERS,
            PAIRS_AGAINST_QUARTERS,
            THREES_AGAINST_QUARTERS,
            PAIRS_AGAINST_QUARTERS,
        )

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 20)

    def test_on_a_page_in_triplets_a_measure_which_makes_sense_is_left_alone(self) -> None:
        # Nothing in the measure says how long the six eighths take, so they stay as read
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, SIX_ALONE)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 6)

    def test_on_a_page_in_triplets_hands_moving_together_are_left_alone(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, EIGHTHS_IN_BOTH_HANDS)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 6)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 12 + ["note_8"] * 6)

    def test_on_a_page_in_triplets_notes_that_fill_their_beats_are_still_left_alone(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, PAIRS_AGAINST_QUARTERS)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 4)

    def test_music_without_barlines_is_left_alone(self) -> None:
        # Without barlines there are no measures to make sense of
        without_barline = THREES_AGAINST_QUARTERS.removesuffix("\n" + BARLINE)
        voice = _voice(HEADER, *[without_barline] * 6, BARLINE)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 36)

    def test_three_rests_are_not_a_triplet(self) -> None:
        voice = _voice(HEADER, *[THREE_RESTS_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["rest_8"] * 18)

    def test_complete_six_eight_voices_are_not_compressed_to_match_short_melody(self) -> None:
        """
        In 6/8 (3/4 whole note), a complete 12x16th accompaniment must not be
        compressed into 4/8 triplets just because the upper voice ended early.
        """
        header_68 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature6/8 . . . . ."""
        short_upper_bar = "\n".join([
            "note_4. C5 _ _ _ upper&note_16 C3 _ _ _ lower",
            *["note_16 G3 _ _ _ lower"] * 11,
            BARLINE,
        ])
        voice = _voice(header_68, *[short_upper_bar] * 4)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "lower"), ["note_16"] * 48)

    def test_complete_voice_on_clean_page_is_not_compressed_below_bar_length(self) -> None:
        """
        When clean 2/2 bars establish a 1-whole-note length, a bar whose hands
        already fill 1 whole note (with a split beat) must not be compressed to 7/8.
        """
        clean_22 = """note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 G5 _ _ _ upper&note_8 G3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
barline . . . . ."""
        split_22 = """note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 G5 _ _ _ upper
note_8 G3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
barline . . . . ."""
        voice = _voice(HEADER, clean_22, clean_22, split_22, split_22, split_22)

        result = restore_unmarked_triplets(voice)

        self.assertTrue(all(r in ("note_4", "note_8") for r in _rhythms(result, "upper")))
        self.assertTrue(all(r == "note_8" for r in _rhythms(result, "lower")))

    def test_true_unmarked_triplets_with_explicit_meter_still_restore(self) -> None:
        """Explicit 2/4 meter allows compressing 6/8 upper eighths back to 2/4 triplets."""
        header_24 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . ."""
        voice = _voice(header_24, *[THREES_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)

    def test_multi_meter_page_does_not_leak_clean_median_across_segments(self) -> None:
        """A later `timeSignature/4` segment must not borrow an earlier 3/4 clean median."""
        clean_34 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
barline . . . . ."""
        clean_44 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
note_4 F5 _ _ _ upper&note_4 F3 _ _ _ lower
barline . . . . ."""
        mid_ts = "timeSignature/4 . . . . ."
        voice = _voice(HEADER, clean_34, clean_34, mid_ts, clean_44, clean_44)
        measures = _split_into_measures(voice)
        expected = _expected_measure_lengths(voice, measures)
        self.assertEqual(expected[:2], [Fraction(3, 4), Fraction(3, 4)])
        self.assertEqual(expected[2:4], [Fraction(1, 1), Fraction(1, 1)])

    def test_mixed_barline_and_time_sig_chords_are_recognized(self) -> None:
        """Mixed barline/timeSignature chords still split measures and set expected meter."""
        mixed_header = """clef_G2 _ _ _ _ upper&timeSignature6/8 . . . . ."""
        m_glued = """note_4. C5 _ _ _ upper
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper&barline . . . . ."""
        voice = _voice(mixed_header, m_glued, m_glued)
        measures = _split_into_measures(voice)
        expected = _expected_measure_lengths(voice, measures)
        self.assertEqual(len(measures), 3)  # 2 bars + trailing empty measure
        self.assertEqual(len(measures[0]), 4)
        self.assertEqual(len(measures[1]), 4)
        self.assertEqual(expected[:2], [Fraction(3, 4), Fraction(3, 4)])

    def test_same_measure_non_explicit_time_sig_preserves_explicit_expected_length(self) -> None:
        """A second non-explicit timeSignature chord in the same measure must not clear 6/8."""
        header = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature6/8 . . . . .
timeSignature/8 . . . . ."""
        bar_68 = """note_4. C5 _ _ _ upper&note_4. C3 _ _ _ lower
note_4. D5 _ _ _ upper&note_4. G2 _ _ _ lower
barline . . . . ."""
        voice = _voice(header, bar_68, bar_68)
        measures = _split_into_measures(voice)
        expected = _expected_measure_lengths(voice, measures)
        self.assertEqual(expected[:2], [Fraction(3, 4), Fraction(3, 4)])

    def test_misclassified_triplet_quintuplets_restore_to_five_over_four(self) -> None:
        """
        5x note_24 (5/24) and 4x note_24 + 1x note_16 (11/48) against quarter notes
        are misclassified 5:4 quintuplets (kpj205v2 / xy8m2d2b) and must restore to note_20.
        """
        header_24 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . ."""
        bar_5_5 = """rest_24 _ _ _ _ upper&note_4 E3 _ _ _ lower
note_24 G4 _ _ _ upper
note_24 D4 _ _ _ upper
note_24 D4 _ _ _ upper
note_24 G4 _ _ _ upper
rest_24 _ _ _ _ upper&note_4 A3 _ _ _ lower
note_24 D5 _ _ _ upper
note_24 A4 _ _ _ upper
note_24 D5 _ _ _ upper
note_16 G5 _ _ _ upper
barline . . . . ."""
        voice = _voice(header_24, bar_5_5)
        result = restore_unmarked_triplets(voice)
        self.assertEqual(
            _rhythms(result, "upper"),
            ["rest_20", "note_20", "note_20", "note_20", "note_20"] * 2,
        )
        self.assertEqual(_rhythms(result, "lower"), ["note_4", "note_4"])

    def test_plain_quintuplets_require_two_beat_groups_on_page(self) -> None:
        """An isolated plain 5-note beat is left alone, while a 5+5 bar restores to note_20."""
        header_24 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature2/4 . . . . ."""
        single_five = """note_16 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_16 D5 _ _ _ upper
note_16 E5 _ _ _ upper
note_16 F5 _ _ _ upper
note_16 G5 _ _ _ upper
note_4 A5 _ _ _ upper&note_4 G2 _ _ _ lower
barline . . . . ."""
        pair_fives = """note_16 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_16 D5 _ _ _ upper
note_16 E5 _ _ _ upper
note_16 F5 _ _ _ upper
note_16 G5 _ _ _ upper
note_16 A5 _ _ _ upper&note_4 G2 _ _ _ lower
note_16 G5 _ _ _ upper
note_16 F5 _ _ _ upper
note_16 E5 _ _ _ upper
note_16 D5 _ _ _ upper
barline . . . . ."""
        # Isolated single plain 5-note beat must NOT trigger quintuplet restoration
        res_single = restore_unmarked_triplets(_voice(header_24, single_five))
        self.assertEqual(_rhythms(res_single, "upper"), ["note_16"] * 5 + ["note_4"])
        # Two plain 5-note beats (5+5) achieve 0 breaks and exact 2/4 -> restore to note_20
        res_pair = restore_unmarked_triplets(_voice(header_24, pair_fives))
        self.assertEqual(_rhythms(res_pair, "upper"), ["note_20"] * 10)

    def test_single_chordal_plain_quintuplet_does_not_bypass_two_group_gate(self) -> None:
        """One 5-chord beat of two-note chords has 10 symbols but is still only 1 group."""
        header_24 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature2/4 . . . . ."""
        chordal_single_five = """note_16 C5 _ _ _ upper&note_16 E5 _ _ _ upper&note_4 C3 _ _ _ lower
note_16 D5 _ _ _ upper&note_16 F5 _ _ _ upper
note_16 E5 _ _ _ upper&note_16 G5 _ _ _ upper
note_16 F5 _ _ _ upper&note_16 A5 _ _ _ upper
note_16 G5 _ _ _ upper&note_16 B5 _ _ _ upper
note_4 A5 _ _ _ upper&note_4 G2 _ _ _ lower
barline . . . . ."""
        res = restore_unmarked_triplets(_voice(header_24, chordal_single_five))
        self.assertEqual(_rhythms(res, "upper"), ["note_16"] * 10 + ["note_4"])

    def test_half_bar_split_restores_triplets_against_peer_voice(self) -> None:
        """In a 12/8 half-bar (6/8 LH vs 18 plain 16ths RH), RH compresses to match 6/8 LH."""
        header_12_8 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature12/8 . . . . ."""
        half_bar_lines: list[str] = []
        for _ in range(6):
            half_bar_lines.append("note_16 C5 _ _ _ upper&note_8 C3 _ _ _ lower")
            half_bar_lines.append("note_16 D5 _ _ _ upper")
            half_bar_lines.append("note_16 E5 _ _ _ upper")
        half_bar_lines.append(BARLINE)
        half_bar = "\n".join(half_bar_lines)
        res = restore_unmarked_triplets(_voice(header_12_8, half_bar, half_bar))
        self.assertEqual(_rhythms(res, "upper"), ["note_24"] * 36)
        self.assertEqual(_rhythms(res, "lower"), ["note_8"] * 12)

    def test_uniform_unmarked_triplets_in_confirmed_three_four_restore(self) -> None:
        """9 plain eighths in both hands inside a confirmed 3/4 segment restore to note_12."""
        header_34 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature3/4 . . . . ."""
        clean_34 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
barline . . . . ."""
        nine_eighths = "\n".join([
            *["note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower"] * 9,
            BARLINE,
        ])
        res = restore_unmarked_triplets(_voice(header_34, clean_34, clean_34, nine_eighths))
        self.assertEqual(_rhythms(res, "upper"), ["note_4"] * 6 + ["note_12"] * 9)
        self.assertEqual(_rhythms(res, "lower"), ["note_4"] * 6 + ["note_12"] * 9)

    def test_mixed_break_then_synchronized_triplet_tail_in_confirmed_three_four(self) -> None:
        """Beat 1 (3 eighths vs eighth+rest) + beats 2-3 (6 synchronized eighths) in 3/4."""
        header_34 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature3/4 . . . . ."""
        clean_34 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
barline . . . . ."""
        mixed_bar = "\n".join([
            "note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower",
            "note_8 D5 _ _ _ upper",
            "rest_8 _ _ _ _ lower",
            "note_8 E5 _ _ _ upper",
            *["note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower"] * 6,
            BARLINE,
        ])
        res = restore_unmarked_triplets(_voice(header_34, clean_34, clean_34, mixed_bar))
        self.assertEqual(_rhythms(res, "upper"), ["note_4"] * 6 + ["note_12"] * 9)
        self.assertEqual(
            _rhythms(res, "lower"), ["note_4"] * 6 + ["note_8", "rest_8"] + ["note_12"] * 6
        )

    def test_unconfirmed_meter_does_not_compress_uniform_six_eight_as_two_four(self) -> None:
        """If 2/4 is never confirmed by any clean bar, uniform 6/8 bars stay plain note_8."""
        header_24 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . ."""
        six_eighths = "\n".join([
            *["note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower"] * 6,
            BARLINE,
        ])
        res = restore_unmarked_triplets(_voice(header_24, six_eighths, six_eighths, six_eighths))
        self.assertEqual(_rhythms(res, "upper"), ["note_8"] * 18)
        self.assertEqual(_rhythms(res, "lower"), ["note_8"] * 18)

    def test_fix_over_eager_tuplets_preserves_peer_aligned_half_bar_triplets(self) -> None:
        """In 12/8, a 6/8 half-bar where upper 18x note_24 matches lower 6x note_8 stays tuplet."""
        header_12_8 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature12/8 . . . . ."""
        full_lines: list[str] = []
        for _ in range(12):
            full_lines.append("note_24 C5 _ _ _ upper&note_8 C3 _ _ _ lower")
            full_lines.append("note_24 D5 _ _ _ upper")
            full_lines.append("note_24 E5 _ _ _ upper")
        full_lines.append(BARLINE)
        half_lines: list[str] = []
        for _ in range(6):
            half_lines.append("note_24 C5 _ _ _ upper&note_8 C3 _ _ _ lower")
            half_lines.append("note_24 D5 _ _ _ upper")
            half_lines.append("note_24 E5 _ _ _ upper")
        half_lines.append(BARLINE)
        voice = _voice(header_12_8, "\n".join(full_lines), "\n".join(half_lines))
        cleaned = _fix_over_eager_tuplets(sort_token_chords(voice))
        flat = [s for chord in cleaned for s in chord]
        self.assertEqual(_rhythms(flat, "upper"), ["note_24"] * 54)

    def test_fix_over_eager_tuplets_strips_mutual_spurious_tuplets_matching_typical(self) -> None:
        """Dual-hand 6x note_12 in 6/8 (plain=3/4==typical) must not protect each other."""
        header_68 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature6/8 . . . . ."""
        clean_68 = "\n".join([
            *["note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower"] * 6,
            BARLINE,
        ])
        mutual_spurious = "\n".join([
            *["note_12 C5 _ _ _ upper&note_12 C3 _ _ _ lower"] * 6,
            BARLINE,
        ])
        voice = _voice(header_68, clean_68, clean_68, mutual_spurious)
        cleaned = _fix_over_eager_tuplets(sort_token_chords(voice))
        flat = [s for chord in cleaned for s in chord]
        self.assertEqual(_rhythms(flat, "upper"), ["note_8"] * 18)
        self.assertEqual(_rhythms(flat, "lower"), ["note_8"] * 18)

    def test_fix_over_eager_tuplets_preserves_dual_hand_half_bar_triplets_in_12_8(self) -> None:
        """In 12/8, dual-hand 6/8 half-bar 18x note_24 (plain=9/8 != 12/8) stays tuplet."""
        header_12_8 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature12/8 . . . . ."""
        full_12_8 = "\n".join([
            *["note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower"] * 12,
            BARLINE,
        ])
        dual_half = "\n".join([
            *["note_24 C5 _ _ _ upper&note_24 C3 _ _ _ lower"] * 18,
            BARLINE,
        ])
        voice = _voice(header_12_8, full_12_8, full_12_8, dual_half)
        cleaned = _fix_over_eager_tuplets(sort_token_chords(voice))
        flat = [s for chord in cleaned for s in chord]
        self.assertEqual(_rhythms(flat, "upper"), ["note_8"] * 24 + ["note_24"] * 18)
        self.assertEqual(_rhythms(flat, "lower"), ["note_8"] * 24 + ["note_24"] * 18)

    def test_choose_triplets_rejects_crossover_compression_missing_peer(self) -> None:
        """Voice above expected (17/16) must not cross below (13/16) without hitting peer (5/8)."""
        header_44 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . ."""
        # Upper: 4 quarters + 16th = 17/16 (> 1). Lower: half + eighth = 5/8 (peer < 1).
        # Compressing the first 3 quarters to quarter-triplets reduces breaks (3 -> 2)
        # by aligning chord 3 with lower's half note, but moves upper to 13/16: strictly
        # further from expected=1 (3/16 > 1/16) while missing peer=5/8.
        bar = "\n".join([
            "note_4 C5 _ _ _ upper&note_2 C3 _ _ _ lower",
            "note_4 D5 _ _ _ upper",
            "note_4 E5 _ _ _ upper",
            "note_4 F5 _ _ _ upper&note_8 D3 _ _ _ lower",
            "note_16 G5 _ _ _ upper",
            BARLINE,
        ])
        res = restore_unmarked_triplets(_voice(header_44, bar, bar, bar))
        self.assertEqual(
            _rhythms(res, "upper"), ["note_4", "note_4", "note_4", "note_4", "note_16"] * 3
        )

    def test_uniform_triplets_restore_symmetrically_at_start_of_bar(self) -> None:
        """Beats 1-2 unmarked triplets + beat 3 plain (quarter vs 2 eighths) in 3/4."""
        header_34 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature3/4 . . . . ."""
        clean_34 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
barline . . . . ."""
        leading_triplets_bar = "\n".join([
            *["note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower"] * 6,
            "note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower",
            "note_8 D3 _ _ _ lower",
            BARLINE,
        ])
        res = restore_unmarked_triplets(
            _voice(header_34, clean_34, clean_34, leading_triplets_bar, leading_triplets_bar)
        )
        self.assertEqual(
            _rhythms(res, "upper"), ["note_4"] * 6 + (["note_12"] * 6 + ["note_4"]) * 2
        )
        self.assertEqual(
            _rhythms(res, "lower"),
            ["note_4"] * 6 + (["note_12"] * 6 + ["note_8", "note_8"]) * 2,
        )

    def test_uniform_triplets_mixed_subdivision_gates_atomically(self) -> None:
        """Mixed 12x16th vs 6x8th bar must not partially convert 16ths when 8ths < 3 groups."""
        header_34 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature3/4 . . . . ."""
        clean_34 = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 E3 _ _ _ lower
barline . . . . ."""
        mixed_sub_lines = ["note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower"]
        for _ in range(6):
            mixed_sub_lines.append("note_16 D5 _ _ _ upper&note_8 D3 _ _ _ lower")
            mixed_sub_lines.append("note_16 E5 _ _ _ upper")
        mixed_sub_lines.append(BARLINE)
        mixed_sub_bar = "\n".join(mixed_sub_lines)
        # Single bar has 4x16th groups (>=3) but only 2x8th groups (<3): must reject atomically
        res_one = restore_unmarked_triplets(_voice(header_34, clean_34, clean_34, mixed_sub_bar))
        self.assertEqual(_rhythms(res_one, "upper"), ["note_4"] * 6 + ["note_4"] + ["note_16"] * 12)
        self.assertEqual(_rhythms(res_one, "lower"), ["note_4"] * 6 + ["note_4"] + ["note_8"] * 6)
        # Two bars have 8x16th (>=3) and 4x8th (>=3): both voices convert cleanly together
        res_two = restore_unmarked_triplets(
            _voice(header_34, clean_34, clean_34, mixed_sub_bar, mixed_sub_bar)
        )
        self.assertEqual(
            _rhythms(res_two, "upper"),
            ["note_4"] * 6 + (["note_4"] + ["note_24"] * 12) * 2,
        )
        self.assertEqual(
            _rhythms(res_two, "lower"),
            ["note_4"] * 6 + (["note_4"] + ["note_12"] * 6) * 2,
        )
