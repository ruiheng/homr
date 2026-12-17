# ruff: noqa: E501, S101

import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction

from homr.music_xml import model as m
from homr.music_xml.passes import (
    convert_beams,
    convert_ties,
    rebalance_voices,
    reconcile_grand_staff_clefs,
)
from homr.music_xml.tokens import (
    SymbolChord,
    _measure_target_lengths,
    _split_measures,
    _split_mixed_chord,
    reconcile_time_signature_tokens,
)
from homr.music_xml_generator import (
    XmlGeneratorArguments,
    generate_xml,
    last_time_signatures,
)
from homr.transformer.decoder_inference import _trim_degenerate_tail
from homr.transformer.vocabulary import MULTIREST, EncodedSymbol, remove_duplicated_symbols
from tests.music_xml_model import apply, read_part
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens
from training.transformer.training_vocabulary import (
    read_token_lines,
)


def _notes(measure: ET.Element) -> list[ET.Element]:
    return [c for c in measure if c.tag == "note"]


def _pitch(note: ET.Element) -> str:
    p = note.find("pitch")
    if p is None:
        return "rest"
    step = p.findtext("step", "")
    return step


def _duration(note: ET.Element) -> int:
    d = note.findtext("duration")
    return int(d) if d is not None else 0


def _voice(note: ET.Element) -> str:
    return note.findtext("voice", "")


def _staff(note: ET.Element) -> str:
    return note.findtext("staff", "")


def _backups(measure: ET.Element) -> list[int]:
    return [int(c.findtext("duration", "0")) for c in measure if c.tag == "backup"]


def _ties(xml: ET.Element) -> list[str]:
    return [t.get("type", "") for t in xml.iter("tie")]


def _tieds(xml: ET.Element) -> list[str]:
    return [t.get("type", "") for t in xml.iter("tied")]


def _slurs(xml: ET.Element) -> list[str]:
    return [s.get("type", "") for s in xml.iter("slur")]


def _times(xml: ET.Element) -> list[tuple[str, str]]:
    return [(t.findtext("beats", ""), t.findtext("beat-type", "")) for t in xml.iter("time")]


def _dynamics(xml: ET.Element) -> list[str]:
    return [mark.tag for d in xml.iter("dynamics") for mark in d]


def _first_measure(xml: ET.Element) -> ET.Element:
    part = xml.find("part")
    assert part is not None
    m = part.find("measure")
    assert m is not None
    return m


def _onsets(xml: ET.Element) -> list[tuple[str, str, float]]:
    """(staff, pitch with octave, onset in quarter notes) for every note of the first measure."""
    part = xml.find("part")
    assert part is not None
    divisions = int(part.findtext("measure/attributes/divisions", "1"))
    time, onset, result = 0, 0, []
    for element in _first_measure(xml):
        if element.tag == "backup":
            time -= int(element.findtext("duration", "0"))
        elif element.tag == "forward":
            time += int(element.findtext("duration", "0"))
        elif element.tag == "note":
            if element.find("chord") is None:
                onset = time
                time += _duration(element)
            pitch = element.find("pitch")
            if pitch is not None:
                name = pitch.findtext("step", "") + pitch.findtext("octave", "")
                result.append((_staff(element), name, onset / divisions))
    return sorted(result)


class TestMusicXmlGenerator(unittest.TestCase):
    """
    MusicXML testing is mostly covered by training/validate_music_xml_conversion.py
    This script requires that the data sets are downloaded and converted and uses
    the data sets to check that back and forth conversion works.
    """

    def _measures(self, tokens_str: str) -> list[ET.Element]:
        tokens = read_token_lines(tokens_str.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        return list(xml.iter("measure"))

    def test_repeat_start_at_the_start_of_a_line_adds_no_empty_measure(self) -> None:
        # The repeat sign follows the barline that ended the previous line
        measures = self._measures("""clef_G2 . . . . upper
timeSignature/4 . . . . .
note_1 C4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
repeatStart . . . . .
note_1 D4 _ _ _ upper
repeatEnd . . . . .""")
        self.assertEqual(len(measures), 2)
        self.assertEqual(
            [b.get("location") for b in measures[1].iter("barline")], ["left", "right"]
        )
        self.assertEqual(
            [r.get("direction") for r in measures[1].iter("repeat")], ["forward", "backward"]
        )

    def test_barline_after_volta_stop_adds_no_empty_measure(self) -> None:
        # First ending, repeat, then the second ending
        measures = self._measures("""clef_G2 . . . . upper
timeSignature/4 . . . . .
voltaStart_1 . . . . .
note_1 C4 _ _ _ upper
repeatEnd . . . . .
voltaStop . . . . .
barline . . . . .
voltaStart_2 . . . . .
note_1 D4 _ _ _ upper
bolddoublebarline . . . . .
voltaStop . . . . .
barline . . . . .""")
        self.assertEqual(len(measures), 2)
        endings = [
            (m.get("number"), e.get("number"), e.get("type"))
            for m in measures
            for e in m.iter("ending")
        ]
        self.assertEqual(
            endings,
            [("1", "1", "start"), ("1", "1", "stop"), ("2", "2", "start"), ("2", "2", "stop")],
        )

    def test_empty_pickup_measure_is_kept(self) -> None:
        # A part with nothing in the pickup measure still has the measure
        measures = self._measures("""clef_G2 . . . . upper
timeSignature/4 . . . . .
barline . . . . .
rest_1 _ _ _ _ upper
barline . . . . .""")
        self.assertEqual(len(measures), 2)

    def test_measure_rest_in_a_pickup_is_as_long_as_the_pickup(self) -> None:
        # The first part is hidden in the first system and gets a measure rest; the
        # second part starts with a pickup of one quarter note
        hidden = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
measureRest . . . . upper
barline . . . . .
note_1 C4 _ _ _ upper
barline . . . . .""".splitlines())
        pickup = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 G4 _ _ _ upper
barline . . . . .
note_1 C5 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [hidden, pickup], "")
        parts = xml.findall("part")
        lengths = []
        for part in parts:
            divisions = int(part.findtext("measure/attributes/divisions", "0"))
            rest = part.find("measure").find("note")  # type: ignore
            lengths.append(int(rest.findtext("duration", "0")) / divisions)  # type: ignore
        self.assertEqual(lengths, [1.0, 1.0])

    def test_empty_first_measure_gets_a_rest_as_long_as_the_pickup(self) -> None:
        # The model saw an empty pickup measure in the voice; the piano has a quarter
        empty = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
barline . . . . .
note_1 C4 _ _ _ upper
barline . . . . .""".splitlines())
        pickup = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 G4 _ _ _ upper
barline . . . . .
note_1 C5 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [empty, pickup], "")
        part = xml.findall("part")[0]
        divisions = int(part.findtext("measure/attributes/divisions", "0"))
        rest = part.find("measure/note")
        assert rest is not None
        self.assertIsNotNone(rest.find("rest"))
        self.assertEqual(int(rest.findtext("duration", "0")) / divisions, 1.0)

    def test_time_signature_estimate_follows_the_voices(self) -> None:
        # A bar from a real score (Alexander's Ragtime Band): a syncopated right hand
        # over quarter notes in the left hand. Adding the shortest note of each group
        # gives 5/4; laid out by voice the bar is 4/4.
        bar = """rest_4 _ _ _ _ upper&note_4 C3 _ _ _ lower
note_8. E4 _ _ _ upper&note_4 G3 _ _ _ lower
note_16 D4 _ _ _ upper
note_8 E4 _ _ _ upper&note_4 G2 _ _ _ lower
note_4. G4 _ _ _ upper
note_4 G3 _ _ _ lower
barline . . . . ."""
        header = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature/4 . . . . ."""
        tokens = read_token_lines([*header.splitlines(), *bar.splitlines() * 4])
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        time = xml.find("part/measure/attributes/time")
        assert time is not None
        self.assertEqual((time.findtext("beats"), time.findtext("beat-type")), ("4", "4"))

    def test_chord_with_different_duratons(self) -> None:
        tabi_measure_18_upper = """clef_G2 . . . . upper
keySignature_4 . . . . .
timeSignature/8 . . . . .
note_4. G3 # _ _ upper &note_4. C4 # _ _ upper&note_16 E4 # _ _ upper
note_16 F4 # _ _ upper
note_4 E4 # _ _ upper
note_8 E4 # _ _ upper
note_8 C4 # _ _ upper
note_8 D4 # _ _ upper
barline . . . . ."""
        tokens = read_token_lines(tabi_measure_18_upper.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        notes = _notes(measure)
        backups = _backups(measure)

        # Pitches in order after rebalancing
        pitches = [_pitch(n) for n in notes]
        self.assertIn("E", pitches)
        self.assertIn("G", pitches)
        self.assertIn("F", pitches)
        self.assertIn("D", pitches)

        # There must be backups due to chord with different durations
        self.assertGreater(len(backups), 0)

        # All notes have a voice and staff assigned
        for note in notes:
            self.assertNotEqual(_voice(note), "")
            self.assertEqual(_staff(note), "1")

    def test_recognized_time_signature_is_the_only_one(self) -> None:
        """
        The clef opens a second attributes element in the first measure. The computed
        fallback time signature must not be added next to a recognized one (issue #161).
        """
        six_eight = """clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/8 . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
barline . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(six_eight.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("6", "8")])

    _PAGE_WITHOUT_TIME_SIGNATURE = """clef_G2 . . . . upper
keySignature_0 . . . . .
note_2 C4 _ _ _ upper
note_2 D4 _ _ _ upper
barline . . . . .
note_1 E4 _ _ _ upper
barline . . . . ."""

    def test_page_without_time_signature_continues_in_the_previous_one(self) -> None:
        """
        A later page of a score in 2/2 prints no time signature. Estimated from the
        measure lengths it would be 4/4, a time change at the page break.
        """
        tokens = read_token_lines(self._PAGE_WITHOUT_TIME_SIGNATURE.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "", [("2", "2")])

        self.assertEqual(_times(xml), [("2", "2")])
        self.assertEqual(last_time_signatures(xml), [("2", "2")])

    def test_time_signature_is_estimated_without_a_previous_page(self) -> None:
        tokens = read_token_lines(self._PAGE_WITHOUT_TIME_SIGNATURE.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("4", "4")])

    def test_printed_time_signature_at_the_start_of_a_page_is_kept(self) -> None:
        """A real time change, printed at the start of the page, isn't overridden."""
        three_four = """clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2. C4 _ _ _ upper
barline . . . . .
note_2. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(three_four.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "", [("2", "2")])

        self.assertEqual(_times(xml), [("3", "4")])

    def test_multi_measure_rest_is_written_as_that_many_measures(self) -> None:
        rest_then_note = """clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
rest_3m _ _ _ _ upper
barline . . . . .
note_1 C4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(rest_then_note.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 4)
        self.assertEqual(measures[0].findtext("attributes/measure-style/multiple-rest"), "3")
        for measure in measures[:3]:
            self.assertIsNotNone(measure.find("note/rest"))
        self.assertEqual(_pitch(_notes(measures[3])[0]), "C")

        parsed = music_xml_string_to_tokens(ET.tostring(xml, encoding="unicode"))[0]
        rhythms = [s.rhythm for measure in parsed for s in measure]
        self.assertIn(MULTIREST, rhythms)
        self.assertIn("note_1", rhythms)

    def test_read_numerator_is_used(self) -> None:
        six_eight = """clef_G2 . . . . upper
timeSignature6/8 . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(six_eight.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("6", "8")])

    def test_beats_and_rest_durations_fit_the_measure(self) -> None:
        """
        Issue 215: 3/8 measures with a beat type of 4 were written as 1/4, while
        the rests of a multi-measure rest were 3/8 long.
        """
        three_eight = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4. C4 _ _ _ upper
barline . . . . .
rest_2m _ _ _ _ upper
barline . . . . .
note_4. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(three_eight.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("3", "8")])
        divisions = int(xml.findtext("part/measure/attributes/divisions", ""))
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 4)
        for measure in measures:
            self.assertEqual(sum(_duration(n) for n in _notes(measure)), divisions * 3 // 2)

    def test_whole_rest_alone_fills_the_measure(self) -> None:
        """Issue 245: a full-bar rest in 9/8 was written four quarters long."""
        nine_eight = """clef_G2 . . . . upper
timeSignature9/8 . . . . .
rest_1 _ _ _ _ upper
barline . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
note_4. E4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(nine_eight.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        divisions = int(xml.findtext("part/measure/attributes/divisions", ""))
        rest = _notes(xml.findall("part/measure")[0])[0]
        self.assertEqual(rest.find("rest").get("measure"), "yes")  # type: ignore[union-attr]
        self.assertEqual(_duration(rest), divisions * 9 // 2)

    def test_page_starts_in_the_length_of_its_first_measures(self) -> None:
        three_eight_then_three_four = """clef_G2 . . . . upper
note_4. C4 _ _ _ upper
barline . . . . .
timeSignature3/4 . . . . .
note_2. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(three_eight_then_three_four.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("3", "8"), ("3", "4")])

    def test_time_signature_is_computed_if_none_was_recognized(self) -> None:
        no_time_signature = """clef_G2 . . . . upper
keySignature_0 . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
barline . . . . .
note_4. C4 _ _ _ upper
note_4. D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(no_time_signature.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_times(xml), [("3", "4")])

    def test_grand_staff_generation(self) -> None:
        grandstaff = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_1 G4 _ _ _ upper&note_1 A3 # _ _ upper&rest_2 _ _ _ _ upper&note_4 G3 _ _ _ lower
rest_4 _ _ _ _ lower
note_2 E4 _ _ _ upper&note_2 C2 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(grandstaff.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        notes = _notes(measure)

        # Both staves must be present
        staves = {_staff(n) for n in notes}
        self.assertIn("1", staves)
        self.assertIn("2", staves)

        # Upper staff notes: G4, A3, rest, E4; lower: G3, rest, C2
        pitches_upper = [_pitch(n) for n in notes if _staff(n) == "1"]
        pitches_lower = [_pitch(n) for n in notes if _staff(n) == "2"]
        self.assertIn("G", pitches_upper)
        self.assertIn("E", pitches_upper)
        self.assertIn("G", pitches_lower)
        self.assertIn("C", pitches_lower)

        # Upper voices are 1-4, lower voices are 5-8
        for note in notes:
            v = int(_voice(note))
            s = int(_staff(note))
            if s == 1:
                self.assertLessEqual(v, 4)
            else:
                self.assertGreaterEqual(v, 5)

    def test_two_voices_on_the_same_staff(self) -> None:
        two_voices = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 G4 _ _ _ upper&note_4 E4 _ _ _ upper2&note_1 C3 _ _ _ lower
note_4 D4 _ _ _ upper2
barline . . . . ."""
        tokens = read_token_lines(two_voices.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        by_pitch = {_pitch(n): n for n in _notes(_first_measure(xml))}

        # The second voice belongs to the upper staff, but is a voice of its own
        # instead of being a chord note of the first voice.
        self.assertEqual(_staff(by_pitch["E"]), "1")
        self.assertIsNone(by_pitch["E"].find("chord"))
        self.assertNotEqual(_voice(by_pitch["E"]), _voice(by_pitch["G"]))
        self.assertEqual(_voice(by_pitch["E"]), _voice(by_pitch["D"]))

    def test_begin_chord_with_standalone_rests(self) -> None:
        """
        If the lower position consists of a standalone rest then start the
        chord with this. That fixes an issue where the upper position
        consists of tuplets because in that case backups must not be used.

        See tabi.jpg measure 9 for an example.
        """
        chord = SymbolChord([
            EncodedSymbol("note_12", position="upper"),
            EncodedSymbol("note_12", position="upper"),
            EncodedSymbol("rest_8", position="lower"),
        ])
        first, second = chord.into_positions()

        self.assertEqual(first.symbols, [EncodedSymbol("rest_8", position="lower")])
        self.assertEqual(
            second.symbols,
            [
                EncodedSymbol("note_12", position="upper"),
                EncodedSymbol("note_12", position="upper"),
            ],
        )

    def test_rebalance_measure_voices_assigns_stable_voices_per_staff(self) -> None:
        part = ET.Element("part", id="P1")
        measure = ET.SubElement(part, "measure", number="1")

        note1 = self._build_test_note(duration=4, staff=1, voice=1)
        measure.append(note1)
        measure.append(self._build_test_backup(duration=4))

        note2 = self._build_test_note(duration=2, staff=1, voice=1)
        measure.append(note2)

        note3 = self._build_test_note(duration=2, staff=1, voice=1)
        measure.append(note3)

        note4 = self._build_test_note(duration=2, staff=1, voice=1, is_chord=True)
        measure.append(note4)

        measure.append(self._build_test_backup(duration=4))
        note5 = self._build_test_note(duration=4, staff=2, voice=1)
        measure.append(note5)
        measure.append(self._build_test_backup(duration=4))

        note6 = self._build_test_note(duration=2, staff=2, voice=1)
        measure.append(note6)

        model = read_part(part)
        rebalance_voices(model)

        voices = [note.voice for note in model.measures[0].notes()]
        self.assertEqual(voices, [2, 1, 1, 1, 6, 5])

    def _build_test_note(
        self, duration: int, staff: int, voice: int, is_chord: bool = False
    ) -> ET.Element:
        note = ET.Element("note")
        if is_chord:
            ET.SubElement(note, "chord")
        ET.SubElement(note, "duration").text = str(duration)
        ET.SubElement(note, "staff").text = str(staff)
        ET.SubElement(note, "voice").text = str(voice)
        return note

    def _build_test_backup(self, duration: int) -> ET.Element:
        backup = ET.Element("backup")
        ET.SubElement(backup, "duration").text = str(duration)
        return backup

    def test_slur_between_same_pitches_becomes_a_tie(self) -> None:
        """A slur joining two identical pitches is a tie, and needs both elements."""
        tied = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ slurStart upper
note_4 C4 _ _ slurStop upper
note_2 D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(tied.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        # <tie> is what sounds, <tied> is what is drawn: both are required, or
        # the notes are drawn joined and still played separately.
        self.assertEqual(_ties(xml), ["start", "stop"])
        self.assertEqual(_tieds(xml), ["start", "stop"])
        # the slur it came from is gone
        self.assertEqual(_slurs(xml), [])

    def test_tie_between_two_chords(self) -> None:
        """Every notehead of a chord ties to its own pitch in the next one."""
        chords = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ slurStart upper&note_4 E4 _ _ slurStart upper
note_4 C4 _ _ slurStop upper&note_4 E4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(chords.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(sorted(_ties(xml)), ["start", "start", "stop", "stop"])
        self.assertEqual(_slurs(xml), [])

    def test_tie_on_one_notehead_of_a_chord(self) -> None:
        """The model marks the notehead the curve touches, not the whole chord.

        On real output almost every slurred chord carries the slur on some of
        its members only. Once one note is found to be tied into the next chord,
        the other pitches the two chords share are held too.
        """
        chords = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper&note_4 E4 _ _ slurStart upper
note_4 C4 _ _ _ upper&note_4 E4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(chords.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(sorted(_ties(xml)), ["start", "start", "stop", "stop"])
        self.assertEqual(_slurs(xml), [])
        tied = [n for n in xml.iter("note") if n.find("tie") is not None]
        self.assertEqual(sorted(_pitch(n) for n in tied), ["C", "C", "E", "E"])

    def test_slur_from_a_chord_to_a_different_pitch_stays_a_slur(self) -> None:
        chords = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper&note_4 E4 _ _ slurStart upper
note_4 C4 _ _ _ upper&note_4 G4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(chords.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_slurs(xml), ["start", "stop"])
        self.assertEqual(_ties(xml), [])

    def test_phrase_slur_over_three_events_stays_a_slur(self) -> None:
        """Adjacency is what separates a tie from a phrase mark.

        A curve that leaves a pitch and comes back to it later is a phrase,
        however identical its two ends are, so only the immediately following
        event may close a tie.
        """
        phrase = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper&note_4 G4 _ _ slurStart upper
note_4 A4 _ _ _ upper
note_4 C4 _ _ _ upper&note_4 G4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(phrase.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_slurs(xml), ["start", "stop"])
        self.assertEqual(_ties(xml), [])

    def test_shared_pitch_without_a_slur_of_its_own_stays_untied(self) -> None:
        """A pitch in both chords is not enough; the curve has to be on it.

        Here C4 is in both chords and the curve runs from G4 to C4, so nothing
        ties: G4 has no stop to reach, and C4 has no start behind it.
        """
        crossing = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper&note_4 G4 _ _ slurStart upper
note_4 C4 _ _ slurStop upper&note_4 A4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(crossing.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_slurs(xml), ["start", "stop"])
        self.assertEqual(_ties(xml), [])

    def test_slur_between_different_pitches_stays_a_slur(self) -> None:
        phrase = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ slurStart upper
note_4 E4 _ _ slurStop upper
note_2 D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(phrase.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_slurs(xml), ["start", "stop"])
        self.assertEqual(_ties(xml), [])

    def test_tie_is_recognised_across_a_barline(self) -> None:
        """Ties cross barlines constantly, which is why the pass runs per part."""
        across = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_1 C4 _ _ slurStart upper
barline . . . . .
note_1 C4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(across.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_ties(xml), ["start", "stop"])
        self.assertEqual(_slurs(xml), [])

    def test_same_pitch_but_not_adjacent_stays_a_slur(self) -> None:
        """Same pitch is not enough: a tie joins a note to its immediate successor."""
        apart = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 C4 _ _ slurStart upper
note_4 E4 _ _ _ upper
note_4 C4 _ _ slurStop upper
note_4 D4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(apart.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        self.assertEqual(_ties(xml), [])
        self.assertEqual(_slurs(xml), ["start", "stop"])

    def test_convert_ties_leaves_a_part_without_slurs_alone(self) -> None:
        part = ET.Element("part", id="P1")
        measure = ET.SubElement(part, "measure", number="1")
        note = ET.SubElement(measure, "note")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = "C"
        ET.SubElement(pitch, "octave").text = "4"
        ET.SubElement(note, "duration").text = "4"
        ET.SubElement(note, "voice").text = "1"
        ET.SubElement(note, "staff").text = "1"

        self.assertEqual(_ties(apply(convert_ties, part)), [])

    def test_tie_found_while_another_slur_is_open_on_the_same_staff(self) -> None:
        """Several slurs share a staff, and so share a slur number.

        The tie here opens and closes inside a longer slur. Nothing can tell
        the two apart by number, which is why ties are detected from a note
        and its successor rather than by pairing starts with stops.
        """
        nested = """clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 E4 _ _ slurStart upper
note_4 C4 _ _ slurStart upper
note_4 C4 _ _ slurStop upper
note_4 G4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(nested.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        # the inner pair became a tie
        self.assertEqual(_ties(xml), ["start", "stop"])
        self.assertEqual(_tieds(xml), ["start", "stop"])
        # the outer slur is untouched
        self.assertEqual(_slurs(xml), ["start", "stop"])

    def test_next_group_starts_when_the_earliest_sounding_note_ends(self) -> None:
        """
        Tokens tell which notes start together, not when each group starts. Here the left
        hand's quarter note E3 starts under the right hand's quarter note C5, so the right
        hand's D5 starts when C5 ends (beat 1), while E3 is still sounding. Advancing by the
        shortest note of the group just written would put D5 at beat 1.5 instead.
        """
        hands_moving_independently = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_4 E3 _ _ _ lower
note_4 D5 _ _ _ upper
note_8 G3 _ _ _ lower
note_2 E5 _ _ _ upper&note_2 C3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(hands_moving_independently.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual(
            _onsets(xml),
            sorted([
                ("1", "C5", 0.0),
                ("1", "D5", 1.0),
                ("1", "E5", 2.0),
                ("2", "C3", 0.0),
                ("2", "E3", 0.5),
                ("2", "G3", 1.5),
                ("2", "C3", 2.0),
            ]),
        )

    def test_independent_hands_in_elijah_measure(self) -> None:
        """
        Measure 6 of the Elijah page from issue #142, as the transformer reads it: the
        right hand plays a quarter chord and dotted rhythms while the left hand holds A2
        and moves in eighths and quarters. Every note must start on its beat, so that
        no staff runs past the end of the 4/4 measure.
        """
        elijah_measure_6 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_-4 . . . . .
timeSignature/4 . . . . .
note_4 A4 b _ _ upper&note_4 E4 b _ _ upper&note_4 C4 _ _ _ upper&note_2 A2 b _ _ lower2&note_8 A2 b _ _ lower
note_4 A3 b _ _ lower
note_8. A4 b _ _ upper&note_8. E4 b _ _ upper&note_8. C4 _ _ _ upper
note_8 A3 b _ _ lower
note_16 C5 _ _ _ upper&note_16 A4 b _ _ upper&note_16 E4 b _ _ upper
note_8. C5 _ _ _ upper&note_8. A4 b _ _ upper&note_8. G4 b _ _ upper&note_8. E4 b _ _ upper&note_8 A2 b _ _ lower
note_4 C4 _ _ _ lower&note_4 A3 b _ _ lower
note_16 E5 b _ _ upper&note_16 A4 b _ _ upper&note_16 G4 b _ _ upper
note_8. E5 b _ _ upper&note_8. A4 b _ _ upper&note_8. G4 b _ _ upper
note_8 E4 b _ _ lower&note_8 C4 _ _ _ lower&note_8 A3 b _ _ lower
note_16 E5 b _ _ upper&note_16 A4 b _ _ upper&note_16 G4 b _ _ upper
barline . . . . ."""
        tokens = read_token_lines(elijah_measure_6.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        onsets = _onsets(xml)
        upper = sorted({onset for staff, _, onset in onsets if staff == "1"})
        lower = sorted({onset for staff, _, onset in onsets if staff == "2"})
        self.assertEqual(upper, [0.0, 1.0, 1.75, 2.0, 2.75, 3.0, 3.75])
        self.assertEqual(lower, [0.0, 0.5, 1.5, 2.0, 2.5, 3.5])

    def test_grace_notes_take_no_time(self) -> None:
        """A group of only grace notes must not move later notes (the next note stays on beat 1)."""
        with_grace_note = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_8G D5 _ _ _ upper
note_4 E5 _ _ _ upper
note_2 F5 _ _ _ upper&note_2 G2 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(with_grace_note.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        by_pitch = {name: onset for _, name, onset in _onsets(xml)}
        self.assertEqual(by_pitch["E5"], 1.0)
        self.assertEqual(by_pitch["F5"], 2.0)
        self.assertEqual(by_pitch["G2"], 2.0)

    def test_grace_note_without_pitch_is_skipped(self) -> None:
        tokens = read_token_lines("""clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
note_8G . _ _ _ upper
note_2 C5 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual([name for _, name, _ in _onsets(xml)], ["C5"])

    def test_measure_rest_of_a_hidden_grand_staff(self) -> None:
        tokens = read_token_lines("""clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower
barline . . . . .""".splitlines())
        tokens += [
            EncodedSymbol("newline"),
            EncodedSymbol("measureRest", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("measureRest", position="lower"),
            EncodedSymbol("barline"),
        ]
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        measures = xml.findall("part/measure")
        self.assertEqual(2, len(measures))
        rests = _notes(measures[1])
        self.assertEqual(["1", "2"], [n.findtext("staff") for n in rests])
        self.assertEqual("yes", rests[0].find("rest").get("measure"))  # type: ignore[union-attr]
        self.assertEqual(_duration(_notes(measures[0])[0]), _duration(rests[0]))
        self.assertEqual(["1", "5"], [_voice(n) for n in rests])

    def test_image_position_is_written_as_comment(self) -> None:
        tokens = read_token_lines("""clef_G2 . . . . upper
note_4 E4 _ _ _ upper
note_4 C4 _ _ _ upper
barline . . . . .""".splitlines())
        tokens[1].image_coordinates = (45.4, 230.6)
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        notes = list(xml.iter("note"))
        comments = [[c.text for c in n if c.tag is ET.Comment] for n in notes]  # type: ignore[comparison-overlap]
        self.assertEqual(comments, [[" imgpos: 45, 231 "], []])
        self.assertIn("<!-- imgpos: 45, 231 -->", ET.tostring(xml, encoding="unicode"))

    def test_dynamics_single_staff(self) -> None:
        tokens = read_token_lines("""clef_G2 . . . . upper
note_4 E4 _ _ _ upper
dynamic_p _ _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual(_dynamics(xml), ["p"])

    def test_dynamics_take_no_time(self) -> None:
        tokens = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 E4 _ _ _ upper
dynamic_ff _ _ dynamic_sempre _ upper
note_4 C4 _ _ _ upper
note_2 D4 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")

        by_pitch = {name: onset for _, name, onset in _onsets(xml)}
        self.assertEqual(by_pitch["C4"], 1.0)
        self.assertEqual(by_pitch["D4"], 2.0)

        self.assertIn("ff", _dynamics(xml))

        other_dynamics = [
            (od.text or "").strip()
            for dyn in xml.iter("dynamics")
            for od in dyn.findall("other-dynamics")
        ]
        self.assertIn("sempre", other_dynamics)

    def test_dynamics_in_grand_staff(self) -> None:
        tokens = read_token_lines("""clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 E4 _ _ _ upper&note_2 C3 _ _ _ lower
dynamic_pp _ _ _ _ upper&dynamic_ff _ _ _ _ lower
note_2 G4 _ _ _ upper&note_2 G2 _ _ _ lower
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        by_staff = {
            d.findtext("staff"): [mark.tag for dyn in d.iter("dynamics") for mark in dyn]
            for d in xml.iter("direction")
        }
        self.assertEqual(by_staff, {"1": ["pp"], "2": ["ff"]})

    def test_other_dynamics(self) -> None:
        tokens = read_token_lines("""clef_G2 . . . . upper
timeSignature/4 . . . . .
note_4 E4 _ _ _ upper
dynamic_ff _ _ dynamic_sempre _ upper
note_4 C4 _ _ _ upper
_ _ _ dynamic_poco _ upper
note_2 D4 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        other_dynamics = [
            (od.text or "").strip()
            for dyn in xml.iter("dynamics")
            for od in dyn.findall("other-dynamics")
        ]
        self.assertIn("sempre", other_dynamics)
        self.assertIn("poco", other_dynamics)

    def test_clef_change_joined_to_a_chord_of_notes(self) -> None:
        """
        The transformer sometimes joins a clef change in one staff to a chord of notes in the
        other (a real clef change at that beat). The clef must be written, before the notes
        that follow it, and must not be treated as a rest (that used to fail an assertion
        and lose the whole page).
        """
        clef_in_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 A4 _ _ _ upper&clef_G2 _ _ _ _ lower
note_4 F4 _ _ _ lower
note_2 G4 _ _ _ upper&note_2 E4 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(clef_in_chord.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        pitches = [name for _, name, _ in _onsets(xml)]
        self.assertEqual(sorted(pitches), ["A4", "C3", "C5", "E4", "F4", "G4"])
        order = [
            ("clef", c.get("number"), c.findtext("sign"))
            for element in measure
            for c in ([element] if element.tag == "note" else element.iter("clef"))
        ]
        lower_clefs = [entry for entry in order if entry[0] == "clef" and entry[1] == "2"]
        self.assertEqual([sign for _, _, sign in lower_clefs], ["F", "G"])
        notes_and_clefs = [
            "clef" if element.tag != "note" else _pitch(element) + _staff(element)
            for element in measure
            if element.tag == "note" or element.find("clef") is not None
        ]
        self.assertLess(notes_and_clefs.index("clef", 1), notes_and_clefs.index("F2"))

    def test_barline_joined_to_a_chord_of_notes(self) -> None:
        """A barline the transformer joined to the last chord of a measure still ends the measure."""
        barline_in_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower&barline _ _ _ _ .
note_2 E5 _ _ _ upper&note_2 E3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(barline_in_chord.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual(sorted(_pitch(n) for n in _notes(measures[0])), ["C", "C", "D", "D"])
        self.assertEqual(sorted(_pitch(n) for n in _notes(measures[1])), ["E", "E"])

    def test_clef_with_a_pitch_is_not_written_as_a_note(self) -> None:
        """A clef token that came with a pitch, joined to a note, must not become an extra note."""
        clef_with_pitch = """clef_G2 _ _ _ _ upper&clef_G2 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 F4 _ _ _ upper&clef_F4 F5 _ _ _ lower
note_2 G4 _ _ _ upper&note_2 C3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(clef_with_pitch.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        pitches = sorted(name for _, name, _ in _onsets(xml))
        self.assertEqual(pitches, ["C3", "F4", "G4"])

    def test_barline_joined_to_a_chord_and_repeated_after_it_counts_once(self) -> None:
        """A barline joined to a chord and then written again on its own ends only one measure."""
        barline_twice = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower&barline F5 _ _ _ upper
barline . . . . .
note_2 E5 _ _ _ upper&note_2 E3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(barline_twice.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual(sorted(_pitch(n) for n in _notes(measures[0])), ["C", "C", "D", "D"])

    def test_mixed_chord_is_split_into_before_notes_after(self) -> None:
        """
        Clefs, keys and time signatures go before the notes of the chord, in the order
        they have at the start of a line, barlines after.
        """
        chord = [
            EncodedSymbol("barline"),
            EncodedSymbol("timeSignature/4"),
            EncodedSymbol("note_4", "C4", position="upper"),
            EncodedSymbol("keySignature_1"),
            EncodedSymbol("clef_G2", position="lower"),
            EncodedSymbol("rest_4", position="lower"),
        ]
        parts = _split_mixed_chord(chord)
        rhythms = [[s.rhythm for s in part] for part in parts]
        self.assertEqual(
            rhythms,
            [
                ["clef_G2"],
                ["keySignature_1"],
                ["timeSignature/4"],
                ["note_4", "rest_4"],
                ["barline"],
            ],
        )

    def test_chords_without_notes_or_only_notes_are_not_split(self) -> None:
        clefs = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        notes = [
            EncodedSymbol("note_4", "C4", position="upper"),
            EncodedSymbol("rest_4", position="lower"),
        ]
        self.assertEqual(_split_mixed_chord(clefs), [clefs])
        self.assertEqual(_split_mixed_chord(notes), [notes])

    def test_key_signature_joined_to_a_chord_of_notes(self) -> None:
        key_in_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower
barline . . . . .
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower&keySignature_2 . . . . .
barline . . . . ."""
        tokens = read_token_lines(key_in_chord.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual(measures[1].findtext("attributes/key/fifths"), "2")
        self.assertEqual(sorted(_pitch(n) for n in _notes(measures[1])), ["D", "D"])

    def test_time_signature_joined_to_a_chord_of_notes(self) -> None:
        time_in_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower&timeSignature/4 . . . . .
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(time_in_chord.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertIsNotNone(_first_measure(xml).find("attributes/time"))
        self.assertEqual(sorted(name for _, name, _ in _onsets(xml)), ["C3", "C5", "D3", "D5"])

    def test_clef_joined_to_a_chord_of_rests(self) -> None:
        clef_with_rests = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
rest_4 _ _ _ _ upper&rest_4 _ _ _ _ lower&clef_G2 _ _ _ _ lower
note_4 C5 _ _ _ upper&note_4 E4 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(clef_with_rests.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        lower_clefs = [
            c.findtext("sign") for c in _first_measure(xml).iter("clef") if c.get("number") == "2"
        ]
        self.assertEqual(lower_clefs, ["F", "G"])
        self.assertEqual(sorted(name for _, name, _ in _onsets(xml)), ["C5", "E4"])

    def test_repeat_joined_to_a_chord_of_notes_is_kept(self) -> None:
        """
        A repeat sorts before the notes of its chord, so the chord used to be written as a
        repeat only and its notes were dropped without an error.
        """
        repeat_in_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower&repeatEnd . . . . .
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(repeat_in_chord.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual(sorted(_pitch(n) for n in _notes(measures[0])), ["C", "C"])
        repeat = measures[0].find("barline/repeat")
        self.assertIsNotNone(repeat)
        self.assertEqual(repeat.get("direction"), "backward")  # type: ignore[union-attr]

    def test_repeat_split_off_a_chord_wins_over_a_following_plain_barline(self) -> None:
        repeat_then_barline = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower&repeatEnd . . . . .
barline . . . . .
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(repeat_then_barline.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        repeat = measures[0].find("barline/repeat")
        self.assertIsNotNone(repeat)
        self.assertEqual(repeat.get("direction"), "backward")  # type: ignore[union-attr]

    def test_clef_joined_to_the_middle_of_a_triplet(self) -> None:
        """Splitting the chord must not break the triplet around it."""
        clef_in_triplet = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_12 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_12 D5 _ _ _ upper&clef_G2 _ _ _ _ lower
note_12 E5 _ _ _ upper
note_4 F5 _ _ _ upper&note_4 F4 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(clef_in_triplet.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        triplet = [
            n for n in _notes(_first_measure(xml)) if n.find("time-modification") is not None
        ]
        self.assertEqual([_pitch(n) for n in triplet], ["C", "D", "E"])
        marks = [[t.get("type") for t in n.iter("tuplet")] for n in triplet]
        self.assertEqual(marks, [["start"], [], ["stop"]])
        by_pitch = {name: onset for _, name, onset in _onsets(xml)}
        self.assertEqual(by_pitch["F5"], 1.0)

    def test_real_page_clef_change_in_a_chord(self) -> None:
        """First measure of a system of Clair de lune (Mutopia edition, page 4) as read by the transformer."""
        clair_de_lune = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_-5 . . . . .
rest_8 _ _ _ _ upper&note_8 D2 b _ _ lower&note_8 A2 b _ _ lower
note_4 F3 _ _ _ upper2&note_4 A3 b _ _ upper&clef_G2 _ _ _ _ lower
note_8 F4 _ _ _ lower&note_8 A4 b _ slurStart lower
note_4. F5 _ _ _ upper&note_4. A5 b _ _ upper&note_2. F4 _ _ _ lower&note_2. C4 b _ _ lower2&note_2. A4 b _ slurStop lower
note_4. F5 _ _ slurStart_slurStop upper&note_4. D5 b _ _ upper
barline . . . . ."""
        tokens = read_token_lines(clair_de_lune.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        lower_clefs = [
            c.findtext("sign") for c in _first_measure(xml).iter("clef") if c.get("number") == "2"
        ]
        self.assertEqual(lower_clefs, ["F", "G"])
        voices: dict[str, list[str]] = {}
        voice = ""
        for child in _first_measure(xml):
            if child.tag == "note":
                voice = child.findtext("voice", "")
                voices.setdefault(voice, []).append(
                    _pitch(child) + child.findtext("pitch/octave", "")
                )
            elif (
                child.tag == "attributes" and voice and child.find("clef[@number='2']") is not None
            ):
                voices[voice].append("clef")
        self.assertEqual(
            voices,
            {
                # The clef of the lower staff changes after the first eighth
                "1": ["rest", "clef", "A3", "F5", "A5", "F5", "D5"],
                "2": ["F3"],
                "5": ["D2", "A2", "F4", "A4", "F4", "A4"],
                "6": ["C4"],
            },
        )

    def test_real_page_barline_in_a_chord(self) -> None:
        """First two measures of polish-scores train_050 as read by the transformer."""
        train_050 = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_-2 . . . . .
note_8 F5 _ _ _ upper&note_8 F4 _ _ _ upper&note_8 F2 _ _ _ lower&note_8 D5 _ _ _ upper&note_8 B4 b _ _ upper
rest_8 _ _ _ _ upper&rest_8 _ _ _ _ lower
clef_G2 _ _ _ _ lower&clef_F4 _ _ _ _ upper
rest_8 _ _ _ _ upper&note_2 F4 _ _ _ lower&note_2 D4 _ _ _ lower&note_2 B4 b accentStrong _ lower
note_12 C3 # _ slurStart upper
note_12 E3 b _ _ upper
note_12 D3 _ _ _ upper
note_12 F3 _ _ _ upper
note_12 B3 b _ _ upper
note_8 F2 _ _ _ lower&barline _ _ _ _ .
rest_8 _ _ _ _ upper&rest_8 _ _ _ _ lower
rest_8 _ _ _ _ upper&note_2 E4 _ _ _ lower&note_2 C4 # _ _ lower&note_2 A4 _ _ _ lower
note_8 G3 # _ slurStart upper
note_8 B3 b _ _ upper
note_8 A3 _ _ _ upper
note_8 E4 _ _ _ upper
note_8 G4 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(train_050.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual([_pitch(n) for n in _notes(measures[0])][-1], "F")
        self.assertIn("G", [_pitch(n) for n in _notes(measures[1])])

    def test_barline_split_off_a_chord_and_a_repeat_joined_to_the_next_chord(self) -> None:
        """Only a plain barline after a split-off barline is a duplicate, not a chord with a repeat."""
        both = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower&barline _ _ _ _ .
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower&repeatEnd . . . . .
note_2 E5 _ _ _ upper&note_2 E3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(both.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 3)
        self.assertEqual(
            [sorted(_pitch(n) for n in _notes(m)) for m in measures],
            [["C", "C"], ["D", "D"], ["E", "E"]],
        )

    def test_symbols_split_off_a_chord_are_written_as_if_they_came_separately(self) -> None:
        """A key and time signature joined to a chord give the same MusicXML as on their own lines."""
        joined = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower&keySignature_2 . . . . .&timeSignature/4 . . . . .
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
barline . . . . ."""
        separate = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_2 . . . . .
timeSignature/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
barline . . . . ."""
        written = [
            ET.tostring(
                generate_xml(XmlGeneratorArguments(), [read_token_lines(t.splitlines())], ""),
                encoding="unicode",
            )
            for t in (joined, separate)
        ]
        self.assertEqual(written[0], written[1])

    def test_time_signature_change_gets_its_own_numerator(self) -> None:
        """Each time signature is estimated from its own measures, not from the whole staff."""
        tokens = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
newline . . . . .
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
note_4 C4 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(tokens.splitlines())], "")
        beats = [t.findtext("beats") for t in xml.iter("time")]
        self.assertEqual(beats, ["4", "2", "4", "4"])

    def test_reconcile_key_signatures_cross_part_fixes_flicker_and_diatonic_pitches(self) -> None:
        """A two-part score where P1 miscounts -5 as -3 on systems 1 and 4 is fixed from P2."""
        p1 = read_token_lines("""clef_G2 . . . . upper
keySignature_-3 . . . . .
timeSignature/4 . . . . .
note_4 D4 _ _ _ upper
note_4 G4 _ _ _ upper
note_4 G4 # _ _ upper
note_4 A4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .""".splitlines())
        p2 = read_token_lines("""clef_F4 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
clef_F4 . . . . upper
keySignature_-5 . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
clef_F4 . . . . upper
keySignature_-5 . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
clef_F4 . . . . upper
keySignature_-5 . . . . .
note_1 D3 b _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [p1, p2], "")
        part1 = xml.findall("part")[0]
        fifths = [k.findtext("fifths") for k in part1.iter("key")]
        self.assertEqual(fifths, ["-5", "-5", "-5", "-5"])
        m1_notes = part1.findall("measure")[0].findall("note")
        # Diatonic D4/G4 shifted to -1 (no printed accidental), explicit G#4 stays +1 (sharp)
        self.assertEqual([n.findtext("pitch/alter") for n in m1_notes], ["-1", "-1", "1", "-1"])
        self.assertEqual([n.findtext("accidental") for n in m1_notes], [None, None, "sharp", None])
        m4_note = part1.findall("measure")[3].find("note")
        assert m4_note is not None
        self.assertEqual(m4_note.findtext("pitch/alter"), "-1")

    def test_reconcile_key_signatures_keeps_transposing_parts_untouched(self) -> None:
        """Transposing parts with a constant key offset across all systems must not be altered."""
        clarinet = read_token_lines("""clef_G2 . . . . upper
keySignature_2 . . . . .
timeSignature/4 . . . . .
note_1 F4 # _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_2 . . . . .
note_1 C4 # _ _ upper
barline . . . . .""".splitlines())
        piano = read_token_lines("""clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 C4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_0 . . . . .
note_1 G4 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [clarinet, piano], "")
        parts = xml.findall("part")
        self.assertEqual([k.findtext("fifths") for k in parts[0].iter("key")], ["2", "2"])
        self.assertEqual([k.findtext("fifths") for k in parts[1].iter("key")], ["0", "0"])

    def test_reconcile_key_signatures_single_part_flanked_and_system0_undercount(self) -> None:
        """Single-part flanked flicker [-5, -3, -5] and system-0 dense under-count [-3, -5, -5]."""
        flanked = read_token_lines("""clef_G2 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .""".splitlines())
        xml1 = generate_xml(XmlGeneratorArguments(), [flanked], "")
        self.assertEqual([k.findtext("fifths") for k in xml1.iter("key")], ["-5", "-5", "-5"])
        self.assertEqual(
            [n.findtext("pitch/alter") for n in xml1.findall("part/measure/note")],
            ["-1", "-1", "-1"],
        )

        sys0 = read_token_lines("""clef_G2 . . . . upper
keySignature_-3 . . . . .
timeSignature/4 . . . . .
note_1 G4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .""".splitlines())
        xml2 = generate_xml(XmlGeneratorArguments(), [sys0], "")
        self.assertEqual([k.findtext("fifths") for k in xml2.iter("key")], ["-5", "-5", "-5"])
        self.assertEqual(
            [n.findtext("pitch/alter") for n in xml2.findall("part/measure/note")],
            ["-1", "-1", "-1"],
        )

    def test_reconcile_key_signatures_preserves_genuine_modulation(self) -> None:
        """A real modulation across sections (0, 0 -> 1, 1 or after double barline) stays intact."""
        modulation = read_token_lines("""clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_0 . . . . .
note_1 F4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_1 . . . . .
note_1 F4 # _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_1 . . . . .
note_1 F4 # _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [modulation], "")
        self.assertEqual([k.findtext("fifths") for k in xml.iter("key")], ["0", "0", "1", "1"])

        section_mod = read_token_lines("""clef_G2 . . . . upper
keySignature_-3 . . . . .
timeSignature/4 . . . . .
note_1 G4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .
newline . . . . .
clef_G2 . . . . upper
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .""".splitlines())
        xml2 = generate_xml(XmlGeneratorArguments(), [section_mod], "")
        self.assertEqual([k.findtext("fifths") for k in xml2.iter("key")], ["-3", "-5", "-5"])

    def test_reconcile_key_signatures_tracks_deduplicated_systems(self) -> None:
        """Deduplicated systems (None leading_key after remove_duplicated_symbols) still vote."""
        # Mirrors real 6hee7r1n tokens after remove_duplicated_symbols:
        # P1 explicit keys [-3, -5, None, -3, -5] => effective [-3, -5, -5, -3, -5]
        # P2 explicit keys [-5, None, None, None, None(rest)] => effective [-5, -5, -5, -5]
        p1 = read_token_lines("""clef_G2 . . . . upper
keySignature_-3 . . . . .
timeSignature/4 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
note_1 G4 b _ _ upper
barline . . . . .
newline . . . . .
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 G4 b _ _ upper
barline . . . . .""".splitlines())
        p2 = read_token_lines("""clef_F4 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
measureRest . . . . upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [p1, p2], "")
        part1 = xml.findall("part")[0]
        self.assertEqual(
            [k.findtext("fifths") for k in part1.iter("key")], ["-5", "-5", "-5", "-5"]
        )
        self.assertEqual(
            [n.findtext("pitch/alter") for n in part1.findall("measure/note")],
            ["-1", "-1", "-1", "-1", "-1"],
        )

    def test_reconcile_key_signatures_preserves_deduplicated_system_inheritance(self) -> None:
        """Unmodified deduplicated systems must materialize their key when upstream changes."""
        # 1) Single-part case: [-5, -3(explicit, double), None(-3, double), -5, -5].
        # Phase 2 fixes sys 1 (-3 -> -5) because prev_section is False, but skips sys 2
        # (bounded on both sides by double barlines). Sys 2 has leading_key=None and must
        # receive an explicit <key>-3</key> so it does not silently inherit -5 from sys 1.
        single = read_token_lines("""clef_G2 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
note_1 D4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D4 b _ _ upper
barline . . . . .""".splitlines())
        xml_single = generate_xml(XmlGeneratorArguments(), [single], "")
        single_measures = xml_single.findall("part/measure")
        self.assertEqual(
            [m.findtext("attributes/key/fifths") for m in single_measures],
            ["-5", "-5", "-3", "-5", None],
        )
        self.assertEqual(
            [n.findtext("pitch/alter") for n in xml_single.findall("part/measure/note")],
            ["-1", "-1", None, "-1", "-1"],
        )
        self.assertIsNone(single_measures[2].find("note/accidental"))

        # 2) Two-part case: P1 is [-3 ||, None(-3) ||, -5, -5], P2 is [-5 ||, -3 ||, -5, -5].
        # Phase 1 fixes P1 sys 0 (-3 -> -5); sys 1 is a section-bounded modulation agreed by
        # both parts so it stays -3, and P1 sys 1 must materialize <key>-3</key>.
        p1 = read_token_lines("""clef_G2 . . . . upper
keySignature_-3 . . . . .
timeSignature/4 . . . . .
note_1 D4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
note_1 D4 _ _ _ upper
doublebarline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D4 b _ _ upper
barline . . . . .""".splitlines())
        p2 = read_token_lines("""clef_F4 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D3 b _ _ upper
doublebarline . . . . .
newline . . . . .
keySignature_-3 . . . . .
note_1 D3 _ _ _ upper
doublebarline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D3 b _ _ upper
barline . . . . .
newline . . . . .
note_1 D3 b _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [p1, p2], "")
        part1 = xml.findall("part")[0]
        m_keys = [m.findtext("attributes/key/fifths") for m in part1.findall("measure")]
        self.assertEqual(m_keys, ["-5", "-3", "-5", None])
        self.assertEqual(
            [n.findtext("pitch/alter") for n in part1.findall("measure/note")],
            ["-1", None, "-1", "-1"],
        )
        self.assertIsNone(part1.findall("measure")[1].find("note/accidental"))

    def test_reconcile_key_signatures_ignores_single_collision_for_transposing_part(self) -> None:
        """A transposing instrument with one miscounted collision must not merge with concert."""
        clarinet = read_token_lines("""clef_G2 . . . . upper
keySignature_2 . . . . .
timeSignature/4 . . . . .
note_1 F4 # _ _ upper
barline . . . . .
newline . . . . .
keySignature_2 . . . . .
note_1 F4 # _ _ upper
barline . . . . .
newline . . . . .
keySignature_0 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_2 . . . . .
note_1 F4 # _ _ upper
barline . . . . .""".splitlines())
        piano = read_token_lines("""clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_0 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_0 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_0 . . . . .
note_1 F4 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [clarinet, piano], "")
        parts = xml.findall("part")
        # Clarinet stays in +2 (and Phase 2 fixes its own flanked 0 -> +2), never flattened to 0
        self.assertEqual([k.findtext("fifths") for k in parts[0].iter("key")], ["2", "2", "2", "2"])
        self.assertEqual([k.findtext("fifths") for k in parts[1].iter("key")], ["0", "0", "0", "0"])

    def test_reconcile_key_signatures_protects_terminal_section_modulation(self) -> None:
        """A coda modulation after a double barline stays intact even if that key flickered earlier."""
        coda = read_token_lines("""clef_G2 . . . . upper
keySignature_-5 . . . . .
timeSignature/4 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
barline . . . . .
newline . . . . .
keySignature_-5 . . . . .
note_1 D4 b _ _ upper
doublebarline . . . . .
newline . . . . .
keySignature_-3 . . . . .
note_1 D4 _ _ _ upper
barline . . . . .""".splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [coda], "")
        self.assertEqual(
            [k.findtext("fifths") for k in xml.iter("key")],
            ["-5", "-5", "-5", "-5", "-3"],
        )

    def test_split_beat_in_full_voices_inserts_no_spurious_forward(self) -> None:
        """
        When the transformer splits a synchronized beat into consecutive upper/lower
        groups while both hands fill the 4/4 measure, neither voice must be pushed
        forward with a phantom `<forward>` gap.
        """
        split_beat = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . .
note_4 E5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 G3 _ _ _ lower
note_4 G5 _ _ _ upper
note_8 E3 _ _ _ lower
note_8 G3 _ _ _ lower
note_2 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 G3 _ _ _ lower
note_8 E3 _ _ _ lower
note_8 G3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(split_beat.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        self.assertEqual(list(measure.iter("forward")), [])
        onsets = _onsets(xml)
        upper = sorted(onset for staff, _, onset in onsets if staff == "1")
        lower = sorted(onset for staff, _, onset in onsets if staff == "2")
        self.assertEqual(upper, [0.0, 1.0, 2.0])
        self.assertEqual(lower, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])

    def test_genuine_mid_bar_second_voice_entry_keeps_forward(self) -> None:
        """A shorter inner voice entering on beat 3 must still start at beat 3."""
        mid_bar_entry = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . .
note_4 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_4 D5 _ _ _ upper
note_4 E5 _ _ _ upper&note_2 G4 _ _ _ upper2&note_2 G2 _ _ _ lower
note_4 F5 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(mid_bar_entry.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        by_pitch = {name: onset for _, name, onset in _onsets(xml)}
        self.assertEqual(by_pitch["G4"], 2.0)
        self.assertEqual(by_pitch["E5"], 2.0)
        self.assertEqual(by_pitch["F5"], 3.0)

    def test_overlong_voice_never_overlaps_its_own_notes(self) -> None:
        """Bounding the global clock jump must still keep each voice strictly monotonic."""
        overlong = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 D3 _ _ _ lower
note_4 E5 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(overlong.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        upper = sorted(onset for staff, _, onset in _onsets(xml) if staff == "1")
        self.assertEqual(upper, [0.0, 1.0, 2.0])

    def test_overlong_other_hand_in_same_chord_does_not_push_full_hand_forward(self) -> None:
        """
        When the lower staff has an extra eighth rest before a joint chord while the
        upper staff fills the 2/4 bar on its own, the upper voice must start at beat 0
        with no spurious `<forward>` gap.
        """
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . .
rest_8 _ _ _ _ lower
note_8 D5 _ _ _ upper&note_8 G3 _ _ _ lower
note_8 C5 _ _ _ upper&rest_8 _ _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&rest_8 _ _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        self.assertEqual(list(measure.iter("forward")), [])
        upper = sorted(onset for staff, _, onset in _onsets(xml) if staff == "1")
        self.assertEqual(upper, [0.0, 0.5, 1.0, 1.5])

    def test_non_overlapping_upper2_stays_in_voice_1(self) -> None:
        """Sequential notes with a stem flip (upper -> upper2) and no overlap stay in voice 1."""
        score = """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
timeSignature3/4 . . . . .
note_4 G5 _ _ _ upper
note_4 E5 _ _ _ upper
note_4 B4 _ _ _ upper2
barline . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        self.assertEqual([_voice(n) for n in _notes(measure)], ["1", "1", "1"])

    def test_incomplete_measure_rest_matches_sibling_staff_duration(self) -> None:
        """A whole-measure rest in a 3-beat repeat ending matches the sounding 3-beat bass."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/2 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_2 D5 _ _ _ upper&note_2 D3 _ _ _ lower
barline . . . . .
rest_1 _ _ _ _ upper&note_2. G3 _ _ _ lower
repeatEnd . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        divisions = int(measures[0].findtext("attributes/divisions", "1"))
        upper_rest = next(n for n in _notes(measures[1]) if _staff(n) == "1")
        self.assertEqual(_duration(upper_rest) / divisions, 3.0)
        self.assertEqual(list(measures[1].iter("forward")), [])

    def test_beam_join_resolves_same_voice_overlap(self) -> None:
        """Beamed notes pulled into a voice must never overlap a rest or note in that voice."""
        score = """clef_G2 _ _ _ _ upper
keySignature_0 . . . . .
timeSignature2/4 . . . . .
note_8 D5 _ _ beamStart upper
rest_8 _ _ _ _ upper&note_8 E5 _ _ beamStop upper
note_4 F5 _ _ _ upper
barline . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measure = _first_measure(xml)
        # Voice 1 must be strictly monotonic (no intra-voice <backup> jumps)
        cur = 0
        seen_v1_end = 0
        v1_notes = []
        for child in measure:
            if child.tag == "backup":
                cur -= int(child.findtext("duration", "0"))
            elif child.tag == "forward":
                cur += int(child.findtext("duration", "0"))
            elif child.tag == "note" and child.find("chord") is None:
                dur = int(child.findtext("duration", "0"))
                if child.findtext("voice") == "1":
                    self.assertGreaterEqual(cur, seen_v1_end)
                    seen_v1_end = cur + dur
                    v1_notes.append(child)
                cur += dur
        self.assertEqual(len(v1_notes), 3)
        self.assertTrue(all(n.find("pitch") is not None for n in v1_notes))

    def test_empty_sibling_staff_in_grand_staff_gets_measure_rest(self) -> None:
        """A bass-only measure in a piano grand staff emits a whole-measure rest on staff 1."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature2/4 . . . . .
note_4 G3 _ _ _ lower
note_4 D3 _ _ _ lower
barline . . . . .
note_2 G4 _ _ _ upper&note_2 G3 _ _ _ lower
barline . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        s1_m1 = [n for n in _notes(measures[0]) if _staff(n) == "1"]
        self.assertEqual(len(s1_m1), 1)
        rest = s1_m1[0].find("rest")
        self.assertIsNotNone(rest)
        assert rest is not None
        self.assertEqual(rest.attrib.get("measure"), "yes")

    def test_short_upper_staff_padded_only_when_lower_staff_fills_exact_bar(self) -> None:
        """Pad truncated staff 1 when staff 2 fills exact 4/4, but leave incomplete pickup bars."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . .
note_2 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_2 G2 _ _ _ lower
barline . . . . .
note_4 E5 _ _ _ upper&note_2. C3 _ _ _ lower
repeatEnd . . . . ."""
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        measures = xml.findall("part/measure")
        divisions = int(measures[0].findtext("attributes/divisions", "1"))
        # Measure 1: lower fills exact 4/4 -> upper padded from 2.5 to 4.0 beats
        m1_s1_total = sum(
            _duration(n) for n in _notes(measures[0]) if _staff(n) == "1" and _voice(n) == "1"
        )
        self.assertEqual(m1_s1_total / divisions, 4.0)
        # Measure 2: lower is only 3.0 beats (incomplete ending) -> upper stays 1.0 beat
        m2_s1_total = sum(
            _duration(n) for n in _notes(measures[1]) if _staff(n) == "1" and _voice(n) == "1"
        )
        self.assertEqual(m2_s1_total / divisions, 1.0)

    def test_right_hand_pickup_not_padded_when_lower_staff_is_empty_or_measure_rest(self) -> None:
        """A measure rest on staff 2 must never trigger upper-staff rest padding on pickups."""
        # Case 1: empty lower staff in pickup measure (fill_empty_sibling_staff adds measure rest)
        score_empty_lh = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . .
note_4 G4 _ _ _ upper
barline . . . . .
note_1 C5 _ _ _ upper&note_1 C3 _ _ _ lower
barline . . . . ."""
        xml1 = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(score_empty_lh.splitlines())], ""
        )
        m1 = xml1.findall("part/measure")[0]
        div1 = int(m1.findtext("attributes/divisions", "1"))
        s1_notes = [n for n in _notes(m1) if _staff(n) == "1"]
        s2_notes = [n for n in _notes(m1) if _staff(n) == "2"]
        self.assertEqual(sum(_duration(n) for n in s1_notes) / div1, 1.0)
        self.assertEqual(len(s2_notes), 1)
        self.assertEqual(_duration(s2_notes[0]) / div1, 1.0)

        # Case 2: explicit whole rest on lower staff in pickup measure
        score_rest_lh = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . .
note_4 G4 _ _ _ upper&rest_1 _ _ _ _ lower
barline . . . . .
note_1 C5 _ _ _ upper&note_1 C3 _ _ _ lower
barline . . . . ."""
        xml2 = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(score_rest_lh.splitlines())], ""
        )
        m2 = xml2.findall("part/measure")[0]
        div2 = int(m2.findtext("attributes/divisions", "1"))
        s1_notes2 = [n for n in _notes(m2) if _staff(n) == "1"]
        s2_notes2 = [n for n in _notes(m2) if _staff(n) == "2"]
        self.assertEqual(sum(_duration(n) for n in s1_notes2) / div2, 1.0)
        self.assertEqual(len(s2_notes2), 1)
        self.assertEqual(_duration(s2_notes2[0]) / div2, 1.0)

    def test_voice_overlap_preserves_spilled_spans_and_keeps_beams_balanced(self) -> None:
        """Cascading voice spills preserve non-overlap and emit no orphan beam tags."""
        part = m.Part("P1", divisions=4, has_two_staves=False)
        measure = m.Measure(1)
        # Voice 1: two overlapping beamed notes at [0, 2); lower pitch C5 spills into voice 2.
        # Voice 2: two overlapping notes at [2, 4); lower pitch A4 spills into voice 3.
        # Voice 3: two overlapping notes at [0, 2); lower pitch F4 must NOT collide with C5 in voice 2!
        n_v1_hi = m.Note(
            staff=1,
            voice=1,
            duration=2,
            type="eighth",
            position="upper",
            start=0,
            pitch=m.Pitch("E", "5"),
            beam_state="begin",
        )
        n_v1_lo = m.Note(
            staff=1,
            voice=1,
            duration=2,
            type="eighth",
            position="upper",
            start=0,
            pitch=m.Pitch("C", "5"),
            beam_state="end",
        )
        n_v2_hi = m.Note(
            staff=1,
            voice=2,
            duration=2,
            type="eighth",
            position="upper2",
            start=2,
            pitch=m.Pitch("B", "4"),
        )
        n_v2_lo = m.Note(
            staff=1,
            voice=2,
            duration=2,
            type="eighth",
            position="upper2",
            start=2,
            pitch=m.Pitch("A", "4"),
        )
        n_v3_hi = m.Note(
            staff=1,
            voice=3,
            duration=2,
            type="eighth",
            position="upper3",
            start=0,
            pitch=m.Pitch("G", "4"),
        )
        n_v3_lo = m.Note(
            staff=1,
            voice=3,
            duration=2,
            type="eighth",
            position="upper3",
            start=0,
            pitch=m.Pitch("F", "4"),
        )
        measure.items.extend([n_v1_hi, n_v1_lo, n_v2_hi, n_v2_lo, n_v3_hi, n_v3_lo])
        part.measures.append(measure)

        convert_beams(part)

        # No two notes in the same voice may overlap in time
        by_voice: dict[int, list[tuple[int, int]]] = {}
        for n in measure.notes():
            by_voice.setdefault(n.voice, []).append((n.start, n.end))
        for spans in by_voice.values():
            spans.sort()
            for a, b in zip(spans, spans[1:], strict=False):
                self.assertLessEqual(a[1], b[0])
        # Spilled beam pair (now in different voices) must not leave orphan <beam> tags
        self.assertEqual(n_v1_hi.beams, [])
        self.assertEqual(n_v1_lo.beams, [])

    def test_continuation_page_mid_page_numeratorless_time_sig_keeps_inherited_length(self) -> None:
        """A mid-page `timeSignature/4` on a continuation page must not drop inherited meter."""
        score = """clef_G2 _ _ _ _ upper
note_4 C5 _ _ _ upper
note_4 D5 _ _ _ upper
note_4 E5 _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
note_1 F5 _ _ _ upper
barline . . . . .
note_1 G5 _ _ _ upper
barline . . . . ."""
        groups = [SymbolChord([t]) for t in read_token_lines(score.splitlines())]
        measures = _split_measures(groups)
        targets = _measure_target_lengths(measures, inherited_length=Fraction(3, 4))
        self.assertEqual(targets, [Fraction(3, 4), Fraction(1, 1), Fraction(1, 1)])

    def test_contradictory_ocr_time_signature_falls_back_to_measure_consensus(self) -> None:
        """An OCR misread like 5/4 when >=75% of bars are clean 3/4 must recover 3/4."""
        bar = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 G2 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 C3 _ _ _ lower
barline . . . . ."""
        score = "\n".join([
            "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
            "timeSignature5/4 . . . . .",
            bar,
            bar,
            bar,
            bar,
            bar,
        ])
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        time_el = xml.find("part/measure/attributes/time")
        self.assertIsNotNone(time_el)
        assert time_el is not None
        self.assertEqual((time_el.findtext("beats"), time_el.findtext("beat-type")), ("3", "4"))

    def test_genuine_5_4_and_6_8_time_signatures_are_preserved(self) -> None:
        """Genuine 5/4 and equal-length 6/8 signatures must never be altered."""
        bar_5_4 = "\n".join(["note_4 C5 _ _ _ upper"] * 5 + ["barline . . . . ."])
        score_5_4 = "\n".join(
            ["clef_G2 _ _ _ _ upper", "timeSignature5/4 . . . . .", *[bar_5_4] * 4]
        )
        xml_5_4 = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(score_5_4.splitlines())], ""
        )
        t54 = xml_5_4.find("part/measure/attributes/time")
        assert t54 is not None
        self.assertEqual((t54.findtext("beats"), t54.findtext("beat-type")), ("5", "4"))

        bar_6_8 = "\n".join(["note_8 C5 _ _ _ upper"] * 6 + ["barline . . . . ."])
        score_6_8 = "\n".join(
            ["clef_G2 _ _ _ _ upper", "timeSignature6/8 . . . . .", *[bar_6_8] * 4]
        )
        xml_6_8 = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(score_6_8.splitlines())], ""
        )
        t68 = xml_6_8.find("part/measure/attributes/time")
        assert t68 is not None
        self.assertEqual((t68.findtext("beats"), t68.findtext("beat-type")), ("6", "8"))

    def test_overlong_single_voice_does_not_fabricate_17_16_meter(self) -> None:
        """One overlong voice (17/16) among clean 4/4 voices must keep 4/4 instead of 17/16."""
        bar = """note_1 C5 _ _ _ upper&note_1 E4 _ _ _ upper2&note_2. C3 _ _ _ lower&note_1 C2 _ _ _ lower2
note_4 D3 _ _ _ lower
note_16 E3 _ _ _ lower
barline . . . . ."""
        score = "\n".join([
            "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
            "timeSignature/4 . . . . .",
            bar,
            bar,
            bar,
        ])
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        time_el = xml.find("part/measure/attributes/time")
        assert time_el is not None
        self.assertEqual((time_el.findtext("beats"), time_el.findtext("beat-type")), ("4", "4"))

    def test_grand_staff_misread_c_clef_reconciles_to_treble_with_pitch_shift(self) -> None:
        """A C4 clef misread on a piano grand staff upper stave must reconcile to G2 (+8 diatonic)."""
        score = """clef_C4 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature/4 . . . . .
note_4 E4 # _ _ upper&note_1 D3 _ _ _ lower
note_4 G4 _ _ _ upper
note_2 C4 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
note_1 A5 _ _ _ upper&note_1 D3 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        m1, m2 = xml.findall("part/measure")
        c1 = next(c for c in m1.findall("attributes/clef") if c.get("number") == "1")
        self.assertEqual((c1.findtext("sign"), c1.findtext("line")), ("G", "2"))
        m1_upper = [
            f"{n.findtext('pitch/step')}{'#' if n.findtext('pitch/alter') == '1' else ''}{n.findtext('pitch/octave')}"
            for n in m1.findall("note")
            if n.findtext("staff") == "1"
        ]
        # E#4, G4, C4 on C4 clef correspond to F#5, A5, D5 on G2 clef
        self.assertEqual(m1_upper, ["F#5", "A5", "D5"])
        m2_upper = [
            f"{n.findtext('pitch/step')}{n.findtext('pitch/octave')}"
            for n in m2.findall("note")
            if n.findtext("staff") == "1"
        ]
        self.assertEqual(m2_upper, ["A5"])

    def test_single_staff_c_clef_is_not_altered(self) -> None:
        """Single-staff viola/cello C3/C4 clefs must remain untouched."""
        score = """clef_C3 _ _ _ _ upper
timeSignature/4 . . . . .
note_1 C4 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        clef = xml.find("part/measure/attributes/clef")
        assert clef is not None
        self.assertEqual((clef.findtext("sign"), clef.findtext("line")), ("C", "3"))
        note = xml.find("part/measure/note")
        assert note is not None
        self.assertEqual((note.findtext("pitch/step"), note.findtext("pitch/octave")), ("C", "4"))

    def test_grand_staff_misread_c_clef_in_non_c_key_recomputes_diatonic_alters(self) -> None:
        """Reconciling C4->G2 in D major (2 sharps) must update diatonic alters and keep accidentals."""
        score = """clef_C4 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_2 . . . . .
timeSignature/4 . . . . .
note_8 C4 # _ _ upper&note_1 D3 _ _ _ lower
note_8 E4 _ _ _ upper
note_8 F4 # _ _ upper
note_8 B3 _ _ _ upper
note_2 G4 # _ _ upper
barline . . . . .
newline . . . . .
clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
note_1 A5 _ _ _ upper&note_1 D3 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        m1 = xml.findall("part/measure")[0]
        m1_upper = [
            (
                f"{n.findtext('pitch/step')}{'#' if n.findtext('pitch/alter') == '1' else ''}{n.findtext('pitch/octave')}",
                n.findtext("accidental"),
            )
            for n in m1.findall("note")
            if n.findtext("staff") == "1"
        ]
        # Under D major (+2: F#, C#):
        # C#4 (diatonic) -> D5 (natural, no accidental)
        # E4  (diatonic) -> F#5 (in key, no accidental)
        # F#4 (diatonic) -> G5 (natural, no accidental)
        # B3  (diatonic) -> C#5 (in key, no accidental)
        # G#4 (chromatic sharp) -> A#5 (keeps sharp + printed accidental)
        self.assertEqual(
            m1_upper,
            [("D5", None), ("F#5", None), ("G5", None), ("C#5", None), ("A#5", "sharp")],
        )

    def test_key_reconciliation_precedes_grand_staff_clef_reconciliation(self) -> None:
        """System-0 key flicker + C4 clef misread must fix key first, then shift clef/alters."""
        score = """clef_C4 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_1 . . . . .
timeSignature/4 . . . . .
note_2 C4 _ _ _ upper&note_1 D3 _ _ _ lower
note_2 B3 _ _ _ upper
barline . . . . .
newline . . . . .
clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_3 . . . . .
note_1 A5 _ _ _ upper&note_1 A2 _ _ _ lower
barline . . . . .
newline . . . . .
clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_3 . . . . .
note_1 A5 _ _ _ upper&note_1 A2 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        m1 = xml.findall("part/measure")[0]
        self.assertEqual(m1.findtext("attributes/key/fifths"), "3")
        # System-0 key reconciles 1->3 (A major: F#, C#, G#):
        # C4 (diatonic natural under key=1) -> C#4 under key=3 -> shifted C4->G2 (+8) -> D5 natural!
        # B3 (diatonic natural under key=1) -> B3 under key=3 -> shifted C4->G2 (+8) -> C#5 in key!
        m1_upper = [
            (
                f"{n.findtext('pitch/step')}{'#' if n.findtext('pitch/alter') == '1' else ''}{n.findtext('pitch/octave')}",
                n.findtext("accidental"),
            )
            for n in m1.findall("note")
            if n.findtext("staff") == "1"
        ]
        self.assertEqual(m1_upper, [("D5", None), ("C#5", None)])

    def test_grand_staff_c_clef_uses_staff_mode_target_and_octave_change(self) -> None:
        """Staff 2 predominantly in G2 reconciles C4->G2 and accounts for clef octave_change."""
        score = """clef_G2 _ _ _ _ upper&clef_G2 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_1 C5 _ _ _ upper&note_1 E4 _ _ _ lower
barline . . . . .
newline . . . . .
clef_G2 _ _ _ _ upper&clef_C4 _ _ _ _ lower
note_1 C5 _ _ _ upper&note_1 C4 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        m2 = xml.findall("part/measure")[1]
        c2 = next(c for c in m2.findall("attributes/clef") if c.get("number") == "2")
        self.assertEqual((c2.findtext("sign"), c2.findtext("line")), ("G", "2"))
        s2_notes = [n for n in m2.findall("note") if n.findtext("staff") == "2"]
        self.assertEqual(
            [(n.findtext("pitch/step"), n.findtext("pitch/octave")) for n in s2_notes],
            [("D", "5")],
        )

        # Verify octave_change on a misread C clef is compensated in delta before zeroing it
        part = m.Part("P1", has_two_staves=True)
        m_a = m.Measure(1)
        m_a.items.extend([
            m.Clef(1, "C", "4", octave_change=-1, time=0),
            m.Clef(2, "F", "4", octave_change=0, time=0),
            # Under C4_8vb, written line-4 C4 sounds as C3; reconciling to G2 (0) yields D5 (+15 diatonic)
            m.Note(1, 1, duration=4, start=0, pitch=m.Pitch("C", "3")),
        ])
        part.measures.append(m_a)
        reconcile_grand_staff_clefs([part])
        note_a = m_a.notes()[0]
        assert note_a.pitch is not None
        self.assertEqual((note_a.pitch.step, note_a.pitch.octave), ("D", "5"))
        self.assertEqual(m_a.items[0].octave_change, 0)  # type: ignore[union-attr]

    def test_reconcile_time_signature_handles_duplicate_measure_groups_and_non_slash_tokens(
        self,
    ) -> None:
        """Same-measure duplicate 5/4 groups and non-slash tokens must not leak or crash."""
        bar = """note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 G2 _ _ _ lower
note_4 E5 _ _ _ upper&note_4 C3 _ _ _ lower
barline . . . . ."""
        score = "\n".join([
            "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
            "timeSignature5/4 . . . . upper",
            "timeSignature5/4 . . . . lower",
            bar,
            bar,
            bar,
            bar,
            bar,
        ])
        tokens = read_token_lines(score.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        times = xml.findall("part/measure/attributes/time")
        self.assertEqual(len(times), 2)
        for t in times:
            self.assertEqual((t.findtext("beats"), t.findtext("beat-type")), ("3", "4"))

        # Mixing a non-slash timeSignature token into a chord with timeSignature5/4 must not crash
        mixed = [
            EncodedSymbol("timeSignature5/4", position="upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("timeSignatureC", position="lower"),
            *read_token_lines("\n".join([bar] * 4).splitlines()),
        ]
        reconciled = reconcile_time_signature_tokens(mixed)
        ts_rhythms = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts_rhythms, ["timeSignature/4", "timeSignatureC"])

    def test_remove_duplicated_symbols_then_generate_xml_folds_split_barlines(self) -> None:
        """Full cleanup->XML pipeline folds split barlines and never duplicates <bar-style>."""
        # 1. [note, repeatEnd] followed by [barline] -> 2 measures, 1 backward repeat
        rep_bar = """clef_G2 _ _ _ _ upper
timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper&repeatEnd . . . . .
barline . . . . .
note_1 D5 _ _ _ upper
barline . . . . ."""
        cleaned1 = remove_duplicated_symbols(read_token_lines(rep_bar.splitlines()))
        xml1 = generate_xml(XmlGeneratorArguments(), [cleaned1], "")
        m1_list = xml1.findall("part/measure")
        self.assertEqual(len(m1_list), 2)
        self.assertEqual([r.get("direction") for r in m1_list[0].iter("repeat")], ["backward"])

        # 2. [note, doublebarline] followed by [bolddoublebarline] -> single heavy-heavy bar-style
        dbl_bold = """clef_G2 _ _ _ _ upper
timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper&doublebarline . . . . .
bolddoublebarline . . . . .
note_1 D5 _ _ _ upper
barline . . . . ."""
        cleaned2 = remove_duplicated_symbols(read_token_lines(dbl_bold.splitlines()))
        xml2 = generate_xml(XmlGeneratorArguments(), [cleaned2], "")
        m2_list = xml2.findall("part/measure")
        self.assertEqual(len(m2_list), 2)
        self.assertEqual([b.text for b in m2_list[0].iter("bar-style")], ["heavy-heavy"])

        # 3. [note, repeatEnd] followed by [repeatStart] -> preserves both directions
        rep_pair = """clef_G2 _ _ _ _ upper
timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper&repeatEnd . . . . .
repeatStart . . . . .
note_1 D5 _ _ _ upper
barline . . . . ."""
        cleaned3 = remove_duplicated_symbols(read_token_lines(rep_pair.splitlines()))
        xml3 = generate_xml(XmlGeneratorArguments(), [cleaned3], "")
        m3_list = xml3.findall("part/measure")
        self.assertEqual(len(m3_list), 2)
        self.assertEqual([r.get("direction") for r in m3_list[0].iter("repeat")], ["backward"])
        self.assertEqual([r.get("direction") for r in m3_list[1].iter("repeat")], ["forward"])

        # 4. Standalone consecutive doublebarline + bolddoublebarline -> single heavy-heavy style
        standalone = """clef_G2 _ _ _ _ upper
timeSignature4/4 . . . . .
note_1 C5 _ _ _ upper
doublebarline . . . . .
bolddoublebarline . . . . .
note_1 D5 _ _ _ upper
barline . . . . ."""
        xml4 = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(standalone.splitlines())], ""
        )
        m4_list = xml4.findall("part/measure")
        self.assertEqual(len(m4_list), 2)
        self.assertEqual([b.text for b in m4_list[0].iter("bar-style")], ["heavy-heavy"])

    def test_measure_target_lengths_consolidates_same_measure_time_signatures(self) -> None:
        """Multiple timeSignature groups/symbols in one measure keep the explicit length."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature6/8 . . . . .
timeSignature/8 . . . . .
note_4. C5 _ _ _ upper&note_4. C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 G2 _ _ _ lower
barline . . . . ."""
        groups = [SymbolChord([t]) for t in read_token_lines(score.splitlines())]
        measures = _split_measures(groups)
        # Bar notes sum to 5/8, but explicit 6/8 must survive the sibling timeSignature/8
        self.assertEqual(_measure_target_lengths(measures, inherited_length=None), [Fraction(3, 4)])

        # Mixed single chord [timeSignature/8, timeSignature6/8] also yields 6/8 in MusicXML
        mixed_chord = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature/8 . . . . .&timeSignature6/8 . . . . .
note_4. C5 _ _ _ upper&note_4. C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 G2 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(
            XmlGeneratorArguments(), [read_token_lines(mixed_chord.splitlines())], ""
        )
        self.assertEqual(_times(xml), [("6", "8")])

    def test_solo_half_rest_exceeding_short_meter_normalizes_to_measure_rest(self) -> None:
        """In 1/4 time, a solo half rest (2 beats > 1 beat) is a misread whole-measure rest."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature2/4 . . . . .
note_4 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_4 D5 _ _ _ upper&note_4 G2 _ _ _ lower
barline . . . . .
timeSignature1/4 . . . . .
rest_2 _ _ _ _ upper&rest_2 _ _ _ _ lower
barline . . . . .
timeSignature2/4 . . . . .
rest_2 _ _ _ _ upper&rest_2 _ _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 3)
        div = int(measures[0].findtext("attributes/divisions") or "1")
        # Bar 2 (1/4): solo half rest normalized to 1-beat whole-measure rest
        m2_notes = measures[1].findall("note")
        self.assertEqual(len(m2_notes), 2)
        for n in m2_notes:
            self.assertEqual(n.find("rest").get("measure"), "yes")
            self.assertEqual(int(n.findtext("duration") or "0"), div)
        # Bar 3 (2/4): solo half rest fits 2/4 exactly -> kept as plain half rest
        m3_notes = measures[2].findall("note")
        for n in m3_notes:
            self.assertIsNone(n.find("rest").get("measure"))
            self.assertEqual(int(n.findtext("duration") or "0"), 2 * div)

    def test_degenerate_decoder_tail_guard(self) -> None:
        """Autoregressive repetition loops (period 1..4) without barlines are trimmed."""
        prefix = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("note_4", "C5", "_", "_", "_", "upper"),
        ]
        stuck = [EncodedSymbol("note_16", "A6", "_", "_", "_", "upper")] * 36
        trimmed = _trim_degenerate_tail(prefix + stuck)
        self.assertIsNotNone(trimmed)
        assert trimmed is not None
        self.assertEqual(len(trimmed), len(prefix) + 1)

        # Period-2 oscillation (36 notes = 18 pairs) trims to 1 pair
        osc = [
            EncodedSymbol("note_32", "F6" if i % 2 == 0 else "A6", "_", "_", "_", "upper")
            for i in range(36)
        ]
        trimmed_osc = _trim_degenerate_tail(prefix + osc)
        self.assertIsNotNone(trimmed_osc)
        assert trimmed_osc is not None
        self.assertEqual(len(trimmed_osc), len(prefix) + 2)

        # Normal 32-note repetition (< 36) is untouched
        self.assertIsNone(_trim_degenerate_tail(prefix + stuck[:32]))
        # Barline inside the tail prevents triggering
        with_bar = stuck[:18] + [EncodedSymbol("barline")] + stuck[:18]
        self.assertIsNone(_trim_degenerate_tail(prefix + with_bar))

    def test_reconcile_time_signature_keeps_explicit_4_4_against_odd_7_8_and_voice_support(
        self,
    ) -> None:
        """Explicit 4/4 must not be downgraded to 7/8 when a melody voice matches 4/4."""
        bar_7_8_with_4_4_melody = """note_2 E5 _ _ _ upper_1&rest_4 _ _ _ _ upper_2&note_8 A2 _ _ _ lower
rest_8 _ _ _ _ lower
note_16 C5 _ _ _ upper_2&note_16 C4 _ _ _ lower
note_16 A4 _ _ _ upper_2&note_16 A3 _ _ _ lower
note_16 E4 _ _ _ upper_2&note_16 E3 _ _ _ lower
note_2 E5 _ _ _ upper_1&rest_4 _ _ _ _ upper_2&note_8 A2 _ _ _ lower
rest_8 _ _ _ _ lower
note_16 C5 _ _ _ upper_2&note_16 C4 _ _ _ lower
note_16 A4 _ _ _ upper_2&note_16 A3 _ _ _ lower
note_16 E4 _ _ _ upper_2&note_16 E3 _ _ _ lower
barline . . . . ."""
        score = "\n".join([
            "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
            "timeSignature4/4 . . . . .",
            *[bar_7_8_with_4_4_melody] * 6,
        ])
        tokens = read_token_lines(score.splitlines())
        reconciled = reconcile_time_signature_tokens(tokens)
        ts_rhythms = [s.rhythm for s in reconciled if s.rhythm.startswith("timeSignature")]
        self.assertEqual(ts_rhythms, ["timeSignature4/4"])

    def test_pure_rest_staff_with_leading_forward_normalizes_to_measure_rest(self) -> None:
        """A silent staff starting after a leading forward gap becomes a full measure rest."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature2/4 . . . . .
note_8 C3 _ _ _ lower
note_8 D3 _ _ _ lower
rest_4 _ _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F3 _ _ _ lower
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        measure = xml.find("part/measure")
        assert measure is not None
        div = int(measure.findtext("attributes/divisions") or "1")
        # Upper staff (voice 1) must have no <forward> and emit a full 2/4 measure rest
        self.assertIsNone(measure.find("forward"))
        s1_notes = [n for n in measure.findall("note") if n.findtext("staff") == "1"]
        self.assertEqual(len(s1_notes), 1)
        rest_el = s1_notes[0].find("rest")
        assert rest_el is not None
        self.assertEqual(rest_el.get("measure"), "yes")
        self.assertEqual(int(s1_notes[0].findtext("duration") or "0"), 2 * div)

    def test_leading_rest_padding_preserves_cross_barline_tie_semantics(self) -> None:
        """Padded leading rests precede pitched notes so cross-barline ties stay exact."""
        score = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
timeSignature2/4 . . . . .
note_4 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_4 D5 _ _ slurStart upper
barline . . . . .
note_4 C3 _ _ _ lower
note_4 D5 _ _ slurStart_slurStop upper&note_4 G2 _ _ _ lower
barline . . . . .
note_4 D5 _ _ slurStop upper&note_2 C3 _ _ _ lower
note_4 E5 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [read_token_lines(score.splitlines())], "")
        measures = xml.findall("part/measure")
        self.assertEqual(len(measures), 3)

        m1_s1 = [n for n in measures[0].findall("note") if n.findtext("staff") == "1"]
        m2_s1 = [n for n in measures[1].findall("note") if n.findtext("staff") == "1"]
        m3_s1 = [n for n in measures[2].findall("note") if n.findtext("staff") == "1"]

        # Bar 2 upper staff has [quarter rest, D5] with no <forward>
        self.assertIsNone(measures[1].find("forward"))
        self.assertEqual(len(m2_s1), 2)
        self.assertIsNotNone(m2_s1[0].find("rest"))
        self.assertEqual(m2_s1[1].findtext("pitch/step"), "D")

        # Bar 1 D5 -> Bar 2 D5 is separated by Bar 2's leading rest: must NOT tie
        self.assertEqual([t.get("type") for t in m1_s1[-1].findall("tie")], [])
        # Bar 2 D5 -> Bar 3 D5 is genuinely adjacent across the barline: MUST tie
        self.assertEqual([t.get("type") for t in m2_s1[1].findall("tie")], ["start"])
        self.assertEqual([t.get("type") for t in m3_s1[0].findall("tie")], ["stop"])

    def test_measure_chords_enforces_chronological_order_for_convert_ties(self) -> None:
        """Out-of-order measure.items still yield chronological chords and accurate ties."""
        part = m.Part("P1", has_two_staves=False, divisions=4)
        m1 = m.Measure(
            1,
            [
                m.Note(
                    1,
                    1,
                    pitch=m.Pitch("C", "5"),
                    duration=8,
                    start=0,
                    slurs=[m.Slur("start", 1)],
                )
            ],
        )
        m2_chord_top = m.Note(
            1,
            1,
            pitch=m.Pitch("C", "5"),
            duration=4,
            start=4,
            slurs=[m.Slur("stop", 1), m.Slur("start", 1)],
        )
        m2_chord_bot = m.Note(
            1,
            1,
            pitch=m.Pitch("G", "4"),
            is_chord=True,
            duration=4,
            start=4,
        )
        m2_grace = m.Note(1, 1, pitch=m.Pitch("B", "4"), is_grace=True, start=4)
        m2_leading_rest = m.Note(1, 1, duration=4, start=0)
        # Deliberately insert chord first, grace second, and start=0 rest last
        m2 = m.Measure(2, [m2_chord_top, m2_chord_bot, m2_grace, m2_leading_rest])
        m3 = m.Measure(
            3,
            [
                m.Note(
                    1,
                    1,
                    pitch=m.Pitch("C", "5"),
                    duration=8,
                    start=0,
                    slurs=[m.Slur("stop", 1)],
                )
            ],
        )
        part.measures = [m1, m2, m3]

        chords = m2.chords()
        self.assertEqual(
            [[(n.start, n.is_grace, n.is_rest) for n in c] for c in chords],
            [[(0, False, True)], [(4, True, False)], [(4, False, False), (4, False, False)]],
        )

        convert_ties(part)
        self.assertEqual(m1.notes()[0].ties, [])
        self.assertEqual(m2_chord_top.ties, ["start"])
        self.assertEqual(m3.notes()[0].ties, ["stop"])
