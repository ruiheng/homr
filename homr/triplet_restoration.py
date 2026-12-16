"""
Restores triplets which are printed without their "3".

Many editions print the 3 only on the first triplets of a passage, or not at all. The
transformer reads such a triplet as three plain notes, e.g. three eighths which take a
beat and a half instead of one beat.

The symbols of a measure tell which notes start together, and the MusicXML generator
derives the timing from that: a chord starts when the earliest note which is still
sounding ends. This makes it possible to check a measure without knowing the answer:
in music a voice carries on where its previous note ended. If three triplet eighths
are read as plain eighths while the other hand plays a quarter, then the quarter ends
before the notes it should lead to have started.

So for every measure which does not make sense in this way, three notes in a row with
the same plain note value are taken as a triplet if that leaves fewer places in the
measure where a voice does not carry on.
"""

import re
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction

from homr.transformer.vocabulary import (
    EncodedSymbol,
    is_barline_or_repeat,
    segment_measures_by_time_signature,
    sort_token_chords,
)

# A note or rest of a measure: its voice, its duration and its index in the list of symbols
Note = tuple[str, Fraction, int]
Measure = list[list[Note]]
# The indices of the notes of three chords in a row, and if the three start off the beat
Three = tuple[frozenset[int], bool]
# Threes are known by the places of their chords in the measure and their note value
ThreesByPlace = dict[tuple[tuple[int, ...], str], Three]

# Six eighths against a half note only meet it if both threes are triplets, so threes
# which follow each other directly are also tried together, up to this many
_MAX_THREES_IN_A_ROW = 4

# One or two measures which make more sense with a triplet are usually misread in some
# other way: music which has triplets has several. A page (one voice of it) which shows
# triplets of a note value in fewer places than this shows none. Threes which were taken
# together count as one place.
_MIN_TRIPLETS_ON_A_PAGE = 3

# A "measure" which is longer than this many whole notes is music without barlines, or
# with barlines which were not recognized. There is no measure to make sense of.
_MAX_MEASURE_LENGTH = 2

_PLAIN = re.compile(r"(note|rest)_(4|8|16|32|64)$")
_QUINTUPLET_BASE_STR = frozenset({"4", "8", "16", "32"})
_MIN_PLAIN_QUINTUPLETS_ON_A_PAGE = 2


def _as_triplet(symbol: EncodedSymbol) -> EncodedSymbol:
    return symbol.as_triplet() if _PLAIN.match(symbol.rhythm) else symbol


def _quintuplet_base_value(symbol: EncodedSymbol) -> tuple[str, bool] | None:
    """Return (plain_base_str, was_already_tuplet) if symbol is plain or triplet of {4,8,16,32}."""
    base_symbol = symbol.remove_tuplet()
    match = _PLAIN.match(base_symbol.rhythm)
    if not match or match[2] not in _QUINTUPLET_BASE_STR:
        return None
    base = int(match[2])
    if symbol.rhythm == base_symbol.rhythm:
        return match[2], False
    # Only retype misclassified 3:2 triplets (e.g. note_24 -> note_20), not unrelated tuplets
    if symbol.rhythm == f"{match[1]}_{base * 3 // 2}":
        return match[2], True
    return None


def _split_into_chord_measures(symbols: list[EncodedSymbol]) -> list[list[list[EncodedSymbol]]]:
    measures: list[list[list[EncodedSymbol]]] = [[]]
    for chord in sort_token_chords(symbols):
        measures[-1].append(chord)
        if any(is_barline_or_repeat(symbol) for symbol in chord):
            measures.append([])
    return measures


def _split_into_measures(symbols: list[EncodedSymbol]) -> list[Measure]:
    index_of = {id(symbol): i for i, symbol in enumerate(symbols)}
    result: list[Measure] = []
    for chord_measure in _split_into_chord_measures(symbols):
        notes: Measure = []
        for chord in chord_measure:
            timed = [
                (symbol.position, symbol.get_duration().fraction, index_of[id(symbol)])
                for symbol in chord
                if symbol.rhythm.startswith(("note", "rest")) and not symbol.rhythm.endswith("m")
            ]
            if timed:
                notes.append(timed)
        result.append(notes)
    return result


def _play(
    measure: Measure,
    triplets: frozenset[int] = frozenset(),
    overrides: dict[int, Fraction] | None = None,
) -> Iterator[tuple[Fraction, list[tuple[str, Fraction]]]]:
    """
    Times the measure the way the MusicXML generator does it: a chord starts when the
    earliest note which is still sounding ends. Notes in triplets are scaled by 2/3,
    and notes in overrides use their explicit duration.

    Yields the start of every chord together with the voice and the end of each of its notes.
    """
    clock = Fraction(0)
    sounding: list[Fraction] = []
    for chord in measure:
        notes = []
        for voice, duration, index in chord:
            if overrides is not None and index in overrides:
                played = overrides[index]
            elif index in triplets:
                played = duration * 2 / 3
            else:
                played = duration
            if played > 0:
                notes.append((voice, clock + played))
        yield clock, notes
        if notes:
            sounding.extend(end for _, end in notes)
            clock = min(end for end in sounding if end > clock)
            sounding = [end for end in sounding if end > clock]


def _count_breaks(
    measure: Measure,
    triplets: frozenset[int] = frozenset(),
    overrides: dict[int, Fraction] | None = None,
) -> tuple[int, Fraction]:
    """
    Counts the places where a voice does not carry on exactly where its previous note
    ended, and the voices which end before the measure does.

    Returns the number of such places and their total size.
    """
    end_of_voice: dict[str, Fraction] = {}
    breaks = 0
    size = Fraction(0)
    for start, notes in _play(measure, triplets, overrides):
        ends: dict[str, Fraction] = {}
        for voice, end in notes:
            ends[voice] = max(ends.get(voice, end), end)
        for voice in ends:
            if voice in end_of_voice and end_of_voice[voice] != start:
                breaks += 1
                size += abs(start - end_of_voice[voice])
        end_of_voice.update(ends)
    if end_of_voice:
        end_of_measure = max(end_of_voice.values())
        for end in end_of_voice.values():
            if end != end_of_measure:
                breaks += 1
                size += end_of_measure - end
    return breaks, size


def _get_length(measure: Measure) -> Fraction:
    return max((end for _, notes in _play(measure) for _, end in notes), default=Fraction(0))


def _find_single_threes(measure: Measure, symbols: list[EncodedSymbol]) -> ThreesByPlace:
    """
    Finds three chords in a row in one voice which all have the same plain note value.
    Voices which go through the same three chords with the same value form one three.

    A three is off the beat if it does not start a whole number of threes into its run
    of equal notes. Taking any three notes of a run as a triplet closes the same gap, so
    the caller needs this to tell them apart.
    """
    found: dict[tuple[tuple[int, ...], str], tuple[set[int], bool]] = {}
    for voice in sorted({voice for chord in measure for voice, _, _ in chord}):
        chords = [
            (place, [index for v, _, index in chord if v == voice])
            for place, chord in enumerate(measure)
        ]
        chords = [(place, notes) for place, notes in chords if notes]
        values = []
        for _, notes in chords:
            matches = [_PLAIN.match(symbols[index].rhythm) for index in notes]
            plain = {match[2] for match in matches if match is not None}
            values.append(plain.pop() if all(matches) and len(plain) == 1 else None)
        start_of_run = 0
        for i, value in enumerate(values):
            if i > 0 and (value is None or value != values[i - 1]):
                start_of_run = i
            if value is None or values[i : i + 3] != [value] * 3:
                continue
            in_voice = [index for _, notes in chords[i : i + 3] for index in notes]
            if not any(symbols[index].rhythm.startswith("note") for index in in_voice):
                continue
            key = (tuple(place for place, _ in chords[i : i + 3]), value)
            in_all_voices, off_beat = found.get(key, (set(), False))
            in_all_voices.update(in_voice)
            found[key] = (in_all_voices, off_beat or (i - start_of_run) % 3 != 0)
    return {key: (frozenset(indices), off_beat) for key, (indices, off_beat) in found.items()}


def _find_threes(measure: Measure, symbols: list[EncodedSymbol]) -> list[Three]:
    """
    Finds the threes of a measure, and the threes which follow each other directly as one.
    """
    single = _find_single_threes(measure, symbols)
    threes = dict(single.values())
    in_a_row = single
    for _ in range(_MAX_THREES_IN_A_ROW - 1):
        in_a_row = _add_following_three(in_a_row, single, measure, symbols)
        for indices, off_beat in in_a_row.values():
            threes.setdefault(indices, off_beat)
    return sorted(threes.items(), key=lambda three: sorted(three[0]))


def _add_following_three(
    in_a_row: ThreesByPlace, single: ThreesByPlace, measure: Measure, symbols: list[EncodedSymbol]
) -> ThreesByPlace:
    """
    Extends each run of threes by the three which follows it directly in the same voices.
    """
    longer: ThreesByPlace = {}
    for (places, value), (indices, off_beat) in in_a_row.items():
        voices = {symbols[index].position for index in indices}
        next_place = next(
            (
                place
                for place in range(places[-1] + 1, len(measure))
                if any(voice in voices for voice, _, _ in measure[place])
            ),
            None,
        )
        for (next_places, next_value), (next_indices, _) in single.items():
            if (
                next_value == value
                and next_places[0] == next_place
                and not indices & next_indices
                and {symbols[index].position for index in next_indices} == voices
            ):
                longer[places + next_places, value] = (indices | next_indices, off_beat)
    return longer


def _voice_durations(
    measure: Measure,
    triplets: frozenset[int] = frozenset(),
    overrides: dict[int, Fraction] | None = None,
) -> dict[str, Fraction]:
    """Per-voice sum of shortest positive duration per chord."""
    totals: dict[str, Fraction] = {}
    for chord in measure:
        per_voice: dict[str, Fraction] = {}
        for voice, duration, index in chord:
            if overrides is not None and index in overrides:
                played = overrides[index]
            elif index in triplets:
                played = duration * 2 / 3
            else:
                played = duration
            if played <= 0:
                continue
            prev = per_voice.get(voice)
            if prev is None or played < prev:
                per_voice[voice] = played
        for voice, played in per_voice.items():
            totals[voice] = totals.get(voice, Fraction(0)) + played
    return totals


def _expected_measure_lengths(
    symbols: list[EncodedSymbol], measures: list[Measure]
) -> list[Fraction | None]:
    """
    Expected bar length per measure when reliably known from either an explicit
    `timeSignatureN/D` or at least two break-free reference measures in the same
    time-signature segment.
    """
    segs = segment_measures_by_time_signature(_split_into_chord_measures(symbols))
    segment_clean: dict[int, list[Fraction]] = {}
    for measure, seg in zip(measures, segs, strict=True):
        if not measure or _count_breaks(measure)[0] != 0:
            continue
        length = max(_voice_durations(measure).values(), default=Fraction(0))
        if 0 < length <= _MAX_MEASURE_LENGTH:
            segment_clean.setdefault(seg.segment_id, []).append(length)

    segment_medians: dict[int, Fraction | None] = {
        seg_id: sorted(lens)[len(lens) // 2] if len(lens) >= 2 else None
        for seg_id, lens in segment_clean.items()
    }

    return [
        (
            seg.explicit_length
            if seg.explicit_length is not None
            else segment_medians.get(seg.segment_id)
        )
        for seg in segs
    ]


def _respects_expected_length(
    measure: Measure,
    current: frozenset[int],
    candidate: frozenset[int],
    expected: Fraction | None,
) -> bool:
    """Reject triplet restorations that compress an already-at-target voice below expected."""
    if expected is None:
        return True
    affected_voices = {
        voice for chord in measure for voice, _, index in chord if index in candidate
    }
    before = _voice_durations(measure, current)
    after = _voice_durations(measure, current | candidate)
    for voice in affected_voices:
        b = before.get(voice, Fraction(0))
        a = after.get(voice, Fraction(0))
        if b == expected or abs(a - expected) > abs(b - expected):
            return False
    return True


def _choose_triplets(
    measure: Measure, symbols: list[EncodedSymbol], expected: Fraction | None = None
) -> list[frozenset[int]]:
    """
    Takes threes as triplets, the most helpful first, as long as each of them
    leaves fewer places in the measure where a voice does not carry on and does
    not compress an already-complete voice away from the expected bar length.
    """
    chosen: list[frozenset[int]] = []
    triplets: frozenset[int] = frozenset()
    breaks = _count_breaks(measure)
    if breaks[0] == 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return []
    threes = _find_threes(measure, symbols)
    while True:
        trials = [
            (_count_breaks(measure, triplets | indices), off_beat, sorted(indices), indices)
            for indices, off_beat in threes
            if not indices & triplets
            and _respects_expected_length(measure, triplets, indices, expected)
        ]
        if not trials:
            break
        best_breaks, _, _, best = min(trials, key=lambda trial: trial[:3])
        if best_breaks[0] >= breaks[0]:
            break
        chosen.append(best)
        triplets, breaks = triplets | best, best_breaks
    return chosen


def _note_value(symbols: list[EncodedSymbol], indices: frozenset[int]) -> str:
    return symbols[min(indices)].rhythm.split("_")[1]


def _count_by_note_value(
    symbols: list[EncodedSymbol], chosen: list[list[frozenset[int]]]
) -> Counter[str]:
    return Counter(_note_value(symbols, indices) for in_measure in chosen for indices in in_measure)


def _find_fives(
    measure: Measure, symbols: list[EncodedSymbol]
) -> list[tuple[frozenset[int], str, bool, bool]]:
    """
    Find 5-chord runs in a voice sharing the same base plain value in {4, 8, 16, 32}
    (either plain or misclassified 3:2 triplet), plus adjacent 5+5 pairs.

    Returns tuples of (indices, base_value, has_existing_tuplet, off_beat).
    """
    found: dict[tuple[tuple[int, ...], str], tuple[set[int], bool, bool]] = {}
    for voice in sorted({voice for chord in measure for voice, _, _ in chord}):
        chords = [
            (place, [index for v, _, index in chord if v == voice])
            for place, chord in enumerate(measure)
        ]
        chords = [(place, notes) for place, notes in chords if notes]
        parsed: list[tuple[str, bool] | None] = []
        for _, notes in chords:
            info = [_quintuplet_base_value(symbols[index]) for index in notes]
            if all(x is not None for x in info):
                bases = {x[0] for x in info if x is not None}
                has_tup = any(x[1] for x in info if x is not None)
                parsed.append((bases.pop(), has_tup) if len(bases) == 1 else None)
            else:
                parsed.append(None)
        values = [p[0] if p is not None else None for p in parsed]
        start_of_run = 0
        for i, value in enumerate(values):
            if i > 0 and (value is None or value != values[i - 1]):
                start_of_run = i
            if value is None or values[i : i + 5] != [value] * 5:
                continue
            in_voice = [index for _, notes in chords[i : i + 5] for index in notes]
            if not any(symbols[index].rhythm.startswith("note") for index in in_voice):
                continue
            has_tup = any(p is not None and p[1] for p in parsed[i : i + 5])
            key = (tuple(place for place, _ in chords[i : i + 5]), value)
            in_all_voices, prev_tup, off_beat = found.get(key, (set(), False, False))
            in_all_voices.update(in_voice)
            found[key] = (
                in_all_voices,
                prev_tup or has_tup,
                off_beat or (i - start_of_run) % 5 != 0,
            )

    # Also try pairs of directly following 5-chord runs (e.g. 5+5 against a half note)
    singles = list(found.items())
    combined: dict[frozenset[int], tuple[str, bool, bool]] = {
        frozenset(indices): (value, has_tup, off_beat)
        for (_, value), (indices, has_tup, off_beat) in singles
    }
    for (places, value), (indices, has_tup, off_beat) in singles:
        voices = {symbols[index].position for index in indices}
        next_place = next(
            (
                place
                for place in range(places[-1] + 1, len(measure))
                if any(voice in voices for voice, _, _ in measure[place])
            ),
            None,
        )
        for (next_places, next_value), (next_indices, next_tup, _) in singles:
            if (
                next_value == value
                and next_places[0] == next_place
                and not (indices & next_indices)
                and {symbols[index].position for index in next_indices} == voices
            ):
                merged = frozenset(indices | next_indices)
                combined.setdefault(merged, (value, has_tup or next_tup, off_beat))
    return sorted(
        [(idx, val, has_tup, ob) for idx, (val, has_tup, ob) in combined.items()],
        key=lambda item: sorted(item[0]),
    )


def _choose_quintuplets(
    measure: Measure, symbols: list[EncodedSymbol], expected: Fraction | None = None
) -> list[tuple[frozenset[int], str, bool]]:
    """
    Restore 5:4 quintuplets in a broken measure when doing so eliminates ALL breaks
    in the measure and (when expected length is known) brings affected voices to
    exact expected duration.
    """
    breaks = _count_breaks(measure)
    if breaks[0] == 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return []
    fives = _find_fives(measure, symbols)
    if not fives:
        return []
    chosen: list[tuple[frozenset[int], str, bool]] = []
    overrides: dict[int, Fraction] = {}
    while True:
        trials: list[
            tuple[
                tuple[int, Fraction],
                bool,
                bool,
                list[int],
                frozenset[int],
                str,
                bool,
                dict[int, Fraction],
            ]
        ] = []
        for indices, value, has_tup, off_beat in fives:
            if any(i in overrides for i in indices):
                continue
            q_dur = Fraction(4, 5 * int(value))
            next_overrides = {**overrides, **dict.fromkeys(indices, q_dur)}
            cand_breaks = _count_breaks(measure, overrides=next_overrides)
            if cand_breaks[0] < breaks[0] or (
                cand_breaks[0] == breaks[0] and cand_breaks[1] < breaks[1]
            ):
                trials.append((
                    cand_breaks,
                    not has_tup,
                    off_beat,
                    sorted(indices),
                    indices,
                    value,
                    has_tup,
                    next_overrides,
                ))
        if not trials:
            break
        best_breaks, _, _, _, best_idx, best_val, best_tup, best_ov = min(
            trials, key=lambda t: t[:4]
        )
        chosen.append((best_idx, best_val, best_tup))
        overrides, breaks = best_ov, best_breaks
        if breaks[0] == 0:
            break

    if not chosen or breaks[0] != 0:
        return []
    if expected is not None:
        affected_voices = {
            voice for chord in measure for voice, _, index in chord if index in overrides
        }
        after = _voice_durations(measure, overrides=overrides)
        if any(after.get(v, Fraction(0)) != expected for v in affected_voices):
            return []
    return chosen


def _restore_quintuplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Restore 5:4 quintuplets whose symbols were misclassified as 3:2 triplets (e.g.
    five 16th triplets = 5/24 or four triplets + one plain 16th = 11/48 against a
    quarter note) or left plain without their "5".
    """
    measures = _split_into_measures(symbols)
    expected = _expected_measure_lengths(symbols, measures)
    chosen_per_measure = [
        _choose_quintuplets(measure, symbols, exp)
        for measure, exp in zip(measures, expected, strict=True)
    ]
    plain_counts: Counter[str] = Counter()
    for in_measure in chosen_per_measure:
        for indices, value, has_tup in in_measure:
            if not has_tup:
                # Count distinct 5-chord beat groups for purely plain runs
                plain_counts[value] += max(1, len(indices) // 5)

    quintuplets = {
        index
        for in_measure in chosen_per_measure
        for indices, value, has_tup in in_measure
        if has_tup or plain_counts[value] >= _MIN_PLAIN_QUINTUPLETS_ON_A_PAGE
        for index in indices
    }
    if not quintuplets:
        return symbols
    return [
        symbol.as_quintuplet() if i in quintuplets else symbol for i, symbol in enumerate(symbols)
    ]


def restore_unmarked_triplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page and returns them with unmarked triplets
    and misclassified/unmarked quintuplets restored.
    """
    symbols = _restore_quintuplets(symbols)
    measures = _split_into_measures(symbols)
    expected = _expected_measure_lengths(symbols, measures)
    chosen = [
        _choose_triplets(measure, symbols, exp)
        for measure, exp in zip(measures, expected, strict=True)
    ]
    shown = _count_by_note_value(symbols, chosen)
    triplets = {
        index
        for in_measure in chosen
        for indices in in_measure
        if shown[_note_value(symbols, indices)] >= _MIN_TRIPLETS_ON_A_PAGE
        for index in indices
    }
    return [_as_triplet(symbol) if i in triplets else symbol for i, symbol in enumerate(symbols)]
