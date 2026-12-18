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
from typing import NamedTuple

from homr.transformer.vocabulary import (
    EncodedSymbol,
    is_barline_or_repeat,
    is_lower_position,
    is_power_of_two,
    is_upper_or_has_no_position,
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
    symbols: list[EncodedSymbol],
    measures: list[Measure],
    *,
    initial_length: Fraction | None = None,
) -> list[Fraction | None]:
    """
    Expected bar length per measure when reliably known from either an explicit
    `timeSignatureN/D` (or cross-page `initial_length`) or at least two break-free
    reference measures in the same time-signature segment.
    """
    segs = segment_measures_by_time_signature(
        _split_into_chord_measures(symbols), initial_length=initial_length
    )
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
    """Reject triplet restorations that compress an already-at-target voice below expected.

    Also permits partial-bar alignment (e.g., a 12/8 bar split into two 6/8 halves
    across a system break) when every unaffected voice establishes a uniform shorter
    peer length ``peer < expected`` and the candidate compresses an overshooting voice
    downward toward ``peer`` without dropping below it.
    """
    if expected is None:
        return True
    affected_voices = {
        voice for chord in measure for voice, _, index in chord if index in candidate
    }
    before = _voice_durations(measure, current)
    after = _voice_durations(measure, current | candidate)
    other_durs = [d for v, d in before.items() if v not in affected_voices and d > 0]
    peer_target = max(other_durs) if other_durs else None
    for voice in affected_voices:
        b = before.get(voice, Fraction(0))
        a = after.get(voice, Fraction(0))
        if b == expected:
            return False
        if abs(a - expected) <= abs(b - expected):
            continue
        # Allow compressing an overshooting voice down to a shorter partial-bar peer
        if (
            peer_target is not None
            and peer_target < expected
            and b > peer_target
            and a >= peer_target
        ):
            continue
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
    initial_durs = _voice_durations(measure)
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
    # If any voice ended strictly further from `expected` than where it started
    # (only reachable via the partial-bar peer-alignment escape hatch), commit
    # only when it lands exactly on the peer length.
    if chosen and expected is not None:
        final_durs = _voice_durations(measure, triplets)
        affected_all = {
            voice for chord in measure for voice, _, index in chord if index in triplets
        }
        other_final = [d for v, d in final_durs.items() if v not in affected_all and d > 0]
        peer_final = max(other_final) if other_final else None
        for v in affected_all:
            init_v = initial_durs.get(v, Fraction(0))
            fin_v = final_durs.get(v, Fraction(0))
            if abs(fin_v - expected) > abs(init_v - expected) and fin_v != peer_final:
                return []
    return chosen


def _choose_uniform_triplets(
    measure: Measure,
    symbols: list[EncodedSymbol],
    existing: frozenset[int],
    expected: Fraction | None,
    confirmed: bool,
) -> list[frozenset[int]]:
    """
    Restore unmarked triplets in a break-free (or post-break-resolution) overfull measure
    inside a confirmed meter segment when every voice shares the same overfull duration
    ``cur_len > expected`` and a contiguous all-voice plain run of ``3k`` (``k >= 2``)
    uniform-value chords accounts for exactly ``3 * (cur_len - expected)``, so converting
    that run lands every voice exactly on ``expected`` with zero breaks.
    """
    if expected is None or not confirmed or not measure:
        return []
    if _count_breaks(measure, existing)[0] != 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return []
    durs = _voice_durations(measure, existing)
    if not durs:
        return []
    cur_lens = set(durs.values())
    if len(cur_lens) != 1:
        return []
    cur_len = cur_lens.pop()
    if cur_len <= expected:
        return []
    target_plain_dur = (cur_len - expected) * 3

    voices = sorted(durs)
    # Identify chord positions that are NOT already in `existing` and where every active
    # voice participates with a single plain note value per voice (synchronized run).
    voice_runs: dict[str, list[tuple[int, str, list[int]]]] = {v: [] for v in voices}
    for pos, chord in enumerate(measure):
        by_v: dict[str, list[int]] = {}
        for v, _, idx in chord:
            by_v.setdefault(v, []).append(idx)
        for v, idxs in by_v.items():
            if any(idx in existing for idx in idxs):
                voice_runs[v].append((pos, "", idxs))
                continue
            matches = [_PLAIN.match(symbols[idx].rhythm) for idx in idxs]
            vals = {m[2] for m in matches if m is not None}
            val = vals.pop() if all(matches) and len(vals) == 1 else ""
            voice_runs[v].append((pos, val, idxs))

    # Collect candidate half-open chord intervals [span_start, span_limit) established
    # by any anchor voice whose maximal uniform plain run has exact length `need_chords`
    # (3k, k >= 2), so the triplet boundary is symmetric and never arbitrary.
    anchor_spans: set[tuple[int, int]] = set()
    for v in voices:
        entries = voice_runs[v]
        i = 0
        while i < len(entries):
            val = entries[i][1]
            if not val:
                i += 1
                continue
            j = i
            while j < len(entries) and entries[j][1] == val:
                j += 1
            need_chords = target_plain_dur / Fraction(1, int(val))
            if (
                need_chords.denominator == 1
                and int(need_chords) >= 6
                and int(need_chords) % 3 == 0
                and (j - i) == int(need_chords)
            ):
                span_start = entries[i][0]
                span_limit = entries[j][0] if j < len(entries) else len(measure)
                anchor_spans.add((span_start, span_limit))
            i = j

    valid_matches: list[dict[str, list[list[int]]]] = []
    for span_start, span_limit in sorted(anchor_spans):
        selected_groups: dict[str, list[list[int]]] = {}
        ok = True
        for v in voices:
            sub = [e for e in voice_runs[v] if span_start <= e[0] < span_limit]
            if not sub or sub[0][0] != span_start:
                ok = False
                break
            val = sub[0][1]
            if not val or any(e[1] != val for e in sub):
                ok = False
                break
            need_chords = target_plain_dur / Fraction(1, int(val))
            if (
                need_chords.denominator != 1
                or int(need_chords) < 6
                or int(need_chords) % 3 != 0
                or len(sub) != int(need_chords)
            ):
                ok = False
                break
            if not any(
                symbols[idx].rhythm.startswith("note") for _, _, idxs in sub for idx in idxs
            ):
                ok = False
                break
            selected_groups[v] = [
                [idx for _, _, idxs in sub[k : k + 3] for idx in idxs]
                for k in range(0, len(sub), 3)
            ]
        if not ok:
            continue
        candidate_all = frozenset(idx for gs in selected_groups.values() for g in gs for idx in g)
        if _count_breaks(measure, existing | candidate_all)[0] != 0:
            continue
        after = _voice_durations(measure, existing | candidate_all)
        if any(d != expected for d in after.values()):
            continue
        valid_matches.append(selected_groups)

    if len(valid_matches) != 1:
        return []
    selected_groups = valid_matches[0]

    group_counts = {len(gs) for gs in selected_groups.values()}
    if len(group_counts) == 1:
        n_groups = group_counts.pop()
        return [
            frozenset(idx for gs in selected_groups.values() for idx in gs[g])
            for g in range(n_groups)
        ]
    return [frozenset(group) for gs in selected_groups.values() for group in gs]


def _match_overfull_voice_triplets(
    entries: list[tuple[str, bool, Fraction, list[int]]],
    excess: Fraction,
) -> list[frozenset[int]]:
    """
    Match unmarked triplets in a single overfull voice whose excess duration ``excess``
    can be accounted for uniquely by beat-grid-aligned plain runs of length ``3k``.

    Each entry is ``(plain_val, is_note_only, cur_dur, symbol_indices)``.
    Tries plain ``(note|rest)`` runs first, then note-only runs (so a leading
    straight ``note_8 + rest_8`` before 9 triplet eighths does not glue into an
    11-chord run). Returns each 3-chord triplet group separately, or ``[]`` unless
    strictly one plain note value matches.
    """
    target_plain_dur = excess * 3
    matches: list[list[frozenset[int]]] = []

    for val in ("4", "8", "16", "32", "64"):
        unit = Fraction(1, int(val))
        need = target_plain_dur / unit
        if need.denominator != 1 or int(need) < 3 or int(need) % 3 != 0:
            continue
        need_int = int(need)
        beat_unit = unit * 2

        chosen_runs: list[tuple[int, int]] | None = None
        for note_only in (False, True):
            runs: list[tuple[int, int]] = []
            i = 0
            while i < len(entries):
                e_val, e_note, _, _ = entries[i]
                if e_val != val or (note_only and not e_note):
                    i += 1
                    continue
                j = i
                while (
                    j < len(entries) and entries[j][0] == val and (not note_only or entries[j][1])
                ):
                    j += 1
                length = j - i
                if length >= 3 and length % 3 == 0 and any(entries[k][1] for k in range(i, j)):
                    runs.append((i, j))
                i = j
            if sum(j - i for i, j in runs) != need_int:
                continue
            selected = {k for i, j in runs for k in range(i, j)}
            run_starts = {i for i, _ in runs}
            clock = Fraction(0)
            aligned = True
            for k, (_, _, dur, _) in enumerate(entries):
                if k in run_starts and (clock / beat_unit).denominator != 1:
                    aligned = False
                    break
                clock += dur * Fraction(2, 3) if k in selected else dur
            if aligned:
                chosen_runs = runs
                break

        if chosen_runs is not None:
            groups = [
                frozenset(idx for _, _, _, idxs in entries[k : k + 3] for idx in idxs)
                for i, j in chosen_runs
                for k in range(i, j, 3)
            ]
            matches.append(groups)

    return matches[0] if len(matches) == 1 else []


def _choose_overfull_voice_triplets(
    measure: Measure,
    symbols: list[EncodedSymbol],
    existing: frozenset[int],
    expected: Fraction | None,
    confirmed: bool,
) -> list[frozenset[int]]:
    """
    Restore unmarked triplets in an overfull voice inside a confirmed meter segment,
    covering 3-against-2 polyrhythms and mixed straight+triplet bars where TrOMR's
    chord pairing causes ``_choose_triplets`` to see phantom breaks.

    Requires either a local peer voice already at exact ``expected`` or every voice
    in the measure to be at least ``expected`` with all overfull voices uniquely
    resolved to exact ``expected``.
    """
    if expected is None or not confirmed or not measure:
        return []
    if _get_length(measure) > _MAX_MEASURE_LENGTH:
        return []
    durs = _voice_durations(measure, existing)
    if not durs:
        return []
    overfull = [v for v, d in sorted(durs.items()) if d > expected]
    if not overfull:
        return []
    has_peer_at_expected = any(d == expected for d in durs.values())
    all_at_least_expected = all(d >= expected for d in durs.values())
    if not has_peer_at_expected and not all_at_least_expected:
        return []

    resolved: list[frozenset[int]] = []
    for voice in overfull:
        entries: list[tuple[str, bool, Fraction, list[int]]] = []
        for chord in measure:
            v_items = [(dur, idx) for v, dur, idx in chord if v == voice and dur > 0]
            if not v_items:
                continue
            idxs = [idx for _, idx in v_items]
            played = min(dur * Fraction(2, 3) if idx in existing else dur for dur, idx in v_items)
            if any(idx in existing for idx in idxs):
                entries.append(("", False, played, idxs))
                continue
            plain_matches = [_PLAIN.match(symbols[idx].rhythm) for idx in idxs]
            vals = {m[2] for m in plain_matches if m is not None}
            val = vals.pop() if all(plain_matches) and len(vals) == 1 else ""
            is_note_only = all(symbols[idx].rhythm.startswith("note") for idx in idxs)
            entries.append((val, is_note_only, played, idxs))

        groups = _match_overfull_voice_triplets(entries, durs[voice] - expected)
        if not groups:
            if not has_peer_at_expected:
                return []
            continue
        resolved.extend(groups)

    return resolved


def _choose_cross_staff_triplets(
    measure: Measure,
    symbols: list[EncodedSymbol],
    existing: frozenset[int],
    expected: Fraction | None,
    confirmed: bool,
) -> list[frozenset[int]]:
    """
    Restore unmarked triplets split sequentially across staves (e.g. piano cross-staff
    arpeggios where ``lower`` plays the first 3 sixteenths and ``upper2`` continues with
    9 sixteenths in 2/4, totaling 12 sixteenths = 1/2 whole note under 3:2 compression).

    Strictly requires:
    - Confirmed meter segment and no voice already at exact ``expected``;
    - A set of voices spanning both upper and lower staves whose symbols are exclusively
      plain notes/rests of the same value ``val`` in ``{8, 16, 32}`` (none in ``existing``);
    - Strict mutual exclusion between participating voices (at most one active per chord),
      so simultaneous two-hand plain passages are never mistaken for a cross-staff run;
    - Both upper-staff and lower-staff participating voices contain at least one actual
      note (preventing a stray rest on one staff from pairing with an overfull other staff);
    - Every contiguous same-voice run in the time-ordered sequence has length a multiple
      of 3 (``% 3 == 0``), ensuring handoffs fall on the binary beat grid without leaving
      open tuplets across ``<forward>`` gaps;
    - Total participating chord count is ``3k`` (``k >= 2``) and compresses under 3:2 to
      exact ``expected`` while resolving an overfull voice or combined sequential run.
    """
    if expected is None or not confirmed or not measure:
        return []
    raw_len = _get_length(measure)
    if raw_len > _MAX_MEASURE_LENGTH:
        return []
    durs = _voice_durations(measure, existing)
    if not durs or any(d == expected for d in durs.values()):
        return []

    voice_chords: dict[str, list[tuple[int, str, bool, list[int]]]] = {}
    for pos, chord in enumerate(measure):
        by_v: dict[str, list[int]] = {}
        for v, dur, idx in chord:
            if dur > 0:
                by_v.setdefault(v, []).append(idx)
        for v, idxs in by_v.items():
            if any(idx in existing for idx in idxs):
                val = ""
                has_note = False
            else:
                matches = [_PLAIN.match(symbols[idx].rhythm) for idx in idxs]
                vals = {m[2] for m in matches if m is not None}
                val = vals.pop() if all(matches) and len(vals) == 1 else ""
                has_note = any(symbols[idx].rhythm.startswith("note") for idx in idxs)
            voice_chords.setdefault(v, []).append((pos, val, has_note, idxs))

    matches_by_val: list[list[frozenset[int]]] = []
    for val in ("8", "16", "32"):
        unit = Fraction(1, int(val))
        need = (expected * Fraction(3, 2)) / unit
        if need.denominator != 1 or int(need) < 6 or int(need) % 3 != 0:
            continue
        need_int = int(need)

        pure_voices = [
            v
            for v, entries in sorted(voice_chords.items())
            if entries and all(e[1] == val for e in entries)
        ]
        if not (
            any(is_upper_or_has_no_position(v) for v in pure_voices)
            and any(is_lower_position(v) for v in pure_voices)
        ):
            continue
        if not any(durs.get(v, Fraction(0)) > expected for v in pure_voices) and raw_len < expected * Fraction(3, 2):
            continue

        # Check strict mutual exclusion across participating voices in every chord.
        seen_positions: set[int] = set()
        ordered_events: list[tuple[int, str, bool, list[int]]] = []
        overlap = False
        for v in pure_voices:
            for pos, _, has_note, idxs in voice_chords[v]:
                if pos in seen_positions:
                    overlap = True
                    break
                seen_positions.add(pos)
                ordered_events.append((pos, v, has_note, idxs))
            if overlap:
                break
        if overlap or len(ordered_events) != need_int:
            continue
        has_upper_note = any(
            has_note and is_upper_or_has_no_position(v) for _, v, has_note, _ in ordered_events
        )
        has_lower_note = any(
            has_note and is_lower_position(v) for _, v, has_note, _ in ordered_events
        )
        if not (has_upper_note and has_lower_note):
            continue

        ordered_events.sort(key=lambda e: e[0])
        # Require every contiguous same-voice run to be a complete triplet multiple (3k)
        # so handoffs land strictly on the binary beat grid.
        runs_aligned = True
        run_len = 0
        prev_v: str | None = None
        for _, v, _, _ in ordered_events:
            if v == prev_v:
                run_len += 1
            else:
                if prev_v is not None and run_len % 3 != 0:
                    runs_aligned = False
                    break
                prev_v = v
                run_len = 1
        if not runs_aligned or run_len % 3 != 0:
            continue

        groups = [
            frozenset(idx for _, _, _, idxs in ordered_events[k : k + 3] for idx in idxs)
            for k in range(0, len(ordered_events), 3)
        ]
        matches_by_val.append(groups)

    return matches_by_val[0] if len(matches_by_val) == 1 else []


def _confirmed_expected_flags(
    symbols: list[EncodedSymbol],
    measures: list[Measure],
    expected: list[Fraction | None],
    *,
    initial_length: Fraction | None = None,
    picked_per_measure: list[list[frozenset[int]]] | None = None,
) -> list[bool]:
    """Return True per measure when its meter segment is corroborated by a clean bar at expected
    (or, for an inherited page meter, by a break-resolved triplet bar reaching expected)."""
    segs = segment_measures_by_time_signature(
        _split_into_chord_measures(symbols), initial_length=initial_length
    )
    confirmed_segs: set[int] = set()
    for idx, (measure, seg, exp) in enumerate(zip(measures, segs, expected, strict=True)):
        if exp is None or not measure:
            continue
        if _count_breaks(measure)[0] == 0:
            if max(_voice_durations(measure).values(), default=Fraction(0)) == exp:
                confirmed_segs.add(seg.segment_id)
                continue
        if seg.inherited and picked_per_measure is not None and picked_per_measure[idx]:
            picked_set = frozenset().union(*picked_per_measure[idx])
            if any(d == exp for d in _voice_durations(measure, picked_set).values()):
                confirmed_segs.add(seg.segment_id)
    return [seg.segment_id in confirmed_segs for seg in segs]


def _note_value(symbols: list[EncodedSymbol], indices: frozenset[int]) -> str:
    return symbols[min(indices)].rhythm.split("_")[1]


def _count_by_note_value(
    symbols: list[EncodedSymbol], chosen: list[list[frozenset[int]]]
) -> Counter[str]:
    return Counter(_note_value(symbols, indices) for in_measure in chosen for indices in in_measure)


class _QuintupletCandidate(NamedTuple):
    indices: frozenset[int]
    value: str
    has_tup: bool
    off_beat: bool
    group_count: int


def _find_fives(measure: Measure, symbols: list[EncodedSymbol]) -> list[_QuintupletCandidate]:
    """
    Find 5-chord runs in a voice sharing the same base plain value in {4, 8, 16, 32}
    (either plain or misclassified 3:2 triplet), plus adjacent 5+5 pairs.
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
    combined: dict[frozenset[int], _QuintupletCandidate] = {
        frozenset(indices): _QuintupletCandidate(frozenset(indices), value, has_tup, off_beat, 1)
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
                combined.setdefault(
                    merged,
                    _QuintupletCandidate(merged, value, has_tup or next_tup, off_beat, 2),
                )
    return sorted(combined.values(), key=lambda item: sorted(item.indices))


def _orphaned_triplet_remnants(
    measure: Measure, symbols: list[EncodedSymbol], quin_indices: frozenset[int]
) -> dict[int, Fraction]:
    """
    Find remaining 3:2 tuplet symbols in voices touched by `quin_indices` whose
    contiguous 3:2 run becomes incomplete (non-binary sum) once `quin_indices` are
    retyped to 5:4 quintuplets, mapping them to their plain (tuplet-stripped) durations.
    """
    affected_voices = {
        voice for chord in measure for voice, _, index in chord if index in quin_indices
    }
    remnants: dict[int, Fraction] = {}
    for voice in sorted(affected_voices):
        run: list[tuple[list[int], Fraction]] = []

        def flush_run(cur: list[tuple[list[int], Fraction]]) -> None:
            if not cur:
                return
            total = sum((d for _, d in cur), Fraction(0))
            if not is_power_of_two(total.denominator):
                for idxs, _ in cur:
                    for idx in idxs:
                        remnants[idx] = symbols[idx].remove_tuplet().get_duration().fraction

        for chord in measure:
            v_items = [(dur, idx) for v, dur, idx in chord if v == voice and dur > 0]
            if not v_items:
                continue
            if any(idx in quin_indices for _, idx in v_items):
                flush_run(run)
                run = []
                continue
            tup_idxs = [
                idx
                for _, idx in v_items
                if (info := _quintuplet_base_value(symbols[idx])) is not None and info[1]
            ]
            if len(tup_idxs) == len(v_items):
                min_dur = min(dur for dur, _ in v_items)
                run.append((tup_idxs, min_dur))
            else:
                flush_run(run)
                run = []
        flush_run(run)
    return remnants


def _choose_quintuplets(
    measure: Measure, symbols: list[EncodedSymbol], expected: Fraction | None = None
) -> tuple[list[_QuintupletCandidate], frozenset[int]]:
    """
    Restore 5:4 quintuplets in a broken measure when doing so (together with
    stripping any 3:2 tuplet remnants orphaned by retyping `note_24 -> note_20`)
    eliminates ALL breaks in the measure and (when expected length is known)
    brings affected voices to exact expected duration.
    """
    breaks = _count_breaks(measure)
    if breaks[0] == 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return [], frozenset()
    fives = _find_fives(measure, symbols)
    if not fives:
        return [], frozenset()
    chosen: list[_QuintupletCandidate] = []
    quin_overrides: dict[int, Fraction] = {}
    remnant_overrides: dict[int, Fraction] = {}
    while True:
        trials: list[
            tuple[
                tuple[int, Fraction],
                bool,
                bool,
                list[int],
                _QuintupletCandidate,
                dict[int, Fraction],
                dict[int, Fraction],
            ]
        ] = []
        for cand in fives:
            if any(i in quin_overrides for i in cand.indices):
                continue
            q_dur = Fraction(4, 5 * int(cand.value))
            next_quin_ov = {**quin_overrides, **dict.fromkeys(cand.indices, q_dur)}
            next_remnants = (
                _orphaned_triplet_remnants(measure, symbols, frozenset(next_quin_ov))
                if cand.has_tup or remnant_overrides
                else {}
            )
            combined_ov = {**next_remnants, **next_quin_ov}
            cand_breaks = _count_breaks(measure, overrides=combined_ov)
            if cand_breaks[0] < breaks[0] or (
                cand_breaks[0] == breaks[0] and cand_breaks[1] < breaks[1]
            ):
                trials.append((
                    cand_breaks,
                    not cand.has_tup,
                    cand.off_beat,
                    sorted(cand.indices),
                    cand,
                    next_quin_ov,
                    next_remnants,
                ))
        if not trials:
            break
        best_breaks, _, _, _, best_cand, best_quin_ov, best_remnants = min(
            trials, key=lambda t: t[:4]
        )
        chosen.append(best_cand)
        quin_overrides, remnant_overrides, breaks = best_quin_ov, best_remnants, best_breaks
        if breaks[0] == 0:
            break

    if not chosen or breaks[0] != 0:
        return [], frozenset()
    final_overrides = {**remnant_overrides, **quin_overrides}
    if expected is not None:
        affected_voices = {
            voice for chord in measure for voice, _, index in chord if index in final_overrides
        }
        after = _voice_durations(measure, overrides=final_overrides)
        if any(after.get(v, Fraction(0)) != expected for v in affected_voices):
            return [], frozenset()
    return chosen, frozenset(remnant_overrides)


class _PageGateBundle(NamedTuple):
    required: tuple[str, ...]
    contributions: tuple[tuple[str, int], ...]


def _resolve_page_gate(
    base_counts: Counter[str],
    bundles: list[_PageGateBundle | None],
    min_count: int,
) -> tuple[list[bool], Counter[str]]:
    """
    Greatest fixed point for atomic per-measure page gating.

    Each non-None bundle declares the note values that must all meet ``min_count``
    for the measure's bundle to survive, and the ``(note_value, weight)`` counts it
    contributes while active. Dropping a bundle removes its contributions and
    re-evaluates until convergence.
    """
    active = [bundle is not None for bundle in bundles]
    while True:
        counts = Counter(base_counts)
        for is_active, bundle in zip(active, bundles, strict=True):
            if is_active and bundle is not None:
                for value, weight in bundle.contributions:
                    counts[value] += weight
        next_active = [
            is_active
            and bundle is not None
            and all(counts[value] >= min_count for value in bundle.required)
            for is_active, bundle in zip(active, bundles, strict=True)
        ]
        if next_active == active:
            return active, counts
        active = next_active


def _restore_quintuplets(
    symbols: list[EncodedSymbol],
    *,
    initial_length: Fraction | None = None,
) -> list[EncodedSymbol]:
    """
    Restore 5:4 quintuplets whose symbols were misclassified as 3:2 triplets (e.g.
    five 16th triplets = 5/24 or four triplets + one plain 16th = 11/48 against a
    quarter note) or left plain without their "5".
    """
    measures = _split_into_measures(symbols)
    expected = _expected_measure_lengths(symbols, measures, initial_length=initial_length)
    results_per_measure = [
        _choose_quintuplets(measure, symbols, exp)
        for measure, exp in zip(measures, expected, strict=True)
    ]
    # `_choose_quintuplets` proves 0 breaks and exact expected length only when all
    # candidates in a measure commit together, so gate each measure atomically.
    bundles = [
        (
            _PageGateBundle(
                required=tuple(cand.value for cand in in_measure if not cand.has_tup),
                contributions=tuple(
                    (cand.value, cand.group_count) for cand in in_measure if not cand.has_tup
                ),
            )
            if in_measure
            else None
        )
        for in_measure, _ in results_per_measure
    ]
    surviving, _ = _resolve_page_gate(Counter(), bundles, _MIN_PLAIN_QUINTUPLETS_ON_A_PAGE)

    quintuplets: set[int] = set()
    stripped_remnants: set[int] = set()
    for is_active, (in_measure, remnants) in zip(surviving, results_per_measure, strict=True):
        if not is_active:
            continue
        for cand in in_measure:
            quintuplets.update(cand.indices)
        stripped_remnants.update(remnants)
    if not quintuplets and not stripped_remnants:
        return symbols
    result: list[EncodedSymbol] = []
    for i, symbol in enumerate(symbols):
        if i in quintuplets:
            result.append(symbol.as_quintuplet())
        elif i in stripped_remnants:
            result.append(symbol.remove_tuplet())
        else:
            result.append(symbol)
    return result


def restore_unmarked_triplets(
    symbols: list[EncodedSymbol],
    *,
    initial_length: Fraction | None = None,
) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page and returns them with unmarked triplets
    and misclassified/unmarked quintuplets restored.
    """
    symbols = _restore_quintuplets(symbols, initial_length=initial_length)
    measures = _split_into_measures(symbols)
    expected = _expected_measure_lengths(symbols, measures, initial_length=initial_length)
    picked_per_measure: list[list[frozenset[int]]] = [
        _choose_triplets(measure, symbols, exp)
        for measure, exp in zip(measures, expected, strict=True)
    ]
    confirmed = _confirmed_expected_flags(
        symbols,
        measures,
        expected,
        initial_length=initial_length,
        picked_per_measure=picked_per_measure,
    )
    uniform_per_measure: list[list[frozenset[int]]] = []
    for measure, picked, exp, is_conf in zip(
        measures, picked_per_measure, expected, confirmed, strict=True
    ):
        existing = frozenset().union(*picked) if picked else frozenset()
        extra = _choose_uniform_triplets(measure, symbols, existing, exp, is_conf)
        if not extra:
            extra = _choose_overfull_voice_triplets(measure, symbols, existing, exp, is_conf)
        if not extra:
            extra = _choose_cross_staff_triplets(measure, symbols, existing, exp, is_conf)
        uniform_per_measure.append(extra)
    # Uniform-triplet bundles are proved break-free only with their measure's `picked`
    # triplets also applied, so each bundle gates atomically on `picked + extra`.
    bundles = [
        (
            _PageGateBundle(
                required=tuple(_note_value(symbols, indices) for indices in (picked + extra)),
                contributions=tuple((_note_value(symbols, indices), 1) for indices in extra),
            )
            if extra
            else None
        )
        for picked, extra in zip(picked_per_measure, uniform_per_measure, strict=True)
    ]
    surviving_uniform, shown = _resolve_page_gate(
        _count_by_note_value(symbols, picked_per_measure),
        bundles,
        _MIN_TRIPLETS_ON_A_PAGE,
    )
    chosen = [
        picked + (extra if is_active else [])
        for picked, extra, is_active in zip(
            picked_per_measure, uniform_per_measure, surviving_uniform, strict=True
        )
    ]
    triplets = {
        index
        for in_measure in chosen
        for indices in in_measure
        if shown[_note_value(symbols, indices)] >= _MIN_TRIPLETS_ON_A_PAGE
        for index in indices
    }
    return [_as_triplet(symbol) if i in triplets else symbol for i, symbol in enumerate(symbols)]
