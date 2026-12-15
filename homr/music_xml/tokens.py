"""
The tokens of a part as groups of symbols which start together, each with its
start in the measure, and the division and measure lengths found from them.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from fractions import Fraction

import numpy as np

from homr.transformer.vocabulary import (
    EncodedSymbol,
    explicit_time_signature_length,
    sort_token_chords,
)

TimeSignature = tuple[str, str]


def is_timed(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith(("note", "rest"))


def is_grace(symbol: EncodedSymbol) -> bool:
    return "G" in symbol.rhythm


def length(symbol: EncodedSymbol) -> Fraction:
    """In whole notes, 0 for grace notes."""
    return symbol.get_duration().fraction


class SymbolChord:
    def __init__(self, symbols: list[EncodedSymbol], start: Fraction = Fraction(0)) -> None:
        self.symbols = symbols
        self.start = start  # in whole notes from the start of the measure

    def __repr__(self) -> str:
        return str.join("&", [str(s) for s in self.symbols])

    @property
    def rhythm(self) -> str:
        return self.symbols[0].rhythm if self.symbols else ""

    def is_barline(self) -> bool:
        return "barline" in self.rhythm or "repeat" in self.rhythm

    def is_notes(self) -> bool:
        return bool(self.symbols) and is_timed(self.symbols[0]) and not self.is_multi_rest()

    def is_multi_rest(self) -> bool:
        return (
            len(self.symbols) == 1 and self.rhythm.startswith("rest") and self.rhythm.endswith("m")
        )

    def timed(self) -> list[EncodedSymbol]:
        """Notes and rests which take time, grace notes don't."""
        return [s for s in self.symbols if is_timed(s) and length(s) > 0]

    def into_positions(self) -> list["SymbolChord"]:
        buckets: dict[str, list[EncodedSymbol]] = defaultdict(list)
        for symbol in self.symbols:
            buckets[symbol.position].append(symbol)
        chords = [SymbolChord(s, self.start) for s in buckets.values()]
        # Voices of only rests go first
        chords.sort(key=lambda chord: not all(s.rhythm.startswith("rest") for s in chord.symbols))
        return chords


def group_into_chords(
    voice: list[EncodedSymbol], expected_length: Fraction | None = None
) -> list[SymbolChord]:
    """Groups with their start times."""
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(voice)])
    return _set_start_times(groups, expected_length)


def _pure_position_durations(measure: list[SymbolChord]) -> dict[str, Fraction]:
    """Sum each voice position's own shortest duration per group within a measure."""
    totals: dict[str, Fraction] = {}
    for group in measure:
        if not group.is_notes():
            continue
        per_pos: dict[str, Fraction] = {}
        for symbol in group.timed():
            dur = length(symbol)
            prev = per_pos.get(symbol.position)
            if prev is None or dur < prev:
                per_pos[symbol.position] = dur
        for pos, dur in per_pos.items():
            totals[pos] = totals.get(pos, Fraction(0)) + dur
    return totals


def _split_measures(groups: list[SymbolChord]) -> list[list[SymbolChord]]:
    measures: list[list[SymbolChord]] = []
    current: list[SymbolChord] = []
    for group in groups:
        current.append(group)
        if group.is_barline():
            measures.append(current)
            current = []
    if current:
        measures.append(current)
    return measures


def _consensus_duration(durations: Iterable[Fraction]) -> Fraction:
    """Representative bar length across voices in a measure.

    Prefers the most frequent positive voice duration, breaking ties toward standard
    meters (denominator <= 8) and then the longer duration (so a bar-filling melody
    still wins over a half-bar accompaniment voice, while an overlong single-voice
    tuplet misread like 17/16 cannot override clean 4/4 voices).
    """
    positive = [d for d in durations if d > 0]
    if not positive:
        return Fraction(0)
    counts = Counter(positive)
    return max(counts, key=lambda d: (counts[d], d.denominator <= 8, d))


def _measure_consensus_length(measure: list[SymbolChord]) -> Fraction:
    return _consensus_duration(_pure_position_durations(measure).values())


def reconcile_time_signature_tokens(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Downgrade an explicit OCR time signature when the segment's measures contradict it.

    OCR occasionally misreads stylized digits (e.g. reading 3/4 as 5/4) and writes an
    explicit numerator that forces wrong bar targets and page-to-page inheritance.
    When at least 3 full measures in a segment exist, >= 75% agree on one standard bar
    length different from the explicit time signature, and < 15% match the explicit
    signature, strip the contradictory numerator so the length-based estimator recovers
    the true meter (while never altering equal-length equivalents such as 3/4 vs 6/8).
    """
    if not any(s.rhythm.startswith("timeSignature") for s in symbols):
        return symbols
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(symbols)])
    measures = _split_measures(groups)
    # Collect segments keyed by their leading explicit timeSignature symbol(s).
    segments: list[tuple[list[EncodedSymbol], Fraction, list[Fraction]]] = []
    cur_ts: list[EncodedSymbol] = []
    cur_exp: Fraction | None = None
    cur_lens: list[Fraction] = []

    def flush() -> None:
        if cur_ts and cur_exp is not None and cur_lens:
            segments.append((cur_ts, cur_exp, cur_lens))

    for measure in measures:
        for group in measure:
            if group.rhythm.startswith("timeSignature"):
                ts_in_group = [s for s in group.symbols if s.rhythm.startswith("timeSignature")]
                new_exp = next(
                    (
                        exp
                        for s in ts_in_group
                        if (exp := explicit_time_signature_length(s.rhythm)) is not None
                    ),
                    None,
                )
                if not cur_lens:
                    if new_exp is None:
                        if cur_exp is None:
                            cur_ts = ts_in_group
                    elif cur_exp == new_exp:
                        cur_ts.extend(ts_in_group)
                    else:
                        cur_ts = ts_in_group
                        cur_exp = new_exp
                else:
                    flush()
                    cur_ts = ts_in_group
                    cur_exp = new_exp
                    cur_lens = []
        length_val = _measure_consensus_length(measure)
        if length_val > 0:
            cur_lens.append(length_val)
    flush()

    downgrade: dict[int, str] = {}
    for ts_syms, exp, lens in segments:
        sample = lens[1:-1] if len(lens) >= 5 else lens
        if len(sample) < 3:
            continue
        counts = Counter(sample)
        mode_len, mode_count = counts.most_common(1)[0]
        if (
            mode_len == exp
            or mode_len.denominator > 8
            or mode_len < Fraction(1, 4)
            or mode_len > Fraction(3, 2)
        ):
            continue
        if mode_count < 3 or mode_count * 4 < len(sample) * 3:
            continue
        exp_count = counts.get(exp, 0)
        if exp_count * 20 >= len(sample) * 3:  # >= 15%
            continue
        for sym in ts_syms:
            if explicit_time_signature_length(sym.rhythm) is None:
                continue
            _, _, denom_str = sym.rhythm.partition("/")
            orig_denom = int(denom_str) if denom_str.isdigit() else None
            if (
                orig_denom is not None
                and (mode_len * orig_denom).denominator == 1
                and not (orig_denom == 8 and mode_len == Fraction(1, 1))
            ):
                target_denom = orig_denom
            else:
                target_denom = max(4, mode_len.denominator)
            downgrade[id(sym)] = f"timeSignature/{target_denom}"

    if not downgrade:
        return symbols
    result: list[EncodedSymbol] = []
    for s in symbols:
        new_rhythm = downgrade.get(id(s))
        if new_rhythm is None:
            result.append(s)
        else:
            copied = EncodedSymbol(
                new_rhythm,
                s.pitch,
                s.lift,
                s.articulation,
                s.slur,
                s.position,
                s.image_coordinates,
            )
            result.append(copied)
    return result


def _measure_target_lengths(
    measures: list[list[SymbolChord]], inherited_length: Fraction | None
) -> list[Fraction]:
    """
    Target measure length per measure from explicit time signatures or the median
    consensus voice length of each time-signature segment.
    """
    pure_lengths = [_measure_consensus_length(m) for m in measures]
    explicit: list[Fraction | None] = []
    segment_ids: list[int] = []
    segment_lengths: list[list[Fraction]] = [[]]
    current_explicit: Fraction | None = None
    saw_time_sig = False
    starts_with_time_sig = False
    for idx, (measure, pure_len) in enumerate(zip(measures, pure_lengths, strict=True)):
        for group in measure:
            if group.rhythm.startswith("timeSignature"):
                if saw_time_sig or idx > 0:
                    segment_lengths.append([])
                else:
                    starts_with_time_sig = True
                saw_time_sig = True
                current_explicit = explicit_time_signature_length(group.rhythm)
        explicit.append(current_explicit)
        seg_id = len(segment_lengths) - 1
        segment_ids.append(seg_id)
        if pure_len > 0:
            segment_lengths[seg_id].append(pure_len)

    all_nonempty = [d for d in pure_lengths if d > 0]
    fallback = (
        inherited_length
        if inherited_length is not None and inherited_length > 0
        else (sorted(all_nonempty)[len(all_nonempty) // 2] if all_nonempty else Fraction(0))
    )
    segment_medians: list[Fraction] = []
    for seg_id, lengths in enumerate(segment_lengths):
        if (
            seg_id == 0
            and not starts_with_time_sig
            and inherited_length is not None
            and inherited_length > 0
        ):
            segment_medians.append(inherited_length)
        elif lengths:
            segment_medians.append(sorted(lengths)[len(lengths) // 2])
        else:
            segment_medians.append(fallback)

    return [
        exp if exp is not None else segment_medians[seg_id]
        for exp, seg_id in zip(explicit, segment_ids, strict=True)
    ]


def _set_start_times(
    groups: list[SymbolChord], expected_length: Fraction | None = None
) -> list[SymbolChord]:
    """
    Tokens say which notes start together, not when. A group starts when the earliest
    still-sounding note ends (that is how training data is grouped), but not before the
    earlier notes of its own positions (voices) have ended.

    When the transformer splits a synchronized beat into consecutive single-position
    groups—or pairs an overlong voice with a bar-filling voice in the same chord—the
    global clock or overlong voice's end would push a bar-filling voice past its own bar
    capacity (creating spurious `<forward>` gaps). Bounding each position's start by its
    remaining capacity within the measure (splitting a group only when positions diverge)
    keeps genuine mid-bar voice entries intact while preventing cross-voice drift.
    """
    measures = _split_measures(groups)
    targets = _measure_target_lengths(measures, expected_length)
    result: list[SymbolChord] = []
    for measure, target in zip(measures, targets, strict=True):
        result.extend(_set_measure_start_times(measure, target))
    return result


def _set_measure_start_times(measure: list[SymbolChord], target: Fraction) -> list[SymbolChord]:
    remaining = _pure_position_durations(measure)
    time = Fraction(0)
    all_ends: list[Fraction] = []
    voice_free: dict[str, Fraction] = {}
    output: list[SymbolChord] = []
    for group in measure:
        if group.is_barline():
            group.start = time
            output.append(group)
            return output
        timed = group.timed() if group.is_notes() else []
        if not timed:
            group.start = time
            output.append(group)
            continue
        positions = {s.position for s in timed}
        free = max((voice_free.get(pos, Fraction(0)) for pos in positions), default=Fraction(0))
        sync_start = max(time, free)
        pos_starts: dict[str, Fraction] = {}
        for pos in positions:
            pos_free = voice_free.get(pos, Fraction(0))
            pos_start = sync_start
            if target > 0 and pos_start > pos_free:
                cap = target - remaining.get(pos, Fraction(0))
                pos_start = max(pos_free, min(pos_start, cap))
            pos_starts[pos] = pos_start

        unique_starts = sorted(set(pos_starts.values()))
        if len(unique_starts) == 1:
            group.start = unique_starts[0]
            output.append(group)
        else:
            buckets: dict[Fraction, list[EncodedSymbol]] = defaultdict(list)
            for symbol in group.symbols:
                buckets[pos_starts.get(symbol.position, sync_start)].append(symbol)
            for start_t in sorted(buckets):
                output.append(SymbolChord(buckets[start_t], start_t))

        per_pos_min: dict[str, Fraction] = {}
        # A position can hold notes of different lengths, the shortest one frees it
        for symbol in sorted(timed, key=length, reverse=True):
            dur = length(symbol)
            pos_start = pos_starts[symbol.position]
            voice_free[symbol.position] = pos_start + dur
            per_pos_min[symbol.position] = dur
        for pos, dur in per_pos_min.items():
            remaining[pos] = max(Fraction(0), remaining.get(pos, Fraction(0)) - dur)
        all_ends.extend(pos_starts[s.position] + length(s) for s in timed)
        min_start = unique_starts[0]
        future_ends = [end for end in all_ends if end > min_start]
        time = min(future_ends) if future_ends else min_start
    return output


_BEFORE_NOTES_ORDER = ["clef", "keySignature", "timeSignature"]


def _split_mixed_chord(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    """
    The transformer sometimes joins a clef, key, time signature or barline to a chord
    of notes, e.g. a clef change in one staff on the beat where the other staff plays.
    Split it: clefs, keys and time signatures go before the notes (in the order they
    have at the start of a line), barlines and repeats after them.
    """
    notes = [s for s in symbols if is_timed(s)]
    if not notes or len(notes) == len(symbols):
        return [symbols]
    others = [s for s in symbols if not is_timed(s)]
    after = [s for s in others if "barline" in s.rhythm or "repeat" in s.rhythm]
    before: dict[str, list[EncodedSymbol]] = defaultdict(list)
    for s in others:
        if s not in after:
            before[s.rhythm.split("_")[0].split("/")[0]].append(s)
    rank = {kind: i for i, kind in enumerate(_BEFORE_NOTES_ORDER)}
    ordered = sorted(before, key=lambda kind: rank.get(kind, len(rank)))
    return [*(before[kind] for kind in ordered), notes, *([s] for s in after)]


def split_mixed_chords(groups: list[SymbolChord]) -> list[SymbolChord]:
    result: list[SymbolChord] = []
    split_barline = False
    for group in groups:
        parts = _split_mixed_chord(group.symbols)
        if split_barline and group.is_barline() and len(parts) == 1:
            # The barline split off the previous chord and this one are the same barline:
            # keep one, preferring a repeat or double barline over a plain barline.
            if group.rhythm == "barline" and result[-1].rhythm != "barline":
                split_barline = False
                continue
            result.pop()
        result.extend(SymbolChord(part) for part in parts)
        split_barline = len(parts) > 1 and result[-1].is_barline()
    return result


def division_and_measure_lengths(
    groups: list[SymbolChord],
) -> tuple[int, list[Fraction], Fraction]:
    """
    The division, one measure length per time signature, estimated from the measures
    up to the next time signature, and the length of the measures before the first time
    signature. Measures before the first one also count towards it.
    """
    lengths = [Fraction(1, 4)] + [length(s) for g in groups if g.is_notes() for s in g.timed()]
    division = math.lcm(*(d.denominator for d in lengths))
    segments: list[list[Fraction]] = [[]]
    leading: list[Fraction] = []
    has_time_signature = False
    pos_ends: dict[str, Fraction] = {}
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            bar_len = _consensus_duration(pos_ends.values())
            if bar_len > 0:
                segments[-1].append(bar_len)
                pos_ends = {}
            if has_time_signature:
                segments.append([])
            else:
                leading = list(segments[0])
            has_time_signature = True
        elif group.is_barline():
            bar_len = _consensus_duration(pos_ends.values())
            if bar_len > 0:
                segments[-1].append(bar_len)
            pos_ends = {}
        elif group.is_notes():
            for s in group.timed():
                end_t = group.start + length(s)
                prev = pos_ends.get(s.position, Fraction(0))
                if end_t > prev:
                    pos_ends[s.position] = end_t
    bar_len = _consensus_duration(pos_ends.values())
    if bar_len > 0:
        segments[-1].append(bar_len)
    all_measures = [d for segment in segments for d in segment]
    if not all_measures:
        return division, [Fraction(1)] * len(segments), Fraction(1)
    # A time signature without measures after it, e.g. a courtesy one at the end of a
    # system, belongs to the measures of the next one
    result: list[Fraction] = []
    following = Fraction(np.median(all_measures))  # type: ignore[arg-type]
    for segment in reversed(segments):
        if segment:
            following = Fraction(np.median(segment))  # type: ignore[arg-type]
        result.append(following)
    result.reverse()
    leading_length = Fraction(np.median(leading)) if leading else result[0]  # type: ignore[arg-type]
    return division, result, leading_length


def time_signature_of(rhythm: str, measure_length: Fraction) -> tuple[int, int]:
    """
    Beats and beat type of a time signature token, e.g. timeSignature3/4. Without a
    numerator, e.g. timeSignature/4, the beats come from the measure length. If it's no
    whole number of beats, the beat type gets smaller, so that the measures still fit.
    """
    numerator, denominator_text = rhythm.removeprefix("timeSignature").split("/")
    denominator = int(denominator_text)
    if numerator:
        return int(numerator), denominator
    for candidate in (denominator, 2 * denominator, 4 * denominator):
        beats = measure_length * candidate
        if beats.denominator == 1 and candidate <= 16:  # noqa: PLR2004
            beats_int = max(int(beats), 1)
            if candidate == 16 and denominator < 16 and beats_int not in (3, 6, 9, 12):
                continue
            return beats_int, candidate
    # An unusual length, likely a wrong estimate
    return max(round(measure_length * denominator), 1), denominator


def starts_with_time_signature(groups: list[SymbolChord]) -> bool:
    """Whether a time signature comes before the first note, rest or barline."""
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            return True
        if group.rhythm.startswith(("note", "rest", "measureRest")) or group.is_barline():
            return False
    return False


def time_signature_length(time: TimeSignature | None) -> Fraction | None:
    if time is None:
        return None
    try:
        result = Fraction(int(time[0]), int(time[1]))
    except (ValueError, ZeroDivisionError):
        return None
    return result if result > 0 else None
