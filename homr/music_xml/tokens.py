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
    is_barline_or_repeat,
    is_lower_position,
    is_power_of_two,
    is_upper_or_has_no_position,
    segment_measures_by_time_signature,
    sort_token_chords,
    split_mixed_chord_tokens,
    split_mixed_token_chords,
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
        return bool(self.symbols) and is_barline_or_repeat(self.symbols[0])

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


_STANDARD_METER_LENGTHS = frozenset({
    Fraction(1, 4),
    Fraction(3, 8),
    Fraction(1, 2),
    Fraction(3, 4),
    Fraction(1, 1),
    Fraction(9, 8),
    Fraction(3, 2),
})

# Additional regular/additive meter lengths (e.g. 5/4 or 6/8+4/8 = 10/8, 7/4, 5/8, 7/8)
# accepted only when corroborated by unanimous cross-staff grand-staff agreement with zero
# support for the OCR-read numerator.
_ADDITIVE_METER_LENGTHS = _STANDARD_METER_LENGTHS | frozenset({
    Fraction(5, 8),
    Fraction(7, 8),
    Fraction(5, 4),
    Fraction(7, 4),
})


def reconcile_time_signature_tokens(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Downgrade an explicit OCR time signature when the segment's measures contradict it.

    OCR occasionally misreads stylized digits (e.g. reading 3/4 as 5/4) or additive time
    signatures (e.g. reading 6/8 + 4/8 as 4/8 or 6/8) and writes an explicit numerator that
    forces wrong bar targets and page-to-page inheritance.
    Downgrades in two strictly guarded regimes:
    1. Regular segment (>= 3 full measures): >= 75% agree on one standard regular bar length
       different from the explicit time signature, and < 15% of measures match the explicit
       signature.
    2. Unanimous grand-staff agreement (>= 2 measures, e.g. 2-bar additive 6/8+4/8=10/8
       sections): 0 measures match the explicit signature, and every measure (for len=2) or
       >= 75% (for len>=3) has both upper and lower staves independently agreeing on the exact
       same meter length in ``_ADDITIVE_METER_LENGTHS`` whose numerator is an integer under the
       OCR denominator.
    """
    if not any(s.rhythm.startswith("timeSignature") for s in symbols):
        return symbols
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(symbols)])
    measures = _split_measures(groups)
    segs = segment_measures_by_time_signature([[g.symbols for g in m] for m in measures])
    # Collect segments keyed by their leading explicit timeSignature symbol(s).
    # Each entry stores (consensus_len, voice_dur_set, cross_staff_unanimous_len_or_None).
    MeasureEntry = tuple[Fraction, frozenset[Fraction], Fraction | None]
    segments: list[tuple[list[EncodedSymbol], Fraction, list[MeasureEntry]]] = []
    cur_ts: list[EncodedSymbol] = []
    cur_exp: Fraction | None = None
    cur_lens: list[MeasureEntry] = []
    cur_seg_id: int | None = None

    def flush() -> None:
        if cur_ts and cur_exp is not None and cur_lens:
            segments.append((cur_ts, cur_exp, cur_lens))

    for measure, seg in zip(measures, segs, strict=True):
        if seg.segment_id != cur_seg_id:
            if not cur_lens and seg.time_signatures:
                if seg.explicit_length is None:
                    if cur_exp is None:
                        cur_ts = list(seg.time_signatures)
                elif cur_exp == seg.explicit_length:
                    cur_ts.extend(seg.time_signatures)
                else:
                    cur_ts = list(seg.time_signatures)
                    cur_exp = seg.explicit_length
            else:
                flush()
                cur_ts = list(seg.time_signatures)
                cur_exp = seg.explicit_length
                cur_lens = []
            cur_seg_id = seg.segment_id
        pos_durs = {p: d for p, d in _pure_position_durations(measure).items() if d > 0}
        raw_voice_durs = list(pos_durs.values())
        length_val = _consensus_duration(raw_voice_durs)
        if length_val > 0:
            has_upper = any(is_upper_or_has_no_position(p) for p in pos_durs)
            has_lower = any(is_lower_position(p) for p in pos_durs)
            unanimous = (
                length_val if (has_upper and has_lower and len(set(raw_voice_durs)) == 1) else None
            )
            cur_lens.append((length_val, frozenset(raw_voice_durs), unanimous))
    flush()

    downgrade: dict[int, str] = {}
    for ts_syms, exp, entries in segments:
        sample = entries[1:-1] if len(entries) >= 5 else entries
        mode_len: Fraction | None = None
        if len(sample) >= 3:
            counts = Counter(length_val for length_val, _, _ in sample)
            cand_len, mode_count = counts.most_common(1)[0]
            # Allow 4/2 (double alla breve, 2 whole notes) specifically when OCR read 2/2 (/2 denominator),
            # never allowing merged 4/4 bars without barlines to turn into 8/4.
            is_double_alla_breve = (
                cand_len == Fraction(2, 1)
                and exp == Fraction(1, 1)
                and any(sym.rhythm == "timeSignature2/2" for sym in ts_syms)
            )
            if (
                cand_len != exp
                and (cand_len in _STANDARD_METER_LENGTHS or is_double_alla_breve)
                and mode_count >= 3
                and mode_count * 4 >= len(sample) * 3
            ):
                if is_double_alla_breve:
                    # In a true 4/2 fugue, whole-note rests or half-bar inner voices naturally sum to 1 (= 2/2)
                    # inside bars whose sounding voices reach 2 (= 4/2); only bars bounded by 2/2 support 2/2.
                    exp_supported = sum(1 for _, voice_durs, _ in sample if max(voice_durs) == exp)
                else:
                    exp_supported = sum(1 for _, voice_durs, _ in sample if exp in voice_durs)
                if exp_supported * 20 < len(sample) * 3:  # < 15%
                    mode_len = cand_len

        if mode_len is None and len(entries) >= 2:
            exp_supported_all = sum(1 for _, voice_durs, _ in entries if exp in voice_durs)
            if exp_supported_all == 0:
                unanimous_lens = [u for _, _, u in entries if u is not None]
                if len(unanimous_lens) >= 2:
                    u_len, u_count = Counter(unanimous_lens).most_common(1)[0]
                    needed = len(entries) if len(entries) == 2 else (len(entries) * 3 + 3) // 4
                    if (
                        u_len != exp
                        and u_len in _ADDITIVE_METER_LENGTHS
                        and u_count >= needed
                    ):
                        # Require at least one explicit OCR symbol whose denominator divides u_len cleanly
                        # (e.g. 6/8+4/8 read as 4/8 or 6/8 -> denom 8, u_len = 5/4 -> 10/8).
                        denom_ok = False
                        for sym in ts_syms:
                            if explicit_time_signature_length(sym.rhythm) is None:
                                continue
                            _, _, denom_str = sym.rhythm.partition("/")
                            if denom_str.isdigit() and (u_len * int(denom_str)).denominator == 1:
                                denom_ok = True
                                break
                        if denom_ok:
                            mode_len = u_len

        if mode_len is None:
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
    segs = segment_measures_by_time_signature([[g.symbols for g in m] for m in measures])
    starts_with_time_sig = bool(segs and segs[0].time_signatures)
    segment_lengths: dict[int, list[Fraction]] = defaultdict(list)
    for pure_len, seg in zip(pure_lengths, segs, strict=True):
        if pure_len > 0:
            segment_lengths[seg.segment_id].append(pure_len)

    all_nonempty = [d for d in pure_lengths if d > 0]
    fallback = (
        inherited_length
        if inherited_length is not None and inherited_length > 0
        else (sorted(all_nonempty)[len(all_nonempty) // 2] if all_nonempty else Fraction(0))
    )
    segment_medians: dict[int, Fraction] = {}
    for seg_id in {seg.segment_id for seg in segs}:
        lengths = segment_lengths.get(seg_id, [])
        if (
            seg_id == 0
            and not starts_with_time_sig
            and inherited_length is not None
            and inherited_length > 0
        ):
            segment_medians[seg_id] = inherited_length
        elif lengths:
            segment_medians[seg_id] = sorted(lengths)[len(lengths) // 2]
        else:
            segment_medians[seg_id] = fallback

    return [
        seg.explicit_length if seg.explicit_length is not None else segment_medians[seg.segment_id]
        for seg in segs
    ]


_SIBLING_VOICE_POS: dict[str, str] = {
    "upper": "upper2",
    "upper2": "upper",
    "lower": "lower2",
    "lower2": "lower",
}

_BINARY_REST_BY_LEN: dict[Fraction, str] = {
    Fraction(1, 1): "rest_1",
    Fraction(3, 4): "rest_2.",
    Fraction(1, 2): "rest_2",
    Fraction(3, 8): "rest_4.",
    Fraction(1, 4): "rest_4",
    Fraction(3, 16): "rest_8.",
    Fraction(1, 8): "rest_8",
    Fraction(3, 32): "rest_16.",
    Fraction(1, 16): "rest_16",
    Fraction(1, 32): "rest_32",
}


def _split_leading_bar_rest_voice(
    measure: list[SymbolChord], target: Fraction
) -> list[SymbolChord]:
    """Separate a full-bar rest wrongly placed on the same voice as subsequent pitched notes.

    In fugue openings (e.g., Bach BWV 890 m.1 in 3/4), TrOMR occasionally tags an upper
    whole-bar rest with the entering voice's position (e.g., ``upper2``), placing
    ``rest_2.`` (3/4) in series before 5 eighth notes (5/8) on ``upper2`` (= 11/8).
    When the sibling voice on the same staff is completely unused in the measure, move
    that leading full-bar rest to the sibling voice; if the pitched tail is shorter than
    ``target`` by a clean single binary rest (<= target / 2) and the opposite staff fills
    the bar (confirming a full bar rather than a pickup), prepend that missing opening rest.
    """
    if target <= 0:
        return measure
    pos_events: dict[str, list[tuple[int, list[EncodedSymbol]]]] = defaultdict(list)
    for gi, group in enumerate(measure):
        if not group.is_notes():
            continue
        by_pos: dict[str, list[EncodedSymbol]] = defaultdict(list)
        for s in group.timed():
            by_pos[s.position].append(s)
        for pos, syms in by_pos.items():
            pos_events[pos].append((gi, syms))

    moves: dict[int, tuple[EncodedSymbol, str]] = {}
    prepends: dict[int, list[EncodedSymbol]] = defaultdict(list)
    other_staff_full = {
        "upper": any(
            sum(min(length(s) for s in syms) for _, syms in pos_events.get(p, [])) >= target
            for p in ("lower", "lower2")
        ),
        "lower": any(
            sum(min(length(s) for s in syms) for _, syms in pos_events.get(p, [])) >= target
            for p in ("upper", "upper2")
        ),
    }

    for pos, evs in pos_events.items():
        sibling = _SIBLING_VOICE_POS.get(pos)
        if sibling is None or sibling in pos_events or len(evs) < 2:
            continue
        first_gi, first_syms = evs[0]
        if len(first_syms) != 1:
            continue
        first_rest = first_syms[0]
        if not first_rest.rhythm.startswith("rest"):
            continue
        rest_dur = length(first_rest)
        is_full_rest = rest_dur == target or (first_rest.rhythm == "rest_1" and target <= 1)
        if not is_full_rest:
            continue
        tail_evs = evs[1:]
        if not any(not s.rhythm.startswith("rest") for _, syms in tail_evs for s in syms):
            continue
        tail_dur = sum((min(length(s) for s in syms) for _, syms in tail_evs), Fraction(0))
        if not (0 < tail_dur <= target):
            continue
        moves[id(first_rest)] = (first_rest, sibling)
        gap = target - tail_dur
        staff_key = "upper" if pos.startswith("upper") else "lower"
        rest_tok = _BINARY_REST_BY_LEN.get(gap)
        if (
            rest_tok is not None
            and 0 < gap <= target / 2
            and other_staff_full[staff_key]
        ):
            first_tail_gi = tail_evs[0][0]
            prepends[first_tail_gi].append(EncodedSymbol(rest_tok, "_", "_", "_", "_", pos))

    if not moves:
        return measure

    out: list[SymbolChord] = []
    for gi, group in enumerate(measure):
        if gi in prepends:
            out.append(SymbolChord(prepends[gi]))
        if any(id(s) in moves for s in group.symbols):
            new_syms = [
                EncodedSymbol(
                    s.rhythm,
                    s.pitch,
                    s.lift,
                    s.articulation,
                    s.slur,
                    moves[id(s)][1],
                    s.image_coordinates,
                )
                if id(s) in moves
                else s
                for s in group.symbols
            ]
            out.append(SymbolChord(new_syms, group.start))
        else:
            out.append(group)
    return out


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
        repaired = _split_leading_bar_rest_voice(measure, target)
        result.extend(_set_measure_start_times(repaired, target))
    return result


def _set_measure_start_times(measure: list[SymbolChord], target: Fraction) -> list[SymbolChord]:
    remaining = _pure_position_durations(measure)
    time = Fraction(0)
    all_ends: list[Fraction] = []
    voice_free: dict[str, Fraction] = {}
    tuplet_acc: dict[str, Fraction] = {}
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
        pos_timed_map: dict[str, list[EncodedSymbol]] = defaultdict(list)
        for s in timed:
            pos_timed_map[s.position].append(s)
        pos_is_tuplet = {
            pos: min(syms, key=length).is_tuplet() for pos, syms in pos_timed_map.items()
        }
        free = max((voice_free.get(pos, Fraction(0)) for pos in positions), default=Fraction(0))
        sync_start = max(time, free)
        pos_starts: dict[str, Fraction] = {}
        for pos in positions:
            pos_free = voice_free.get(pos, Fraction(0))
            pos_start = sync_start
            if pos_start > pos_free:
                in_open_tuplet = not is_power_of_two(tuplet_acc.get(pos, Fraction(0)).denominator)
                if in_open_tuplet and pos_is_tuplet[pos]:
                    # Never inject a `<forward>` gap inside an unclosed tuplet run.
                    pos_start = pos_free
                else:
                    if target > 0:
                        cap = target - remaining.get(pos, Fraction(0))
                        pos_start = max(pos_free, min(pos_start, cap))
                    if (
                        pos_start > pos_free
                        and pos_free > 0
                        and is_power_of_two(pos_free.denominator)
                        and not is_power_of_two((pos_start - pos_free).denominator)
                    ):
                        # Never push a binary-aligned mid-bar voice off-grid via a non-binary gap.
                        pos_start = pos_free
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
            if pos_is_tuplet[pos]:
                acc = tuplet_acc.get(pos, Fraction(0)) + dur
                tuplet_acc[pos] = Fraction(0) if is_power_of_two(acc.denominator) else acc
            else:
                tuplet_acc[pos] = Fraction(0)
        all_ends.extend(pos_starts[s.position] + length(s) for s in timed)
        min_start = unique_starts[0]
        future_ends = [end for end in all_ends if end > min_start]
        time = min(future_ends) if future_ends else min_start
    return output


def _split_mixed_chord(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    return split_mixed_chord_tokens(symbols)


def split_mixed_chords(groups: list[SymbolChord]) -> list[SymbolChord]:
    return [SymbolChord(part) for part in split_mixed_token_chords([g.symbols for g in groups])]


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
