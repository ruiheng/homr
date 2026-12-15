"""Passes which complete the model after all tokens are laid out, in the order of PASSES."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from homr.music_xml import mapping
from homr.music_xml import model as m
from homr.music_xml.accidentals import _key_signature_alters, add_accidentals
from homr.music_xml.builder import get_xml_voice
from homr.music_xml.tuplets import mark_tuplets


def rebalance_voices(part: m.Part) -> None:
    """Stable, non-overlapping voices per staff for each measure."""
    for measure in part.measures:
        if not measure.is_rest_filler:
            _rebalance_measure(measure)


def _rebalance_measure(measure: m.Measure) -> None:
    events: list[list[m.Note]] = []
    for note in measure.notes():
        last = events[-1][0] if events else None
        if note.is_chord and last is not None and _same_event(last, note):
            events[-1].append(note)
        else:
            events.append([note])
    by_staff: dict[int, list[list[m.Note]]] = defaultdict(list)
    for event in events:
        by_staff[event[0].staff].append(event)
    for staff, staff_events in by_staff.items():
        ordered = sorted(staff_events, key=lambda e: (e[0].start, e[0].end))
        has_overlap = _has_time_overlap(ordered)
        active: list[tuple[int, int]] = []  # end and voice
        for event in ordered:
            first = event[0]
            active = [(end, voice) for end, voice in active if end > first.start]
            used = {voice for _, voice in active}
            # Keep a single monophonic line in voice 1 even when stem flips tag notes as upper2;
            # honor is_second_voice only when the staff actually has overlapping polyphony.
            voice = 2 if (has_overlap and first.is_second_voice) else 1
            if voice in used:
                voice = next(v for v in range(1, len(used) + 2) if v not in used)
            active.append((first.end, voice))
            for note in event:
                note.voice = get_xml_voice(staff, voice - 1)


def _has_time_overlap(ordered: list[list[m.Note]]) -> bool:
    max_end = -1
    for event in ordered:
        first = event[0]
        if first.end <= first.start:
            continue
        if first.start < max_end:
            return True
        max_end = max(max_end, first.end)
    return False


def _same_event(a: m.Note, b: m.Note) -> bool:
    return (a.staff, a.start, a.end) == (b.staff, b.start, b.end)


def convert_ties(part: m.Part) -> None:
    """
    The model learns slurs and ties as one class, so a tie reaches us as a slur.
    A slur is a tie when it joins a chord to the next chord of its own voice and
    both notes have the same pitch. Ties cross barlines, so this runs per part.
    """
    previous: dict[tuple[int, int], list[m.Note]] = {}
    for measure in part.measures:
        for event in measure.chords():
            key = (event[0].staff, event[0].voice)
            before = previous.get(key)
            previous[key] = event
            if before is not None:
                _tie_event(before, event)


def _slur(note: m.Note, slur_type: str) -> m.Slur | None:
    return next((s for s in note.slurs if s.type == slur_type), None)


def _tie_event(before: list[m.Note], after: list[m.Note]) -> None:
    """
    Each slurred note looks for its own pitch in the next chord: the model marks the
    notehead which the curve touches, not the whole chord.
    """
    is_tied = False
    for start_note in before:
        begin = _slur(start_note, "start")
        if begin is None or start_note.pitch is None:
            continue
        for stop_note in after:
            if stop_note.pitch is None or stop_note.pitch.key() != start_note.pitch.key():
                continue
            end = _slur(stop_note, "stop")
            if end is None:
                continue
            start_note.slurs.remove(begin)
            stop_note.slurs.remove(end)
            start_note.ties.insert(0, "start")
            stop_note.ties.insert(0, "stop")
            is_tied = True
            break
    if is_tied and len(before) > 1 and len(after) > 1:
        # A tied chord is engraved with a tie on every held notehead
        after_by_pitch = {n.pitch.key(): n for n in after if n.pitch is not None}
        for start_note in before:
            if start_note.pitch is None:
                continue
            held = after_by_pitch.get(start_note.pitch.key())
            if held is None or "start" in start_note.ties or "stop" in held.ties:
                continue
            start_note.ties.insert(0, "start")
            held.ties.insert(0, "stop")


def add_stems(part: m.Part) -> None:
    """Where a staff has two voices in a measure, the first has stems up, the second down."""
    for measure in part.measures:
        notes = [n for n in measure.notes() if not n.is_rest]
        for staff in {n.staff for n in notes}:
            on_staff = [n for n in notes if n.staff == staff]
            if len({n.is_second_voice for n in on_staff if n.position}) < 2:
                continue
            for note in on_staff:
                note.stem = "down" if note.is_second_voice else "up"


@dataclass
class _BeamEvent:
    notes: list[m.Note]
    is_grace: bool
    state: str | None
    start: tuple[int, int]  # measure and time within it
    end: tuple[int, int]

    @property
    def position(self) -> str:
        return self.notes[0].position or ""

    @property
    def staff(self) -> int:
        return self.notes[0].staff


def convert_beams(part: m.Part) -> None:
    """
    Turns the primary beam states into complete beams. Groups are formed per
    position of the model rather than per voice; rests don't interrupt a group and it
    can cross a barline. A beam which continues on the other staff joins the open
    group there. Secondary beams and hooks follow from the durations.
    """
    open_groups: dict[tuple[str, bool], list[_BeamEvent]] = {}
    groups: list[list[_BeamEvent]] = []

    def close(key: tuple[str, bool]) -> None:
        group = open_groups.pop(key, [])
        if len(group) >= 2:
            groups.append(group)

    for event in _beam_events(part):
        key = (event.position, event.is_grace)
        if event.state is None or _beam_count(event.notes[0]) == 0:
            close(key)
            continue
        if event.state == "begin":
            close(key)
        elif key not in open_groups:
            other = _cross_staff_group(open_groups, event)
            if other is not None:
                open_groups[other].append(event)
                if event.state == "end":
                    close(other)
                continue
        open_groups.setdefault(key, []).append(event)
        if event.state == "end":
            close(key)
    for key in list(open_groups):
        close(key)
    for group in groups:
        _join_voice(group)
    _resolve_voice_overlaps(part)
    for group in groups:
        for run in _split_same_voice_runs(group):
            _write_beams([event.notes[0] for event in run])


def _split_same_voice_runs(group: list[_BeamEvent]) -> list[list[_BeamEvent]]:
    """Split a beam group into contiguous same-voice runs of length >= 2."""
    runs: list[list[_BeamEvent]] = []
    current: list[_BeamEvent] = []
    for event in group:
        voice = event.notes[0].voice
        if current and current[-1].notes[0].voice != voice:
            if len(current) >= 2:
                runs.append(current)
            current = [event]
        else:
            current.append(event)
    if len(current) >= 2:
        runs.append(current)
    return runs


def _resolve_voice_overlaps(part: m.Part) -> None:
    """Restore strict non-overlap per (measure, voice) after cross-voice beam joining.

    `_join_voice` merges beamed notes into one voice, which can occasionally collide with
    another note or rest occupying the same time span in that voice (producing illegal
    intra-voice `<backup>` jumps). Spill colliding events—preferring to keep pitched notes
    over rests and higher pitches over lower—into the lowest non-overlapping voice on the
    event's own staff while leaving clean voices and non-overlapping cross-staff beams untouched.
    """
    for measure in part.measures:
        if measure.is_rest_filler:
            continue
        chords = measure.chords()
        by_voice: dict[int, list[list[m.Note]]] = defaultdict(list)
        for chord in chords:
            if not chord[0].is_grace:
                by_voice[chord[0].voice].append(chord)
        occupied: dict[int, list[tuple[int, int]]] = {
            voice: [(c[0].start, c[0].end) for c in v_chords if c[0].end > c[0].start]
            for voice, v_chords in by_voice.items()
        }
        spilled_in: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for voice, v_chords in sorted(by_voice.items()):
            ordered = sorted(v_chords, key=lambda c: (c[0].start, c[0].end))
            if not _has_time_overlap(ordered):
                continue
            prioritized = sorted(
                v_chords,
                key=lambda c: (
                    c[0].start,
                    1 if c[0].is_rest else 0,
                    -_chord_top_pitch_key(c),
                    c[0].end,
                ),
            )
            kept: list[tuple[int, int]] = []
            for chord in prioritized:
                first = chord[0]
                span = (first.start, first.end)
                if first.end <= first.start or not _overlaps_any(kept, span):
                    if first.end > first.start:
                        kept.append(span)
                    continue
                target_voice = _find_free_voice(occupied, first.staff, span, exclude=voice)
                for note in chord:
                    note.voice = target_voice
                occupied.setdefault(target_voice, []).append(span)
                spilled_in[target_voice].append(span)
            occupied[voice] = [*spilled_in[voice], *kept]


def _overlaps_any(spans: list[tuple[int, int]], span: tuple[int, int]) -> bool:
    start, end = span
    return any(s < end and start < e for s, e in spans)


def _find_free_voice(
    occupied: dict[int, list[tuple[int, int]]],
    staff: int,
    span: tuple[int, int],
    exclude: int,
) -> int:
    layer = 0
    while True:
        candidate = get_xml_voice(staff, layer)
        if candidate != exclude and not _overlaps_any(occupied.get(candidate, []), span):
            return candidate
        layer += 1


def _chord_top_pitch_key(chord: list[m.Note]) -> int:
    step_order = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    best = -10_000
    for note in chord:
        if note.pitch is None:
            continue
        try:
            octave = int(note.pitch.octave)
        except ValueError:
            octave = 4
        alter = int(note.pitch.alter) if isinstance(note.pitch.alter, int) else 0
        midi = 12 * (octave + 1) + step_order.get(note.pitch.step, 0) + alter
        best = max(best, midi)
    return best


def _join_voice(group: list[_BeamEvent]) -> None:
    """
    A beam is drawn within one voice. A beam across staves belongs to the voice of the
    staff with most of its notes, the notes on the other staff are cross-staff notes.
    On a tie it's the lower staff, so that a passage of such beams keeps one voice.
    """
    staves = Counter(event.staff for event in group)
    main = max(staves, key=lambda staff: (staves[staff], staff))
    voice = next(event.notes[0].voice for event in group if event.staff == main)
    for event in group:
        for note in event.notes:
            note.voice = voice


def _beam_events(part: m.Part) -> list[_BeamEvent]:
    events: list[_BeamEvent] = []
    for measure_no, measure in enumerate(part.measures):
        for chord in measure.chords():
            first = chord[0]
            state = next((n.beam_state for n in chord if n.beam_state), None)
            if first.position is None or first.is_rest:
                continue
            events.append(
                _BeamEvent(
                    chord, first.is_grace, state, (measure_no, first.start), (measure_no, first.end)
                )
            )
    return sorted(events, key=lambda e: e.start)  # stable


def _cross_staff_group(
    open_groups: dict[tuple[str, bool], list[_BeamEvent]], event: _BeamEvent
) -> tuple[str, bool] | None:
    """The open group on the other staff which the event can continue, if there is one."""
    # The other staff is the staff of the group's first note: its last one can be on
    # this staff already, joined from here
    candidates = [
        key
        for key, group in open_groups.items()
        if key[1] == event.is_grace
        and group[0].staff != event.staff
        and group[-1].end <= event.start
    ]
    return candidates[0] if len(candidates) == 1 else None


def _beam_count(note: m.Note) -> int:
    return mapping.BEAMS_PER_TYPE.get(note.type or "", 0)


def _write_beams(notes: list[m.Note]) -> None:
    counts = [_beam_count(n) for n in notes]
    for index, note in enumerate(notes):
        for level in range(1, counts[index] + 1):
            has_previous = index > 0 and counts[index - 1] >= level
            has_next = index < len(notes) - 1 and counts[index + 1] >= level
            if has_previous and has_next:
                beam = "continue"
            elif has_previous:
                beam = "end"
            elif has_next:
                beam = "begin"
            else:
                beam = "forward hook" if index == 0 else "backward hook"
            note.beams.append((level, beam))


PASSES = [rebalance_voices, convert_ties, add_accidentals, add_stems, convert_beams, mark_tuplets]


def shorten_measure_rests_in_pickup(parts: list[m.Part]) -> None:
    """
    A part with nothing in its first measure gets a whole-measure rest there. If
    another part has a shorter first measure, it's a pickup and the rest has to be
    as short. A first measure without any notes or rests gets such a rest too.
    """
    if any(not p.measures or p.divisions <= 0 for p in parts):
        return
    played = [
        Fraction(p.measures[0].end(), p.divisions)
        for p in parts
        if any(not n.is_rest for n in p.measures[0].notes())
    ]
    if not played:
        return
    pickup = max(played)
    for part in parts:
        measure = part.measures[0]
        duration = max(1, int(pickup * part.divisions))
        notes = measure.notes()
        if not notes:
            for staff in (1, 2) if part.has_two_staves else (1,):
                voice = 1 if staff == 1 else 5
                measure.items.append(m.Note(staff, voice, is_measure_rest=True, duration=duration))
            continue
        only_measure_rests = all(n.is_measure_rest for n in notes)
        if only_measure_rests and Fraction(measure.end(), part.divisions) > pickup:
            for note in notes:
                note.duration = duration


@dataclass
class _SystemSlice:
    measures: list[m.Measure]
    leading_key: m.Key | None
    effective_fifths: int
    has_pitched_notes: bool
    ends_with_section_barline: bool
    starts_with_repeat: bool


def _leading_key(measure: m.Measure) -> m.Key | None:
    """Leading key signature of a system's first measure (before any notes)."""
    first_note = min((n.start for n in measure.notes()), default=None)
    for item in measure.items:
        if isinstance(item, m.Key) and (first_note is None or item.time <= first_note):
            return item
    return None


def _last_key_in_system(measures: list[m.Measure], fallback: int) -> int:
    last = fallback
    for measure in measures:
        for item in measure.items:
            if isinstance(item, m.Key):
                last = item.fifths
    return last


def _ends_with_section_barline(measure: m.Measure) -> bool:
    for item in measure.items:
        if isinstance(item, m.Barline) and item.location != "left":
            for child in item.children:
                if isinstance(child, m.Repeat):
                    return True
                if isinstance(child, m.BarStyle) and child.style != "regular":
                    return True
    return False


def _starts_with_repeat(measure: m.Measure) -> bool:
    for item in measure.items:
        if isinstance(item, m.Barline) and item.location == "left":
            if any(isinstance(child, m.Repeat) for child in item.children):
                return True
    return False


def _starts_new_system(measure: m.Measure) -> bool:
    first_note = min((n.start for n in measure.notes()), default=None)
    return any(
        isinstance(item, m.NewSystem) and (first_note is None or item.time <= first_note)
        for item in measure.items
    )


def _split_part_systems(part: m.Part) -> list[_SystemSlice]:
    """Split a part into systems while tracking effective key across deduplicated systems.

    `remove_duplicated_symbols` drops repeated keySignature tokens on consecutive systems,
    so a system with `leading_key=None` inherits the previous system's ending key.
    """
    groups: list[list[m.Measure]] = []
    for measure in part.measures:
        if not groups or _starts_new_system(measure):
            groups.append([measure])
        else:
            groups[-1].append(measure)
    slices: list[_SystemSlice] = []
    cur_fifths = 0
    for group in groups:
        lk = _leading_key(group[0])
        effective = lk.fifths if lk is not None else cur_fifths
        has_pitched = any(not n.is_rest for measure in group for n in measure.notes())
        slices.append(
            _SystemSlice(
                measures=group,
                leading_key=lk,
                effective_fifths=effective,
                has_pitched_notes=has_pitched,
                ends_with_section_barline=_ends_with_section_barline(group[-1]),
                starts_with_repeat=_starts_with_repeat(group[0]),
            )
        )
        cur_fifths = _last_key_in_system(group, effective)
    return slices


def _apply_key_correction(sys_slice: _SystemSlice, new_fifths: int) -> None:
    """Update a system's logical key and shift diatonic pitches on changed steps.

    Actual `<key>` elements in measure items are reconciled in one final pass by
    `_sync_leading_keys` so deduplicated downstream systems never inherit a mutated key.
    """
    old_fifths = sys_slice.effective_fifths
    if old_fifths == new_fifths:
        return
    sys_slice.effective_fifths = new_fifths
    old_alters = _key_signature_alters(old_fifths)
    new_alters = _key_signature_alters(new_fifths)
    changed_steps = {s for s in "CDEFGAB" if old_alters.get(s, 0) != new_alters.get(s, 0)}
    if not changed_steps:
        return
    for measure in sys_slice.measures:
        stop_time: int | None = None
        for item in measure.items:
            if isinstance(item, m.Key) and item is not sys_slice.leading_key:
                stop_time = item.time if stop_time is None else min(stop_time, item.time)
        for note in measure.notes():
            if stop_time is not None and note.start >= stop_time:
                continue
            if note.pitch is None or note.pitch.step not in changed_steps:
                continue
            cur_alter = 0 if note.pitch.alter is None else note.pitch.alter
            old_k = old_alters.get(note.pitch.step, 0)
            if cur_alter == old_k:
                new_k = new_alters.get(note.pitch.step, 0)
                note.pitch.alter = new_k if new_k != 0 else None
        if stop_time is not None:
            break


def _sync_leading_keys(part_systems: list[list[_SystemSlice]]) -> None:
    """Materialize the reconciled key state back into each part's `<key>` stream.

    Guarantees that every system's effective key at measure 0 matches the running XML
    key signature even when `remove_duplicated_symbols` omitted repeated key tokens.
    """
    for systems in part_systems:
        cur_fifths = 0
        for sys_slice in systems:
            if sys_slice.leading_key is not None:
                sys_slice.leading_key.fifths = sys_slice.effective_fifths
            elif sys_slice.effective_fifths != cur_fifths:
                lk = m.Key(sys_slice.effective_fifths, time=0)
                sys_slice.measures[0].items.insert(0, lk)
                sys_slice.leading_key = lk
            cur_fifths = _last_key_in_system(sys_slice.measures, sys_slice.effective_fifths)


def _linked_part_components(
    part_systems: list[list[_SystemSlice]],
) -> list[list[int]]:
    """Group parts that share the same effective key signature on at least half of shared systems.

    Transposing instruments keep a non-zero key offset from concert-pitch parts on most
    systems, so even a single-system key miscount collision will not link them together.
    """
    n_parts = len(part_systems)
    adj: dict[int, set[int]] = {i: set() for i in range(n_parts)}
    for a in range(n_parts):
        sys_a = part_systems[a]
        for b in range(a + 1, n_parts):
            sys_b = part_systems[b]
            shared = 0
            same = 0
            for sa, sb in zip(sys_a, sys_b, strict=False):
                if sa.has_pitched_notes and sb.has_pitched_notes:
                    shared += 1
                    if sa.effective_fifths == sb.effective_fifths:
                        same += 1
            if shared > 0 and same * 2 >= shared:
                adj[a].add(b)
                adj[b].add(a)
    visited: set[int] = set()
    components: list[list[int]] = []
    for start in range(n_parts):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))
    return components


def reconcile_key_signatures(parts: list[m.Part]) -> None:
    """Smooth out line-start key-signature miscounts before tie/accidental passes.

    1) Cross-part same-system consensus: among parts that agree on at least half of shared
       pitched systems (excluding transposing instruments), resolve same-sign/zero key
       disagreements on individual systems via system majority, breaking ties by
       page-wide pitched-system frequency.
    2) Within-part cross-system flicker cleanup: fix isolated flanked miscounts
       (e.g. [-5, -3, -5]) and dense-key system-0 under-counts (e.g. [-3, -5, -5]
       without a section barline) without touching genuine modulations.
    """
    if not parts:
        return
    part_systems = [_split_part_systems(part) for part in parts]

    # Phase 1: Cross-part same-system consensus
    if len(parts) >= 2:
        for comp in _linked_part_components(part_systems):
            if len(comp) < 2:
                continue
            page_counts = Counter(
                sys.effective_fifths
                for p_idx in comp
                for sys in part_systems[p_idx]
                if sys.has_pitched_notes
            )
            max_sys = max(len(part_systems[p_idx]) for p_idx in comp)
            for sys_idx in range(max_sys):
                entries = [
                    (p_idx, part_systems[p_idx][sys_idx])
                    for p_idx in comp
                    if sys_idx < len(part_systems[p_idx])
                    and part_systems[p_idx][sys_idx].has_pitched_notes
                ]
                if len(entries) < 2:
                    continue
                sys_counts = Counter(sys.effective_fifths for _, sys in entries)
                if len(sys_counts) <= 1:
                    continue
                ranked = sorted(
                    sys_counts,
                    key=lambda k: (sys_counts[k], page_counts[k]),
                    reverse=True,
                )
                winner = ranked[0]
                runner_up = ranked[1]
                if (sys_counts[winner], page_counts[winner]) == (
                    sys_counts[runner_up],
                    page_counts[runner_up],
                ):
                    continue
                for _, sys in entries:
                    if sys.effective_fifths == winner:
                        continue
                    if sys.effective_fifths * winner >= 0:
                        _apply_key_correction(sys, winner)

    # Phase 2: Within-part cross-system flicker cleanup
    for systems in part_systems:
        pitched = [(idx, sys) for idx, sys in enumerate(systems) if sys.has_pitched_notes]
        if len(pitched) < 3:
            continue
        fifths_seq = [sys.effective_fifths for _, sys in pitched]
        counts = Counter(fifths_seq)
        if len(counts) <= 1:
            continue
        top_two = counts.most_common(2)
        dom, dom_count = top_two[0]
        if dom_count < 2 or (len(top_two) > 1 and top_two[1][1] == dom_count):
            continue
        # B1: Isolated flanked flicker (or recurring flicker key that reverts to dom)
        reverted_keys: set[int] = set()
        for pos, k in enumerate(fifths_seq):
            if k == dom:
                continue
            has_dom_after = dom in fifths_seq[pos + 1 :]
            has_dom_before = dom in fifths_seq[:pos]
            if has_dom_before and has_dom_after:
                reverted_keys.add(k)
        for pos, (sys_idx, sys) in enumerate(pitched):
            cur = sys.effective_fifths
            if cur == dom:
                continue
            if cur * dom < 0 or abs(cur - dom) > 2:
                continue
            has_dom_before = dom in fifths_seq[:pos]
            has_dom_after = dom in fifths_seq[pos + 1 :]
            flanked = has_dom_before and has_dom_after
            recurring_flicker = cur in reverted_keys and (has_dom_before or has_dom_after)
            if not (flanked or recurring_flicker):
                continue
            prev_section = sys_idx > 0 and (
                systems[sys_idx - 1].ends_with_section_barline or sys.starts_with_repeat
            )
            next_section = sys_idx + 1 < len(systems) and (
                sys.ends_with_section_barline or systems[sys_idx + 1].starts_with_repeat
            )
            bounded_before = not has_dom_before or prev_section
            bounded_after = not has_dom_after or next_section
            if bounded_before and bounded_after:
                continue
            _apply_key_correction(sys, dom)

        # B2: System-0 dense-key under-count (e.g. [-3, -5, -5] with time sig crowding)
        rest_fifths = [sys.effective_fifths for _, sys in pitched[1:]]
        first_sys_idx, first_sys = pitched[0]
        if len(rest_fifths) >= 2 and len(set(rest_fifths)) == 1:
            k_rest = rest_fifths[0]
            k0 = first_sys.effective_fifths
            section_after_first = first_sys.ends_with_section_barline or (
                first_sys_idx + 1 < len(systems) and systems[first_sys_idx + 1].starts_with_repeat
            )
            if (
                not section_after_first
                and abs(k_rest) >= 3
                and k0 * k_rest >= 0
                and abs(k0) < abs(k_rest)
                and abs(k_rest - k0) <= 2
            ):
                _apply_key_correction(first_sys, k_rest)

    _sync_leading_keys(part_systems)


_DIATONIC_STEPS = ("C", "D", "E", "F", "G", "A", "B")
_STEP_TO_INDEX = {step: idx for idx, step in enumerate(_DIATONIC_STEPS)}


def _clef_bottom_line_diatonic(sign: str, line: str) -> int | None:
    """Diatonic pitch index (`octave * 7 + step_idx`) of staff line 1 for a standard clef."""
    try:
        line_num = int(line)
    except ValueError:
        return None
    if sign == "G":
        ref = 4 * 7 + _STEP_TO_INDEX["G"]  # G4 on `line_num`
    elif sign == "F":
        ref = 3 * 7 + _STEP_TO_INDEX["F"]  # F3 on `line_num`
    elif sign == "C":
        ref = 4 * 7 + _STEP_TO_INDEX["C"]  # C4 on `line_num`
    else:
        return None
    return ref - 2 * (line_num - 1)


def _shift_pitch_diatonic(
    pitch: m.Pitch, delta: int, key_alters: dict[str, int] | None = None
) -> None:
    if delta == 0:
        return
    old_step = pitch.step
    step_idx = _STEP_TO_INDEX.get(old_step)
    if step_idx is None:
        return
    try:
        octave = int(pitch.octave)
    except ValueError:
        return
    shifted = octave * 7 + step_idx + delta
    new_octave, new_step_idx = divmod(shifted, 7)
    new_step = _DIATONIC_STEPS[new_step_idx]
    pitch.step = new_step
    pitch.octave = str(new_octave)
    if key_alters:
        cur_alter = 0 if pitch.alter is None else pitch.alter
        if cur_alter == key_alters.get(old_step, 0):
            new_k = key_alters.get(new_step, 0)
            pitch.alter = new_k if new_k != 0 else None


def reconcile_grand_staff_clefs(parts: list[m.Part]) -> None:
    """Correct misread C clefs on two-staff grand staves (e.g. piano) before accidentals.

    Vision models occasionally misread a degraded treble clef on a piano grand staff as
    a C clef (e.g. C4 tenor clef), shifting every note in that system by a ninth and
    breaking downstream parsers. Only runs on two-staff parts that already contain at
    least one G or F clef (leaving genuine single-staff viola/cello/trombone C clefs
    and hypothetical all-C-clef early-keyboard scores untouched), shifts pitches in the
    affected clef scope by the exact staff-line diatonic offset, and recomputes diatonic
    `alter` values under the active key signature while preserving explicit accidentals.
    """
    for part in parts:
        if not part.has_two_staves:
            continue
        all_clefs = [
            item for measure in part.measures for item in measure.items if isinstance(item, m.Clef)
        ]
        if not any(c.sign in ("G", "F") for c in all_clefs):
            continue
        if not any(c.sign == "C" for c in all_clefs):
            continue

        staff_targets: dict[int, tuple[str, str]] = {}
        for staff_num, default_target in ((1, ("G", "2")), (2, ("F", "4"))):
            counts = Counter(
                (c.sign, c.line)
                for c in all_clefs
                if c.staff == staff_num and c.sign in ("G", "F") and c.octave_change == 0
            )
            if counts:
                staff_targets[staff_num] = max(
                    counts,
                    key=lambda target: (counts[target], target == default_target),
                )
            else:
                staff_targets[staff_num] = default_target

        key_alters: dict[str, int] = {}
        active_delta: dict[int, int] = {}
        for measure in part.measures:
            # Process items in chronological order (keys and clefs at the same time precede notes).
            ordered_items = sorted(
                enumerate(measure.items),
                key=lambda pair: (
                    pair[1].start if isinstance(pair[1], m.Note) else getattr(pair[1], "time", 0),
                    0 if isinstance(pair[1], (m.Key, m.Clef)) else 1,
                    pair[0],
                ),
            )
            for _, item in ordered_items:
                if isinstance(item, m.Key):
                    key_alters = _key_signature_alters(item.fifths)
                elif isinstance(item, m.Clef):
                    if item.sign == "C" and item.staff in staff_targets:
                        target_sign, target_line = staff_targets[item.staff]
                        old_base = _clef_bottom_line_diatonic(item.sign, item.line)
                        new_base = _clef_bottom_line_diatonic(target_sign, target_line)
                        if old_base is not None and new_base is not None:
                            active_delta[item.staff] = new_base - old_base - 7 * item.octave_change
                            item.sign = target_sign
                            item.line = target_line
                            item.octave_change = 0
                        else:
                            active_delta[item.staff] = 0
                    else:
                        active_delta[item.staff] = 0
                elif isinstance(item, m.Note) and item.pitch is not None:
                    delta = active_delta.get(item.staff, 0)
                    if delta != 0:
                        _shift_pitch_diatonic(item.pitch, delta, key_alters)
