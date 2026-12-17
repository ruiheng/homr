import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort

from homr.onnx_providers import gpu_providers
from homr.simple_logging import eprint
from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol, empty, is_barline_or_repeat, nonote
from homr.type_definitions import NDArray

_DEGENERATE_MIN_TAIL = 36
_DEGENERATE_MAX_PERIOD = 4


@dataclass(frozen=True)
class RhythmCandidate:
    """One top-k rhythm hypothesis emitted by the decoder at a single step."""

    token_id: int
    rhythm: str
    prob: float


@dataclass(frozen=True)
class DecodeTraceStep:
    """Per-step confidence metadata recorded during a traced greedy decode."""

    step: int
    rhythm: str
    position: str
    margin: float
    alternatives: tuple[RhythmCandidate, ...]


@dataclass
class DecoderSnapshot:
    """Reusable KV-cache state immediately before executing `step`.

    When `cross_kv_omitted` is True, cross-attention slots (`(i & 3) >= 2`) are
    stored as `None` to avoid retaining 40+ MB per staff during pass 1, and are
    rehydrated on demand from a single step-0 cross-KV pass if KV branching runs.
    """

    step: int
    cache: list[NDArray | None]
    prefix_symbols: list[EncodedSymbol]
    last_tokens: tuple[int, int, int, int, int]
    cross_kv_omitted: bool = False


def _is_cross_kv_index(idx: int) -> bool:
    return (idx & 3) >= 2


def _top_k_probs(logits: NDArray, k: int = 3) -> list[tuple[int, float]]:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exp = np.exp(shifted)
    probs = exp / float(np.sum(exp))
    n = len(probs)
    if k >= n:
        top_indices = np.argsort(probs)[::-1]
    else:
        part = np.argpartition(probs, n - k)[n - k :]
        top_indices = part[np.argsort(probs[part])[::-1]]
    return [(int(idx), float(probs[int(idx)])) for idx in top_indices]


def _trim_degenerate_tail(
    symbols: list[EncodedSymbol],
    min_tail: int = _DEGENERATE_MIN_TAIL,
    max_period: int = _DEGENERATE_MAX_PERIOD,
) -> list[EncodedSymbol] | None:
    """Detect a stalled autoregressive repetition loop (period 1..max_period) with no barlines.

    Returns the symbol list trimmed to a single cycle of the repeated tail when a
    degenerate loop is detected, or None otherwise.
    """
    n = len(symbols)
    if n < min_tail:
        return None
    tail = symbols[n - min_tail :]
    if any(is_barline_or_repeat(s) for s in tail):
        return None
    keys = [(s.rhythm, s.pitch, s.lift, s.position) for s in tail]
    for period in range(1, max_period + 1):
        if all(keys[i] == keys[i - period] for i in range(period, min_tail)):
            cycle = keys[-period:]
            # Walk back from the end of symbols to find where this periodic run started
            pos = n
            while pos >= period:
                if any(is_barline_or_repeat(s) for s in symbols[pos - period : pos]):
                    break
                cur = [(s.rhythm, s.pitch, s.lift, s.position) for s in symbols[pos - period : pos]]
                if cur != cycle:
                    break
                pos -= period
            return symbols[: pos + period]
    return None


class ScoreDecoder:
    def __init__(
        self,
        transformer: ort.InferenceSession,
        fp16: bool,
        use_gpu: bool,
        config: Config,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.config = config
        self.net = transformer
        self._thread_local = threading.local()
        self.max_seq_len = config.max_seq_len
        self.eos_token = config.eos_token

        self.inv_rhythm_vocab = {v: k for k, v in config.rhythm_vocab.items()}
        self.inv_pitch_vocab = {v: k for k, v in config.pitch_vocab.items()}
        self.inv_lift_vocab = {v: k for k, v in config.lift_vocab.items()}
        self.inv_articulation_vocab = {v: k for k, v in config.articulation_vocab.items()}
        self.inv_slur_vocab = {v: k for k, v in config.slur_vocab.items()}
        self.inv_position_vocab = {v: k for k, v in config.position_vocab.items()}
        self.pitch_nonote_id = config.pitch_vocab[nonote]
        self.pitch_empty_id = config.pitch_vocab[empty]
        self.lift_nonote_id = config.lift_vocab[nonote]
        self.lift_empty_id = config.lift_vocab[empty]
        self.art_nonote_id = config.articulation_vocab[nonote]
        self.art_empty_id = config.articulation_vocab[empty]
        self.slur_nonote_id = config.slur_vocab[nonote]
        self.slur_empty_id = config.slur_vocab[empty]
        self.pos_nonote_id = config.position_vocab[nonote]

        self.fp16 = fp16
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu else "cpu"
        self.device_id = 0
        self.output_names = [
            "out_rhythms",
            "out_pitchs",
            "out_lifts",
            "out_positions",
            "out_articulations",
            "out_slurs",
            "attention",
        ]

    def _get_io_binding(self) -> ort.IOBinding:
        binding = getattr(self._thread_local, "io_binding", None)
        if binding is None:
            binding = self.net.io_binding()
            self._thread_local.io_binding = binding
        return binding

    def generate(
        self,
        start_tokens: NDArray,
        nonote_tokens: NDArray,
        **kwargs: Any,
    ) -> list[EncodedSymbol]:
        num_dims = len(start_tokens.shape)

        if num_dims == 1:
            start_tokens = start_tokens[None, :]
        if len(nonote_tokens.shape) == 1:
            nonote_tokens = nonote_tokens[None, :]

        cache_init, kv_input_names, kv_output_names = self.init_cache()
        cache: list[Any] = list(cache_init)
        output_names = self.output_names + kv_output_names
        context = kwargs["context"]
        context_empty = context[:, :0]

        nonote_id = int(nonote_tokens[0, -1])
        last_tokens: tuple[int, int, int, int, int] = (
            int(start_tokens[0, -1]),
            nonote_id,
            nonote_id,
            nonote_id,
            nonote_id,
        )
        symbols: list[EncodedSymbol] = []

        for step in range(self.max_seq_len):
            ctx = context if step == 0 else context_empty
            cache, r_log, p_log, l_log, pos_log, a_log, s_log, attn = self._run_step(
                step, last_tokens, ctx, cache, kv_input_names, output_names
            )

            r_next = int(np.argmax(r_log))
            if r_next == self.eos_token:
                break

            symbol, last_tokens = self._decode_step_symbol(
                r_next, p_log, l_log, pos_log, a_log, s_log, attn
            )
            symbols.append(symbol)
            trimmed = _trim_degenerate_tail(symbols)
            if trimmed is not None:
                eprint(
                    f"Stopping degenerate decoder repetition loop at step {step + 1} "
                    f"(trimmed {len(symbols) - len(trimmed)} repeated symbols)"
                )
                return trimmed

        return symbols

    def _run_step(
        self,
        step: int,
        last_tokens: tuple[int, int, int, int, int],
        context_step: NDArray,
        cache: list[Any],
        kv_input_names: list[str],
        output_names: list[str],
    ) -> tuple[list[Any], NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
        binding = self._get_io_binding()
        r_id, p_id, l_id, a_id, s_id = last_tokens
        binding.bind_cpu_input("rhythms", np.array([[r_id]], dtype=np.int64))
        binding.bind_cpu_input("pitchs", np.array([[p_id]], dtype=np.int64))
        binding.bind_cpu_input("lifts", np.array([[l_id]], dtype=np.int64))
        binding.bind_cpu_input("articulations", np.array([[a_id]], dtype=np.int64))
        binding.bind_cpu_input("slurs", np.array([[s_id]], dtype=np.int64))
        binding.bind_cpu_input("context", context_step)
        binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
        for name, cache_val in zip(kv_input_names, cache, strict=True):
            binding.bind_ortvalue_input(name, cache_val)
        for name in output_names:
            binding.bind_output(name, self.device, self.device_id)
        self.net.run_with_iobinding(iobinding=binding)
        outputs = binding.get_outputs()
        return (
            outputs[7:],
            outputs[0].numpy()[0, -1, :],
            outputs[1].numpy()[0, -1, :],
            outputs[2].numpy()[0, -1, :],
            outputs[3].numpy()[0, -1, :],
            outputs[4].numpy()[0, -1, :],
            outputs[5].numpy()[0, -1, :],
            outputs[6].numpy(),
        )

    def _decode_step_symbol(
        self,
        r_id: int,
        p_log: NDArray,
        l_log: NDArray,
        pos_log: NDArray,
        a_log: NDArray,
        s_log: NDArray,
        attn: NDArray,
        *,
        align_aux_to_rhythm: bool = False,
    ) -> tuple[EncodedSymbol, tuple[int, int, int, int, int]]:
        """Build an `EncodedSymbol` and autoregressive token tuple for `r_id`.

        When `align_aux_to_rhythm` is True (a non-top-1 or forced rhythm branch),
        coerce auxiliary heads to match the target token's training contract so
        cross-kind transitions (`note_* -> rest_*`, `note_*/rest_* -> chord`) never
        emit phantom pitched rests or out-of-distribution KV-cache states.
        """
        r_tok = self.inv_rhythm_vocab[r_id]
        if align_aux_to_rhythm and r_tok == "chord":
            p_next = self.pitch_nonote_id
            l_next = self.lift_nonote_id
            a_next = self.art_nonote_id
            s_next = self.slur_nonote_id
            pos_next = self.pos_nonote_id
        elif align_aux_to_rhythm and r_tok.startswith("rest"):
            p_next = self.pitch_empty_id
            l_next = self.lift_empty_id
            a_next = self.art_empty_id
            s_next = self.slur_empty_id
            pos_next = int(np.argmax(pos_log))
        else:
            p_next = int(np.argmax(p_log))
            l_next = int(np.argmax(l_log))
            a_next = int(np.argmax(a_log))
            s_next = int(np.argmax(s_log))
            pos_next = int(np.argmax(pos_log))
        attn_coords: Any = attn
        sym = EncodedSymbol(
            rhythm=r_tok,
            pitch=self.inv_pitch_vocab[p_next],
            lift=self.inv_lift_vocab[l_next],
            articulation=self.inv_articulation_vocab[a_next],
            slur=self.inv_slur_vocab[s_next],
            position=self.inv_position_vocab[pos_next],
            coordinates=attn_coords,
        )
        return sym, (r_id, p_next, l_next, a_next, s_next)

    def compute_cross_kv(self, context: NDArray) -> list[NDArray | None]:
        """Compute constant cross-attention K/V tensors once via step 0."""
        cache_init, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        cache, *_ = self._run_step(
            0, (1, 0, 0, 0, 0), context, list(cache_init), kv_input_names, output_names
        )
        return [
            c.numpy().copy() if _is_cross_kv_index(i) else None for i, c in enumerate(cache)
        ]

    def _materialize_snapshot_cache(
        self,
        snapshot: DecoderSnapshot,
        context: NDArray,
        cross_kv: list[NDArray | None] | None = None,
    ) -> list[Any]:
        resolved_cross = cross_kv
        if snapshot.cross_kv_omitted and resolved_cross is None:
            resolved_cross = self.compute_cross_kv(context)
        out: list[Any] = []
        for idx, arr in enumerate(snapshot.cache):
            src = arr
            if src is None:
                if resolved_cross is None or idx >= len(resolved_cross) or resolved_cross[idx] is None:
                    raise ValueError(f"Missing cross-attention KV tensor at cache slot {idx}")
                src = resolved_cross[idx]
            out.append(ort.OrtValue.ortvalue_from_numpy(src, self.device, self.device_id))
        return out

    def generate_with_trace(
        self,
        context: NDArray,
        *,
        snapshot_margin_threshold: float = 0.75,
        min_alt_prob: float = 0.06,
        max_snapshots: int = 16,
        eligible_token_fn: Callable[[str], bool] | None = None,
        eligible_pair_fn: Callable[[str, str], bool] | None = None,
        bar_start_snapshots: dict[int, DecoderSnapshot] | None = None,
        omit_cross_kv: bool = False,
    ) -> tuple[list[EncodedSymbol], list[DecodeTraceStep], dict[int, DecoderSnapshot]]:
        """Greedy decode recording per-step rhythm confidence and bounded KV snapshots."""
        cache_init, kv_input_names, kv_output_names = self.init_cache()
        cache: list[Any] = list(cache_init)
        output_names = self.output_names + kv_output_names
        context_empty = context[:, :0]

        symbols: list[EncodedSymbol] = []
        trace: list[DecodeTraceStep] = []
        snapshots: dict[int, DecoderSnapshot] = {}
        snap_margins: dict[int, float] = {}
        last_tokens: tuple[int, int, int, int, int] = (1, 0, 0, 0, 0)
        # Cross-attention K/V is constant after step 0; capture at most once per staff
        # (or omit completely when `omit_cross_kv=True` to keep pass-1 RAM tiny).
        shared_cross_kv: dict[int, NDArray] | None = None

        def _capture_cache(step_idx: int, pre_cache: list[Any]) -> tuple[list[NDArray | None], bool]:
            if step_idx == 0:
                return [c.numpy().copy() for c in pre_cache], False
            if omit_cross_kv:
                return [
                    None if _is_cross_kv_index(i) else c.numpy().copy()
                    for i, c in enumerate(pre_cache)
                ], True
            nonlocal shared_cross_kv
            if shared_cross_kv is None:
                shared_cross_kv = {
                    i: c.numpy().copy()
                    for i, c in enumerate(pre_cache)
                    if _is_cross_kv_index(i)
                }
            return [
                shared_cross_kv[i] if _is_cross_kv_index(i) else c.numpy().copy()
                for i, c in enumerate(pre_cache)
            ], False

        for step in range(self.max_seq_len):
            # Capture pre-step cache only if this step could be a snapshot candidate;
            # because we don't know margin until after the step runs, keep a cheap
            # reference to the current OrtValue list until the step completes.
            pre_cache: list[Any] = cache
            pre_tokens = last_tokens
            if bar_start_snapshots is not None and (
                step == 0 or (symbols and is_barline_or_repeat(symbols[-1]))
            ):
                snap_cache, omitted = _capture_cache(step, pre_cache)
                bar_start_snapshots[step] = DecoderSnapshot(
                    step=step,
                    cache=snap_cache,
                    prefix_symbols=list(symbols),
                    last_tokens=pre_tokens,
                    cross_kv_omitted=omitted,
                )
            ctx = context if step == 0 else context_empty
            cache, r_log, p_log, l_log, pos_log, a_log, s_log, attn = self._run_step(
                step, last_tokens, ctx, cache, kv_input_names, output_names
            )

            top3 = _top_k_probs(r_log, k=3)
            r_next = top3[0][0]
            if r_next == self.eos_token:
                break

            top1_tok = self.inv_rhythm_vocab[r_next]
            _, top2_prob = top3[1] if len(top3) > 1 else (r_next, 0.0)
            margin = top3[0][1] - top2_prob
            alts = tuple(
                RhythmCandidate(token_id=tid, rhythm=self.inv_rhythm_vocab[tid], prob=prob)
                for tid, prob in top3[1:]
                if tid != self.eos_token and prob >= min_alt_prob
            )

            def _pair_ok(src_tok: str, dst_tok: str) -> bool:
                if eligible_pair_fn is not None:
                    return eligible_pair_fn(src_tok, dst_tok)
                if eligible_token_fn is not None:
                    return eligible_token_fn(src_tok) and eligible_token_fn(dst_tok)
                return True

            if (
                max_snapshots > 0
                and margin < snapshot_margin_threshold
                and alts
                and any(_pair_ok(top1_tok, alt.rhythm) for alt in alts)
            ):
                should_save = len(snapshots) < max_snapshots
                evict_step: int | None = None
                if not should_save and snap_margins:
                    worst_step = max(snap_margins, key=snap_margins.__getitem__)
                    if margin < snap_margins[worst_step]:
                        should_save = True
                        evict_step = worst_step
                if should_save:
                    if evict_step is not None:
                        del snapshots[evict_step]
                        del snap_margins[evict_step]
                    snap_cache, omitted = _capture_cache(step, pre_cache)
                    snapshots[step] = DecoderSnapshot(
                        step=step,
                        cache=snap_cache,
                        prefix_symbols=list(symbols),
                        last_tokens=pre_tokens,
                        cross_kv_omitted=omitted,
                    )
                    snap_margins[step] = margin

            sym, next_tokens = self._decode_step_symbol(
                r_next, p_log, l_log, pos_log, a_log, s_log, attn
            )
            symbols.append(sym)
            trace.append(
                DecodeTraceStep(
                    step=step,
                    rhythm=top1_tok,
                    position=sym.position,
                    margin=margin,
                    alternatives=alts,
                )
            )
            trimmed = _trim_degenerate_tail(symbols)
            if trimmed is not None:
                return trimmed, trace[: len(trimmed)], snapshots
            last_tokens = next_tokens

        return symbols, trace, snapshots

    def branch_from_snapshot(
        self,
        snapshot: DecoderSnapshot,
        forced_rhythm_id: int,
        *,
        context: NDArray,
        stop_after_barlines: int | None = None,
        cross_kv: list[NDArray | None] | None = None,
    ) -> list[EncodedSymbol]:
        """Resume greedy decoding from `snapshot`, forcing `forced_rhythm_id` at `snapshot.step`."""
        _, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context_empty = context[:, :0]
        cache: list[Any] = self._materialize_snapshot_cache(snapshot, context, cross_kv)
        symbols = list(snapshot.prefix_symbols)
        last_tokens = snapshot.last_tokens
        emitted_barlines = 0

        for step in range(snapshot.step, self.max_seq_len):
            ctx = context if step == 0 else context_empty
            cache, r_log, p_log, l_log, pos_log, a_log, s_log, attn = self._run_step(
                step, last_tokens, ctx, cache, kv_input_names, output_names
            )
            is_forced = step == snapshot.step
            r_next = forced_rhythm_id if is_forced else int(np.argmax(r_log))
            if r_next == self.eos_token:
                break

            sym, next_tokens = self._decode_step_symbol(
                r_next,
                p_log,
                l_log,
                pos_log,
                a_log,
                s_log,
                attn,
                align_aux_to_rhythm=is_forced,
            )
            symbols.append(sym)
            trimmed = _trim_degenerate_tail(symbols)
            if trimmed is not None:
                return trimmed
            if stop_after_barlines is not None and is_barline_or_repeat(sym):
                emitted_barlines += 1
                if emitted_barlines >= stop_after_barlines:
                    break
            last_tokens = next_tokens

        return symbols

    def beam_search_bar(
        self,
        snapshot: DecoderSnapshot,
        *,
        context: NDArray,
        beam_width: int = 4,
        max_steps: int = 56,
        max_completed: int = 6,
        branch_margin_threshold: float = 0.70,
        min_alt_prob: float = 0.08,
        max_alts_per_step: int = 2,
        eligible_token_fn: Callable[[str], bool] | None = None,
        eligible_pair_fn: Callable[[str, str], bool] | None = None,
        expected_barline_x: float | None = None,
        barline_x_tol: float = 40.0,
        cross_kv: list[NDArray | None] | None = None,
    ) -> list[tuple[float, list[EncodedSymbol]]]:
        """Constrained beam search for one musical bar starting at `snapshot`.

        Expands only low-confidence rhythmic tokens (passing `eligible_token_fn`),
        stops each hypothesis at its closing barline (enforcing `expected_barline_x`
        alignment when present), and returns completed bar slices sorted by
        length-normalized rhythm log-probability descending.
        """
        if beam_width <= 0 or max_steps <= 0:
            return []
        _, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context_empty = context[:, :0]
        init_cache: list[Any] = self._materialize_snapshot_cache(snapshot, context, cross_kv)
        # Beam state: (cum_log_prob, last_tokens, cache, bar_symbols)
        active: list[
            tuple[float, tuple[int, int, int, int, int], list[Any], list[EncodedSymbol]]
        ] = [(0.0, snapshot.last_tokens, init_cache, [])]
        completed: list[tuple[float, list[EncodedSymbol]]] = []
        end_step = min(self.max_seq_len, snapshot.step + max_steps)

        for step in range(snapshot.step, end_step):
            if not active or len(completed) >= max_completed:
                break
            ctx = context if step == 0 else context_empty
            next_active: list[
                tuple[float, tuple[int, int, int, int, int], list[Any], list[EncodedSymbol]]
            ] = []

            for cum_lp, last_tokens, cache, bar_syms in active:
                next_cache, r_log, p_log, l_log, pos_log, a_log, s_log, attn = self._run_step(
                    step,
                    last_tokens,
                    ctx,
                    cache,
                    kv_input_names,
                    output_names,
                )
                top_k = _top_k_probs(r_log, k=1 + max_alts_per_step)
                top1_id, top1_prob = top_k[0]
                top2_prob = top_k[1][1] if len(top_k) > 1 else 0.0
                margin = top1_prob - top2_prob

                candidates: list[tuple[int, float]] = [(top1_id, top1_prob)]
                if top1_id != self.eos_token and margin < branch_margin_threshold:
                    top1_tok = self.inv_rhythm_vocab[top1_id]
                    for alt_id, alt_prob in top_k[1:]:
                        if alt_id == self.eos_token or alt_prob < min_alt_prob:
                            continue
                        alt_tok = self.inv_rhythm_vocab[alt_id]
                        if eligible_pair_fn is not None:
                            if not eligible_pair_fn(top1_tok, alt_tok):
                                continue
                        elif eligible_token_fn is not None:
                            if not (eligible_token_fn(top1_tok) and eligible_token_fn(alt_tok)):
                                continue
                        candidates.append((alt_id, alt_prob))

                for r_next, r_prob in candidates:
                    step_lp = cum_lp + math.log(max(r_prob, 1e-12))
                    if r_next == self.eos_token:
                        if expected_barline_x is None and bar_syms:
                            completed.append((step_lp / len(bar_syms), list(bar_syms)))
                        continue

                    sym, next_tokens = self._decode_step_symbol(
                        r_next,
                        p_log,
                        l_log,
                        pos_log,
                        a_log,
                        s_log,
                        attn,
                        align_aux_to_rhythm=(r_next != top1_id),
                    )
                    new_bar_syms = [*bar_syms, sym]
                    if is_barline_or_repeat(sym):
                        # Closing barline when the bar already contains at least one note/rest;
                        # leading barlines/repeatStart before the first note keep expanding (<=2).
                        if any(
                            s.rhythm.startswith(("note", "rest", "measureRest"))
                            for s in new_bar_syms
                        ):
                            x_ok = True
                            if expected_barline_x is not None and sym.coordinates is not None:
                                coords = np.asarray(sym.coordinates, dtype=np.float64).reshape(-1)
                                if len(coords) >= 1 and not np.isnan(coords[0]):
                                    if abs(float(coords[0]) - expected_barline_x) > barline_x_tol:
                                        x_ok = False
                            if x_ok:
                                completed.append((step_lp / len(new_bar_syms), new_bar_syms))
                            continue
                        if sum(1 for s in new_bar_syms if is_barline_or_repeat(s)) > 2:
                            continue

                    next_active.append((
                        step_lp,
                        next_tokens,
                        next_cache,
                        new_bar_syms,
                    ))

            next_active.sort(key=lambda item: item[0], reverse=True)
            active = next_active[:beam_width]

        completed.sort(key=lambda item: item[0], reverse=True)
        return completed[:max_completed]

    def init_cache(self, cache_len: int = 0) -> tuple[list[NDArray], list[str], list[str]]:
        cache = []
        input_names = []
        output_names = []
        heads = self.config.decoder_heads
        head_dim = self.config.decoder_dim // heads
        for i in range(self.config.decoder_depth * 4):
            if self.fp16:  # the cache needs to be fp16 as well
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float16),
                        self.device,
                        self.device_id,
                    )
                )
            else:
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float32),
                        self.device,
                        self.device_id,
                    )
                )
            input_names.append(f"cache_in{i}")
            output_names.append(f"cache_out{i}")
        return cache, input_names, output_names


def detokenize(tokens: NDArray, vocab: dict[int, str]) -> list[str]:
    toks = [vocab[tok.item()] for tok in tokens]
    toks = [t for t in toks if t not in ("[BOS]", "[EOS]", "[PAD]")]
    return toks


def get_decoder(config: Config) -> ScoreDecoder:
    """
    Returns Tromr's Decoder
    """
    use_gpu = False
    if config.use_gpu_inference:
        try:
            providers, device = gpu_providers()
            onnx_transformer = ort.InferenceSession(
                config.filepaths.decoder_path_fp16, providers=providers
            )
            fp16 = True
            # Sometimes Ort falls automatically back to the CPU EP
            # if so we get an error due to the device selection in init_cache().
            # CoreML binds IO on the CPU (device == "cpu") even when the GPU/ANE runs the
            # compute, so we only flip use_gpu on when CUDA/ROCm device memory is in play.
            active = onnx_transformer.get_providers()
            if device == "cuda":
                for active_provider in active:
                    if active_provider in {"CUDAExecutionProvider", "ROCMExecutionProvider"}:
                        use_gpu = True
                        break
                if not use_gpu:
                    eprint(
                        "Onnxruntime is not using GPU and therefore falling back to CPU. "
                        "This is slow."
                    )

        except Exception as ex:
            eprint(ex)
            eprint("Going on without GPU support")
            onnx_transformer = ort.InferenceSession(config.filepaths.decoder_path_fp16)
            fp16 = True

    else:
        onnx_transformer = ort.InferenceSession(config.filepaths.decoder_path)
        fp16 = False

    return ScoreDecoder(onnx_transformer, fp16, use_gpu, config=config)
