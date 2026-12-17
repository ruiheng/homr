import os
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from PIL import Image

from homr.simple_logging import eprint
from homr.transformer.configs import Config
from homr.transformer.decoder_inference import (
    DecoderSnapshot,
    DecodeTraceStep,
    get_decoder,
)
from homr.transformer.encoder_inference import Encoder
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray


@dataclass
class TracedStaffPrediction:
    """Encoder context + greedy symbols + lightweight self-KV trace from one single pass."""

    symbols: list[EncodedSymbol]
    context: NDArray
    trace: list[DecodeTraceStep]
    snapshots: dict[int, DecoderSnapshot]
    bar_start_snapshots: dict[int, DecoderSnapshot]


class Staff2Score:
    """
    Inference class for Tromr. Use predict() for prediction
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.encoder = Encoder(self.config)
        self.decoder = get_decoder(self.config)

        if not os.path.exists(self.config.filepaths.rhythmtokenizer):
            raise RuntimeError(
                "Failed to find tokenizer config" + self.config.filepaths.rhythmtokenizer
            )  # noqa: E501

    def encode_context(self, image: NDArray) -> NDArray:
        """Encode `image` into decoder context cast to the decoder's expected dtype."""
        x = _transform(image=image)
        context = self.encoder.generate(x)
        context_dtype = np.float16 if self.decoder.fp16 else np.float32
        if context.dtype != context_dtype:
            context = context.astype(context_dtype)
        return context

    def predict_with_context(self, image: NDArray) -> tuple[list[EncodedSymbol], NDArray]:
        """Inference an image (NDArray) using Tromr and return `(symbols, encoder_context)`."""
        t0 = perf_counter()

        # Create special tokens
        start_token = np.array([[1]], dtype=np.int64)
        nonote_token = np.array([[0]], dtype=np.int64)

        # Generate context with encoder. The encoder and decoder may run in
        # different precisions (e.g. the CoreML encoder is fp16 while the
        # decoder stays on the fp32 CPU model), so cast the context to the
        # dtype the decoder expects before handing it over.
        context = self.encode_context(image)

        # Make a prediction using decoder
        out = self.decoder.generate(
            start_token,
            nonote_token,
            seq_len=self.config.max_seq_len,
            eos_token=self.config.eos_token,
            context=context,
        )

        eprint(f"Inference Time Tromr: {perf_counter()-t0}")

        return out, context

    def predict_with_trace_and_context(
        self,
        image: NDArray,
        *,
        snapshot_margin_threshold: float = 0.75,
        min_alt_prob: float = 0.06,
        max_snapshots: int = 16,
        eligible_pair_fn: Callable[[str, str], bool] | None = None,
    ) -> TracedStaffPrediction:
        """Encode + greedy-decode once while recording lightweight self-KV snapshots."""
        t0 = perf_counter()
        context = self.encode_context(image)
        bar_starts: dict[int, DecoderSnapshot] = {}
        syms, trace, snaps = self.decoder.generate_with_trace(
            context,
            snapshot_margin_threshold=snapshot_margin_threshold,
            min_alt_prob=min_alt_prob,
            max_snapshots=max_snapshots,
            eligible_pair_fn=eligible_pair_fn,
            bar_start_snapshots=bar_starts,
            omit_cross_kv=True,
        )
        eprint(f"Inference Time Tromr: {perf_counter()-t0}")
        return TracedStaffPrediction(
            symbols=syms,
            context=context,
            trace=trace,
            snapshots=snaps,
            bar_start_snapshots=bar_starts,
        )

    def predict(self, image: NDArray) -> list[EncodedSymbol]:
        """
        Inference an image (NDArray) using Tromr.
        """
        out, _ = self.predict_with_context(image)
        return out


class ConvertToArray:
    def __init__(self) -> None:
        self.mean = np.array([0.7931]).reshape(1, 1, 1)
        self.std = np.array([0.1738]).reshape(1, 1, 1)

    def normalize(self, array: NDArray) -> NDArray:
        return (array - self.mean) / self.std

    def __call__(self, image: NDArray) -> NDArray:
        arr = np.array(image) / 255
        arr = arr[np.newaxis, np.newaxis, :, :]
        return self.normalize(arr).astype(np.float32)


_transform = ConvertToArray()


def test_transformer_on_image(path_to_img: str) -> None:
    """
    Tests the transformer on an image and prints the results.
    Args:
        path_to_img(str): Path to the image to test
    """

    model = Staff2Score(Config())
    image = Image.open(path_to_img)
    out = model.predict(np.array(image))
    eprint(out)


if __name__ == "__main__":
    import sys

    test_transformer_on_image(sys.argv[1])
