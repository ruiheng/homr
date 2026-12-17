import hashlib
import lzma
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from homr.onnx_providers import (
    coreml_available,
    coreml_mlprogram_providers,
    cuda_available,
    gpu_providers,
    rocm_available,
)
from homr.segmentation.config import (
    segmentation_version,
    segnet_path_onnx,
    segnet_path_onnx_fp16,
)
from homr.simple_logging import eprint
from homr.type_definitions import NDArray


def _segnet_worker_count(use_gpu_inference: bool) -> int:
    """Choose CPU patch worker count within the process thread budget (1 on GPU)."""
    if use_gpu_inference:
        return 1
    raw_override = os.environ.get("HOMR_SEGNET_WORKERS", "").strip()
    if raw_override:
        try:
            return max(1, min(8, int(raw_override)))
        except ValueError:
            pass
    budget = 0
    for key in ("KD_ORT_THREADS", "ORT_INTRA_OP_NUM_THREADS", "OMP_NUM_THREADS"):
        val = os.environ.get(key, "").strip()
        if val:
            try:
                parsed = int(val)
                if parsed > 0:
                    budget = parsed
                    break
            except ValueError:
                pass
    if budget <= 0:
        budget = os.cpu_count() or 1
    return max(1, min(8, budget))


class Segnet:
    def __init__(self, use_gpu_inference: bool, intra_op_threads: int | None = None) -> None:
        self.use_gpu = False
        if use_gpu_inference and (cuda_available() or rocm_available()):
            try:
                providers, _ = gpu_providers()
                self.model = ort.InferenceSession(segnet_path_onnx_fp16, providers=providers)
                self.fp16 = True
                # Segnet always binds its output on the CPU, so use_gpu only needs to track
                # that a GPU provider is active (used for logging/diagnostics).
                self.use_gpu = True
            except Exception as e:
                eprint(
                    "Error while trying to load model on the GPU. You probably don't have a compatible gpu"  # noqa: E501
                )
                eprint(e)
                self.model = ort.InferenceSession(segnet_path_onnx_fp16)
                self.fp16 = True
        elif use_gpu_inference and coreml_available():
            try:
                # CPUAndGPU skips the (slow, CPU-bound) ANE specialization that
                # "ALL" performs at session creation and on the first inference.
                # Steady-state batches are slightly slower than with "ALL", but
                # a session only lives for one image, so the warmup dominates
                # (measured on an M1: ~1.9 s vs ~2.6 s for a 4-staff page).
                self.model = ort.InferenceSession(
                    segnet_path_onnx_fp16,
                    providers=coreml_mlprogram_providers(
                        segnet_path_onnx_fp16, compute_units="CPUAndGPU"
                    ),
                )
                self.fp16 = True
                self.use_gpu = True
            except Exception as e:
                eprint("Error while trying to load model on CoreML, falling back to the CPU")
                eprint(e)
                if os.path.exists(segnet_path_onnx):
                    self.model = ort.InferenceSession(segnet_path_onnx)
                    self.fp16 = False
                else:
                    self.model = ort.InferenceSession(segnet_path_onnx_fp16)
                    self.fp16 = True
        elif use_gpu_inference:
            # --gpu force without a GPU execution provider: only the fp16 model
            # has been downloaded, run it on the CPU.
            eprint("No GPU execution provider available, running on the CPU instead")
            self.model = ort.InferenceSession(segnet_path_onnx_fp16)
            self.fp16 = True
        elif intra_op_threads is not None and intra_op_threads > 0:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = intra_op_threads
            sess_options.inter_op_num_threads = 1
            self.model = ort.InferenceSession(segnet_path_onnx, sess_options=sess_options)
            self.fp16 = False
        else:
            self.model = ort.InferenceSession(segnet_path_onnx)
            self.fp16 = False

        self._thread_local = threading.local()
        self.device_id = 0

    def _get_io_binding(self) -> ort.IOBinding:
        binding = getattr(self._thread_local, "io_binding", None)
        if binding is None:
            binding = self.model.io_binding()
            self._thread_local.io_binding = binding
        return binding

    def run(self, input_data: NDArray) -> NDArray:
        io_binding = self._get_io_binding()
        if self.fp16:
            io_binding.bind_cpu_input("input", input_data.astype(np.float16, copy=False))
        else:
            io_binding.bind_cpu_input("input", input_data.astype(np.float32, copy=False))

        io_binding.bind_output("output", "cpu")
        self.model.run_with_iobinding(io_binding)
        out = io_binding.get_outputs()[0].numpy()
        return out


class ExtractResult:
    def __init__(
        self,
        filename: Path,
        original: NDArray,
        staff: NDArray,
        symbols: NDArray,
        stems_rests: NDArray,
        notehead: NDArray,
        clefs_keys: NDArray,
    ):
        self.filename = filename
        self.original = original
        self.staff = staff
        self.symbols = symbols
        self.stems_rests = stems_rests
        self.notehead = notehead
        self.clefs_keys = clefs_keys


_segnet_inference: Segnet | None = None
_segnet_inference_key: tuple[bool, int | None] | None = None


def _extract_gray_patch_3ch(gray: NDArray, y: int, x: int, win_size: int) -> NDArray:
    """Build a contiguous `(3, win_size, win_size)` float32 patch directly from 2D grayscale."""
    h, w = gray.shape
    patch2d = np.full((win_size, win_size), 255.0, dtype=np.float32)
    y0 = max(y, 0)
    x0 = max(x, 0)
    y1 = min(y + win_size, h)
    x1 = min(x + win_size, w)
    patch2d[: y1 - y0, : x1 - x0] = gray[y0:y1, x0:x1]
    return np.repeat(patch2d[np.newaxis, :, :], 3, axis=0)


def extract_patch(image: NDArray, y: int, x: int, win_size: int) -> NDArray:
    """
    Returns a full-size (3, win_size, win_size) patch.
    Pads with white pixes if the patch exceeds image boundaries.
    """
    c, h, w = image.shape
    patch = np.full((c, win_size, win_size), 255, dtype=image.dtype)

    y0 = max(y, 0)
    x0 = max(x, 0)
    y1 = min(y + win_size, h)
    x1 = min(x + win_size, w)

    py0 = 0
    px0 = 0
    py1 = py0 + (y1 - y0)
    px1 = px0 + (x1 - x0)

    patch[:, py0:py1, px0:px1] = image[:, y0:y1, x0:x1]
    return patch


def merge_patches(
    patches: list[NDArray], image_shape: tuple[int, int], win_size: int, step_size: int
) -> NDArray:
    reconstructed = np.zeros(image_shape, dtype=np.float32)
    weight = np.zeros(image_shape, dtype=np.float32)

    idx = 0
    for iy in range(0, image_shape[0], step_size):
        y = min(iy, image_shape[0] - win_size)
        y0 = max(y, 0)
        y1 = min(y + win_size, image_shape[0])

        for ix in range(0, image_shape[1], step_size):
            x = min(ix, image_shape[1] - win_size)
            x0 = max(x, 0)
            x1 = min(x + win_size, image_shape[1])

            patch = patches[idx]
            ph = y1 - y0
            pw = x1 - x0

            reconstructed[y0:y1, x0:x1] += patch[:ph, :pw]
            weight[y0:y1, x0:x1] += 1
            idx += 1

    # Avoid division by zero
    weight[weight == 0] = 1
    reconstructed /= weight

    return reconstructed.astype(patches[0].dtype)


def inference(
    image_org: NDArray, use_gpu_inference: bool, batch_size: int, step_size: int, win_size: int
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Inference function for the segementation model.
    Args:
        image_org(NDArray): Array of the input image
        batch_size(int): Mainly for speeding up GPU performance. Minimal impact on CPU speed.
        step_size(int): How far the window moves between to input images.
        win_size(int): Debug only.

    Returns:
        ExtractResult class.
    """
    eprint("Starting Inference.")
    t0 = perf_counter()
    if step_size < 0:
        step_size = win_size // 2

    workers = _segnet_worker_count(use_gpu_inference)
    intra_threads = 1 if (not use_gpu_inference and workers > 1) else None
    key = (use_gpu_inference, intra_threads)
    global _segnet_inference, _segnet_inference_key  # noqa: PLW0603
    if _segnet_inference is None or _segnet_inference_key != key:
        _segnet_inference = Segnet(use_gpu_inference, intra_op_threads=intra_threads)
        _segnet_inference_key = key

    is_gray = image_org.ndim == 2
    if is_gray:
        h, w = int(image_org.shape[0]), int(image_org.shape[1])
        image_chw: NDArray | None = None
    else:
        image_chw = np.transpose(image_org, (2, 0, 1)).astype(np.float32)
        _, h, w = image_chw.shape

    coords: list[tuple[int, int]] = []
    for y_loop in range(0, max(h, win_size), step_size):
        y = min(y_loop, h - win_size)
        for x_loop in range(0, max(w, win_size), step_size):
            x = min(x_loop, w - win_size)
            coords.append((y, x))

    def _get_patch(coord: tuple[int, int]) -> NDArray:
        y, x = coord
        if is_gray:
            return _extract_gray_patch_3ch(image_org, y, x, win_size)
        assert image_chw is not None  # noqa: S101
        return extract_patch(image_chw, y, x, win_size)

    segnet_model = _segnet_inference
    data: list[NDArray] = []
    if not use_gpu_inference and workers > 1 and len(coords) > 1:
        # Parallel single-patch CPU inference avoids L2/L3 thrashing and intra-op barriers.
        def _infer_single(coord: tuple[int, int]) -> NDArray:
            patch = _get_patch(coord)[np.newaxis, :, :, :]
            out = segnet_model.run(patch)[0]
            return np.argmax(out, axis=0).astype(np.uint8)

        with ThreadPoolExecutor(max_workers=min(workers, len(coords))) as executor:
            data = list(executor.map(_infer_single, coords))
        eprint(
            f"Segnet Inference time: {perf_counter() - t0}; "
            f"batch_size 1 (cpu workers={min(workers, len(coords))})"
        )
    else:
        batch: list[NDArray] = []
        for coord in coords:
            batch.append(_get_patch(coord))
            if len(batch) == batch_size:
                batch_out = segnet_model.run(np.stack(batch, axis=0))
                for out in batch_out:
                    data.append(np.argmax(out, axis=0).astype(np.uint8))
                batch.clear()
        if batch:
            batch_out = segnet_model.run(np.stack(batch, axis=0))
            for out in batch_out:
                data.append(np.argmax(out, axis=0).astype(np.uint8))
        eprint(f"Segnet Inference time: {perf_counter() - t0}; batch_size {batch_size}")

    merged = merge_patches(data, (h, w), win_size, step_size)

    stems_rests = (merged == 1).astype(np.uint8)
    notehead = (merged == 2).astype(np.uint8)
    clefs_keys = (merged == 3).astype(np.uint8)
    staff = (merged == 4).astype(np.uint8)
    symbols = (merged == 5).astype(np.uint8)

    return staff, symbols, stems_rests, notehead, clefs_keys


def extract(
    original_image: NDArray,
    img_path_str: str,
    use_cache: bool = False,
    use_gpu_inference: bool = True,
    batch_size: int = 8,
    step_size: int = -1,
    win_size: int = 320,
) -> ExtractResult:
    img_path = Path(img_path_str)
    f_name = os.path.splitext(img_path.name)[0]
    npy_path = img_path.parent / f"{f_name}.npy"
    loaded_from_cache = False
    if npy_path.exists() and use_cache:
        eprint("Found a cache")
        file_hash = hashlib.sha256(original_image).hexdigest()  # type: ignore
        try:
            with lzma.open(npy_path, "rb") as f:
                staff = np.load(f)
                notehead = np.load(f)
                symbols = np.load(f)
                stems_rests = np.load(f)
                clefs_keys = np.load(f)
                cached_file_hash = f.readline().decode().strip()
                model_name = f.readline().decode().strip()
        except (EOFError, lzma.LZMAError, ValueError):
            # E.g. written by an interrupted run
            cached_file_hash = model_name = ""
        if cached_file_hash == "" or model_name == "":
            eprint("Cache is missing meta information, skipping cache")
        elif file_hash != cached_file_hash:
            eprint("File hash mismatch, skipping cache")
        elif model_name != segmentation_version:
            eprint("Models have been updated, skipping cache")
        else:
            loaded_from_cache = True
            eprint("Loading from cache")

    if not loaded_from_cache:
        staff, symbols, stems_rests, notehead, clefs_keys = inference(
            original_image,
            use_gpu_inference=use_gpu_inference,
            batch_size=batch_size,
            step_size=step_size,
            win_size=win_size,
        )
        if use_cache:
            eprint("Saving cache")
            file_hash = hashlib.sha256(original_image).hexdigest()  # type: ignore
            with lzma.open(npy_path, "wb") as f:
                np.save(f, staff)
                np.save(f, notehead)
                np.save(f, symbols)
                np.save(f, stems_rests)
                np.save(f, clefs_keys)
                f.write((file_hash + "\n").encode())
                f.write((segmentation_version + "\n").encode())

    if original_image.shape[0] != staff.shape[0] or original_image.shape[1] != staff.shape[1]:
        original_image = cv2.resize(original_image, (staff.shape[1], staff.shape[0]))

    return ExtractResult(
        img_path, original_image, staff, symbols, stems_rests, notehead, clefs_keys
    )
