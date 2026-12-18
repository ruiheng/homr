import numpy as np

from homr.type_definitions import NDArray


def _limit_x(image: NDArray, x: float) -> int:
    return max(0, min(int(image.shape[1] - 1), int(round(x))))


def _limit_y(image: NDArray, y: float) -> int:
    return max(0, min(int(image.shape[0] - 1), int(round(y))))


def crop_image(image: NDArray, x1: float, y1: float, x2: float, y2: float) -> NDArray:
    image, _ignored = crop_image_and_return_new_top(image, x1, y1, x2, y2)
    return image


def crop_image_and_return_new_top(
    image: NDArray, x1: float, y1: float, x2: float, y2: float
) -> tuple[NDArray, NDArray]:
    x_min = min(x1, x2)
    x_max = max(x1, x2)
    y_min = min(y1, y2)
    y_max = max(y1, y2)
    x1_limited = _limit_x(image, x_min)
    y1_limited = _limit_y(image, y_min)
    x2_limited = _limit_x(image, x_max)
    y2_limited = _limit_y(image, y_max)
    new_top_x = np.array([x1_limited, y1_limited])
    return image[y1_limited:y2_limited, x1_limited:x2_limited], new_top_x


def crop_image_padded(
    image: NDArray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    fill: int = 255,
) -> tuple[NDArray, NDArray]:
    """Crop ``[x1:x2, y1:y2]`` preserving exact requested dimensions by white-padding out-of-bounds areas."""
    xi1 = int(round(min(x1, x2)))
    yi1 = int(round(min(y1, y2)))
    xi2 = max(xi1 + 1, int(round(max(x1, x2))))
    yi2 = max(yi1 + 1, int(round(max(y1, y2))))
    out_shape = (yi2 - yi1, xi2 - xi1, *image.shape[2:])
    out = np.full(out_shape, fill, dtype=image.dtype)

    src_x1 = max(0, xi1)
    src_y1 = max(0, yi1)
    src_x2 = min(image.shape[1], xi2)
    src_y2 = min(image.shape[0], yi2)
    if src_x2 > src_x1 and src_y2 > src_y1:
        out[
            src_y1 - yi1 : src_y2 - yi1,
            src_x1 - xi1 : src_x2 - xi1,
        ] = image[src_y1:src_y2, src_x1:src_x2]
    return out, np.array([xi1, yi1])
