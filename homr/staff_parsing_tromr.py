from homr.model import Staff
from homr.transformer.configs import Config
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol, is_upper_or_has_no_position
from homr.type_definitions import NDArray

inference: Staff2Score | None = None


def get_inference(config: Config) -> Staff2Score:
    global inference  # noqa: PLW0603
    if inference is None:
        inference = Staff2Score(config)
    return inference


def filter_grandstaff_symbols(symbols: list[EncodedSymbol], staff: Staff) -> list[EncodedSymbol]:
    if staff.is_grandstaff:
        return symbols
    return [r for r in symbols if is_upper_or_has_no_position(r.position)]


def parse_staff_tromr(staff: Staff, staff_image: NDArray, config: Config) -> list[EncodedSymbol]:
    return predict_best(staff_image, staff=staff, config=config)


def predict_best(org_image: NDArray, staff: Staff, config: Config) -> list[EncodedSymbol]:
    result = get_inference(config).predict(org_image)
    return filter_grandstaff_symbols(result, staff)
