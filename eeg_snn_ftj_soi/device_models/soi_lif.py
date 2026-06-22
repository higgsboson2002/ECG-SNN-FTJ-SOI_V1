"""Future SOI MOSFET LIF integration point; Version 1 contains no device fit."""


class SOILIFNotAvailable(NotImplementedError):
    """Raised when the uncalibrated SOI placeholder is requested."""


def create_soi_lif_model() -> None:
    raise SOILIFNotAvailable("Measured SOI LIF parameters are required")

