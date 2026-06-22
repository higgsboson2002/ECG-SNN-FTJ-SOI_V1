"""Future FTJ-STDP integration point; no measured Version 1 model is included."""


class FTJSTDPNotAvailable(NotImplementedError):
    """Raised when the uncalibrated FTJ placeholder is requested."""


def create_ftj_stdp_model() -> None:
    raise FTJSTDPNotAvailable("Measured FTJ delta-G versus delta-t data is required")

