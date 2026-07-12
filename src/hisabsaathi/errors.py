"""Domain errors for the HisabSaathi compilation pipeline."""


class HisabSaathiError(Exception):
    """Base class for errors callers may handle explicitly."""


class GemmaUnavailableError(HisabSaathiError):
    """Raised when the required Gemma inference engine cannot run."""


class GemmaInferenceError(HisabSaathiError):
    """Raised when Gemma fails while generating a stage result."""


class StrictJSONError(HisabSaathiError):
    """Raised when a model response is not one unambiguous JSON object."""


class SchemaValidationError(HisabSaathiError):
    """Raised when JSON does not match the extraction or action schema."""


class GroundingError(HisabSaathiError):
    """Raised when an extracted statement is not grounded in the input note."""


class NumericInventionError(HisabSaathiError):
    """Raised when an action card contains an unsupported numeric claim."""
