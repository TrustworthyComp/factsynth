"""Typed failures used by the resumable ANCHOR pipeline."""


class AnchorError(RuntimeError):
    """Base class for expected pipeline failures."""


class ConfigurationError(AnchorError):
    """The runtime configuration is invalid or incomplete."""


class DatasetContractError(AnchorError):
    """A dataset violates the declared preprocessing contract."""


class StructuredOutputError(AnchorError):
    """An LLM response cannot be validated against its schema."""


class T2VRequestError(AnchorError):
    """A T2V provider request failed definitively."""


class T2VSubmissionRejected(T2VRequestError):
    """The provider definitively rejected a submission before creating a task."""


class AmbiguousSubmissionError(T2VRequestError):
    """A POST may have succeeded, so automatic resubmission is unsafe."""


class T2VTaskFailed(T2VRequestError):
    """The T2V provider reached a terminal failure state."""


class T2VPollTimeout(T2VRequestError):
    """The provider task stayed nonterminal beyond this run's wait budget."""


class MediaValidationError(AnchorError):
    """A generated or assembled video failed media validation."""


class ASRError(AnchorError):
    """Local generated-audio transcription failed."""
