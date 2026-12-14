"""How a stage failed. Permanent failures fail the job at once; transient ones are retried."""

from __future__ import annotations


class PipelineError(Exception):
    transient = False


class PermanentError(PipelineError):
    transient = False


class TransientError(PipelineError):
    transient = True


class Cancelled(Exception):
    """Raised inside a stage when its cancel token is set (user cancel or shutdown)."""


_OOM_MARKERS = (
    "out of memory",
    "outofmemory",
    "cuda oom",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "insufficient memory",
)


def classify(exc: BaseException) -> PipelineError:
    """GPU out-of-memory failures are transient; any other unexpected error is permanent."""
    if isinstance(exc, PipelineError):
        return exc
    text = f"{type(exc).__name__} {exc}".lower()
    if any(m in text for m in _OOM_MARKERS):
        return TransientError(f"out of memory: {exc}")
    return PermanentError(str(exc) or type(exc).__name__)
