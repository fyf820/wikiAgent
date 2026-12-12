"""Tracing package: OpenTelemetry span setup exported to Langfuse.

Reuses OpenTelemetry/Langfuse patterns from wikiRag/src/tracing.
"""

from .instrumentation import (
    get_tracer,
    is_tracing_enabled,
    setup_tracing,
    trace_node,
)

__all__ = [
    "setup_tracing",
    "trace_node",
    "get_tracer",
    "is_tracing_enabled",
]
