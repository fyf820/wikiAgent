"""Tracing package: OpenTelemetry span setup exported to Langfuse.

Reuses OpenTelemetry/Langfuse patterns from wikiRag/src/tracing.
"""

from .instrumentation import trace_node

__all__ = ["trace_node"]
