"""OpenTelemetry instrumentation for LangGraph nodes.

Wraps each TAO node with an OTel span linked to Langfuse for end-to-end
traceability of the Think → Act → Observe cycle.
"""

from functools import wraps
from typing import Callable, Any


def trace_node(node_name: str) -> Callable:
    """Decorator to wrap a LangGraph node function with an OTel span.

    Args:
        node_name: Human-readable name for the span (e.g., "think", "act").

    Returns:
        A decorator that wraps the node function.

    TODO: Create an OpenTelemetry tracer.
    TODO: Start a span with node_name, set attributes (iteration, question hash).
    TODO: On exception, record the error in the span.
    TODO: Export spans to Langfuse via OTLP.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # TODO: with tracer.start_as_current_span(node_name) as span:
            #     span.set_attribute("node.name", node_name)
            #     span.set_attribute("agent.iteration", ...)
            #     try:
            #         result = func(*args, **kwargs)
            #         return result
            #     except Exception as exc:
            #         span.record_exception(exc)
            #         raise
            return func(*args, **kwargs)

        return wrapper

    return decorator
