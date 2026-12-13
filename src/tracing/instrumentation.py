"""OpenTelemetry instrumentation for LangGraph nodes.

Wraps each TAO node with an OTel span linked to Langfuse for end-to-end
traceability of the Think → Act → Observe cycle.

Environment variables:
    OTEL_EXPORTER_OTLP_ENDPOINT   — OTLP endpoint (e.g., Langfuse OTLP URL)
    OTEL_EXPORTER_OTLP_HEADERS    — OTLP headers (e.g., Langfuse auth)
    OTEL_SERVICE_NAME             — Service name for resource attributes
    OTEL_TRACING_ENABLED          — Set to "true" to enable tracing export
"""

import asyncio
import functools
import hashlib
import os
from collections.abc import Callable
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

_TRACER: trace.Tracer | None = None
_TRACING_ENABLED: bool = False


def _get_resource() -> Resource:
    """Build OpenTelemetry resource with service metadata."""
    return Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME", "wikiAgent"),
            "service.version": "0.1.0",
            "service.instance.id": os.getenv("HOSTNAME", "local"),
            "telemetry.sdk.language": "python",
            "telemetry.sdk.name": "opentelemetry",
            "telemetry.sdk.version": "1.27.0",
        }
    )


def setup_tracing() -> None:
    """Initialize OpenTelemetry tracer provider and OTLP exporter.

    Reads configuration from environment variables:
        - OTEL_TRACING_ENABLED: "true" to enable export (default: false)
        - OTEL_EXPORTER_OTLP_ENDPOINT: OTLP endpoint URL
        - OTEL_EXPORTER_OTLP_HEADERS: OTLP headers (comma-separated key=value)
        - OTEL_SERVICE_NAME: service name for resource attributes

    If tracing is disabled or OTLP endpoint is not configured, spans are
    still created but not exported (no-op exporter).
    """
    global _TRACER, _TRACING_ENABLED

    if _TRACER is not None:
        return  # Already initialized

    tracing_enabled = os.getenv("OTEL_TRACING_ENABLED", "false").lower() in (
        "true",
        "1",
        "yes",
    )
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")

    _TRACING_ENABLED = tracing_enabled and bool(otlp_endpoint)

    provider = TracerProvider(resource=_get_resource())

    if _TRACING_ENABLED:
        exporter = OTLPSpanExporter(
            endpoint=otlp_endpoint,
            headers=_parse_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS", "")),
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _TRACER = trace.get_tracer(__name__, "0.1.0")


def _parse_headers(headers_str: str) -> dict[str, str]:
    """Parse comma-separated key=value headers string into a dict."""
    headers: dict[str, str] = {}
    if not headers_str:
        return headers
    for item in headers_str.split(","):
        item = item.strip()
        if "=" in item:
            key, value = item.split("=", 1)
            headers[key.strip()] = value.strip()
    return headers


def get_tracer() -> trace.Tracer | None:
    """Return the OpenTelemetry tracer, or None if not initialized."""
    return _TRACER


def is_tracing_enabled() -> bool:
    """Return whether tracing export is enabled."""
    return _TRACING_ENABLED


def _hash_question(question: str) -> str:
    """Return a short hash of the question for span attributes (PII-safe)."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def _set_span_attributes(span, node_name: str, state: dict) -> None:
    """Set common attributes on a span from agent state."""
    span.set_attribute("node.name", node_name)
    span.set_attribute("agent.iteration", state.get("iteration", 0))
    span.set_attribute("agent.is_complete", state.get("is_complete", False))

    question = state.get("question", "")
    if question:
        span.set_attribute("question.hash", _hash_question(question))
        span.set_attribute("question.length", len(question))

    eval_score = state.get("eval_score")
    if eval_score is not None:
        span.set_attribute("eval.score", eval_score)

    eval_baseline = state.get("eval_baseline")
    if eval_baseline is not None:
        span.set_attribute("eval.baseline", eval_baseline)

    error = state.get("error")
    if error:
        span.set_attribute("error.message", error)
        span.set_attribute("error", True)

    retry_count = state.get("retry_count", 0)
    if retry_count > 0:
        span.set_attribute("retry.count", retry_count)

    guardrail_blocks = state.get("guardrail_blocks", 0)
    if guardrail_blocks > 0:
        span.set_attribute("guardrail.blocks", guardrail_blocks)


def trace_node(node_name: str) -> Callable:
    """Decorator to wrap a LangGraph node function with an OTel span.

    Creates a span for each node invocation with attributes from the agent
    state. Exceptions are recorded in the span before re-raising.

    Args:
        node_name: Human-readable name for the span (e.g., "think", "act").

    Returns:
        A decorator that wraps the node function.

    Example:
        @trace_node("think")
        async def think_node(state: AgentState) -> AgentState:
            ...
    """

    def decorator(func: Callable) -> Callable:
        if asyncio.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs) -> Any:
                tracer = get_tracer()
                if tracer is None:
                    setup_tracing()

                tracer = get_tracer()
                assert tracer is not None
                state = kwargs.get("state") or (args[0] if args else {})

                with tracer.start_as_current_span(node_name) as span:
                    _set_span_attributes(
                        span, node_name, state if isinstance(state, dict) else {}
                    )
                    try:
                        result = await func(*args, **kwargs)
                        # Update span attributes with result state
                        if isinstance(result, dict):
                            _set_span_attributes(span, node_name, result)
                        span.set_status(trace.StatusCode.OK)
                        return result
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(trace.StatusCode.ERROR, str(exc))
                        raise

            return async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs) -> Any:
                tracer = get_tracer()
                if tracer is None:
                    setup_tracing()

                tracer = get_tracer()
                assert tracer is not None
                state = kwargs.get("state") or (args[0] if args else {})

                with tracer.start_as_current_span(node_name) as span:
                    _set_span_attributes(
                        span, node_name, state if isinstance(state, dict) else {}
                    )
                    try:
                        result = func(*args, **kwargs)
                        if isinstance(result, dict):
                            _set_span_attributes(span, node_name, result)
                        span.set_status(trace.StatusCode.OK)
                        return result
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(trace.StatusCode.ERROR, str(exc))
                        raise

            return sync_wrapper

    return decorator
