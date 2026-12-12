"""Tests for OpenTelemetry tracing instrumentation."""

import asyncio
import sys

sys.path.insert(0, "src")

import pytest

from src.tracing import (
    get_tracer,
    is_tracing_enabled,
    setup_tracing,
    trace_node,
)


def test_setup_tracing_returns_none():
    """setup_tracing should initialize without error."""
    setup_tracing()
    assert get_tracer() is not None


def test_is_tracing_enabled_default_false():
    """Tracing should be disabled by default without OTLP endpoint."""
    setup_tracing()
    assert is_tracing_enabled() is False


def test_trace_node_sync_decorator():
    """trace_node decorator works on sync functions."""
    setup_tracing()

    @trace_node("sync_test")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5


def test_trace_node_async_decorator():
    """trace_node decorator works on async functions."""
    setup_tracing()

    @trace_node("async_test")
    async def multiply(a: int, b: int) -> int:
        return a * b

    result = asyncio.run(multiply(3, 4))
    assert result == 12


def test_trace_node_records_exception():
    """Exceptions are recorded in the span."""
    setup_tracing()

    @trace_node("failing_node")
    async def will_fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(will_fail())


def test_trace_node_preserves_function_metadata():
    """The decorated function retains its name and docstring."""
    setup_tracing()

    @trace_node("named_node")
    def my_documented_function():
        """This is my docstring."""
        return 42

    assert my_documented_function.__name__ == "my_documented_function"
    assert my_documented_function.__doc__ == "This is my docstring."
    assert my_documented_function() == 42


def test_setup_tracing_idempotent():
    """Calling setup_tracing multiple times should not error."""
    setup_tracing()
    tracer1 = get_tracer()
    setup_tracing()
    tracer2 = get_tracer()
    assert tracer1 is not None
    assert tracer2 is not None
