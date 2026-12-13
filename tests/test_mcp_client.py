"""Tests for the wikiRag MCP client wrapper."""

import pytest

from src.agent.tools import WikiRagMCPClient


def test_client_initialization():
    """The MCP client should initialize with transport config."""
    client = WikiRagMCPClient(transport="stdio", timeout_s=30)
    assert client.transport == "stdio"
    assert client.timeout_s == 30


@pytest.mark.asyncio
async def test_client_health_check_fails_before_connection():
    """Before connecting, is_healthy should return False."""
    client = WikiRagMCPClient(transport="stdio")
    assert await client.is_healthy() is False
