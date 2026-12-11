"""Tests for the wikiRag MCP client wrapper."""

from src.agent.tools import WikiRagMCPClient


def test_client_initialization():
    """The MCP client should initialize with transport config."""
    client = WikiRagMCPClient(transport="stdio", timeout_s=30)
    assert client.transport == "stdio"
    assert client.timeout_s == 30


def test_client_health_check_fails_before_connection():
    """Before connecting, is_healthy should return False (or raise)."""
    client = WikiRagMCPClient(transport="stdio")
    # TODO: Uncomment once is_healthy is implemented:
    # assert client.is_healthy() is False
