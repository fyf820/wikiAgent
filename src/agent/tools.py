"""FastMCP client wrapper for the wikiRag MCP server.

Phase 1 implementation: transport layer only, no agent logic.

Exposes search_docs, get_doc, and list_collections as callable async methods
with retry/backoff and circuit-breaker behavior for server downtime.
"""

import asyncio
import time
from typing import Any

from fastmcp import Client
from fastmcp.client import StdioTransport, StreamableHttpTransport


class CircuitBreaker:
    """Simple circuit breaker: closed -> open -> half-open -> closed."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._failures = 0
        self._state = "closed"  # closed | open | half_open
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        if (
            self._state == "open"
            and self._opened_at is not None
            and time.monotonic() - self._opened_at >= self.recovery_timeout_s
        ):
            self._state = "half_open"
        return self._state

    def record_success(self) -> None:
        self._failures = 0
        self._state = "closed"
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._state != "open" and self._failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = time.monotonic()

    def allow_request(self) -> bool:
        return self.state != "open"


class WikiRagMCPClient:
    """Client for the wikiRag MCP server (stdio or Streamable HTTP).

    Attributes:
        transport: "stdio" or "streamable_http".
        command: Command to launch the server (stdio mode).
        args: Arguments for the server command (stdio mode).
        url: MCP endpoint URL (streamable_http mode).
        timeout_s: Per-call timeout in seconds.
    """

    def __init__(
        self,
        transport: str = "stdio",
        command: str | None = None,
        args: list[str] | None = None,
        url: str | None = None,
        timeout_s: int = 30,
        max_retries: int = 3,
        base_backoff_s: float = 1.0,
    ) -> None:
        if transport not in ("stdio", "streamable_http"):
            raise ValueError(f"Unsupported transport: {transport}")

        self.transport = transport
        self.command = command
        self.args = args or []
        self.url = url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

        self._client: Client | None = None
        self._circuit = CircuitBreaker()
        self._connected = False

    def _build_client(self) -> Client:
        """Construct a FastMCP Client based on transport mode."""
        if self.transport == "stdio":
            assert self.command is not None, "command required for stdio transport"
            transport: Any = StdioTransport(
                command=self.command,
                args=self.args or [],
            )
        else:
            assert self.url is not None, "url required for streamable_http transport"
            transport = StreamableHttpTransport(url=self.url)
        return Client(transport=transport)

    async def connect(self) -> None:
        """Open the FastMCP connection to wikiRag."""
        if self._connected and self._client is not None:
            return
        self._client = self._build_client()
        await self._client.__aenter__()
        self._connected = True

    async def disconnect(self) -> None:
        """Close the FastMCP connection."""
        if self._client is not None and self._connected:
            await self._client.__aexit__(None, None, None)
            self._connected = False
            self._client = None

    async def __aenter__(self) -> "WikiRagMCPClient":  # noqa: PYI034
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()

    async def _call_with_retry(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Call an MCP tool with retry/backoff and circuit breaker.

        Args:
            tool_name: Name of the wikiRag MCP tool to invoke.
            arguments: Tool arguments dict.

        Returns:
            The tool result content.

        Raises:
            RuntimeError: If the circuit breaker is open or all retries fail.
        """
        if not self._circuit.allow_request():
            raise RuntimeError(f"Circuit breaker is open; refusing call to {tool_name}")

        if self._client is None:
            await self.connect()
        assert self._client is not None

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    self._client.call_tool(tool_name, arguments),
                    timeout=self.timeout_s,
                )
                self._circuit.record_success()
                return result
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self._circuit.record_failure()
                if attempt < self.max_retries:
                    backoff = self.base_backoff_s * (2 ** (attempt - 1))
                    await asyncio.sleep(backoff)

        raise RuntimeError(
            f"MCP call to {tool_name} failed after {self.max_retries} retries: {last_error}"
        )

    async def search_docs(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search the knowledge base with hybrid retrieval.

        Args:
            query: Natural language search query.
            top_k: Maximum number of chunks to return.

        Returns:
            Dictionary with chunks, scores, and provenance metadata.
        """
        result = await self._call_with_retry(
            "search_docs",
            {"query": query, "top_k": top_k},
        )
        return result

    async def get_doc(self, doc_id: str) -> dict[str, Any]:
        """Retrieve a full document by ID with chunk metadata.

        Args:
            doc_id: Document identifier.

        Returns:
            Dictionary with document text and chunk metadata.
        """
        result = await self._call_with_retry(
            "get_doc",
            {"doc_id": doc_id},
        )
        return result

    async def list_collections(self) -> list[str]:
        """Discover available indexes/collections.

        Returns:
            List of collection names.
        """
        result = await self._call_with_retry(
            "list_collections",
            {},
        )
        return result

    async def is_healthy(self) -> bool:
        """Check whether the wikiRag MCP server is reachable.

        Uses list_collections as a lightweight health check.

        Returns:
            True if the server is reachable, False otherwise.
        """
        try:
            await self.list_collections()
            return True
        except Exception:  # noqa: BLE001
            return False
