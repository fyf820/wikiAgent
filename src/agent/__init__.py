"""Agent package: LangGraph TAO cycle, MCP client, and state schema.

Phase 1: MCP client (WikiRagMCPClient) and state schema (AgentState) are
available immediately. LangGraph-dependent exports (build_graph, node
functions) require `langgraph` and are imported lazily on first access.
"""

from .state import AgentState
from .tools import WikiRagMCPClient

__all__ = [
    "AgentState",
    "WikiRagMCPClient",
]

# LangGraph-dependent exports (Phase 2+). Imported lazily to avoid
# requiring langgraph during Phase 1 (MCP client only).
_build_graph = None
_think_node = None
_act_node = None
_observe_node = None
_answer_node = None
_verify_node = None


def _ensure_langgraph():
    global \
        _build_graph, \
        _think_node, \
        _act_node, \
        _observe_node, \
        _answer_node, \
        _verify_node
    if _build_graph is None:
        from .graph import build_graph as _bg
        from .nodes import act_node as _an
        from .nodes import answer_node as _awn
        from .nodes import observe_node as _on
        from .nodes import think_node as _tn
        from .nodes import verify_node as _vn

        _build_graph = _bg
        _think_node = _tn
        _act_node = _an
        _observe_node = _on
        _answer_node = _awn
        _verify_node = _vn


def __getattr__(name):
    if name in (
        "build_graph",
        "think_node",
        "act_node",
        "observe_node",
        "answer_node",
        "verify_node",
    ):
        _ensure_langgraph()
        return {
            "build_graph": _build_graph,
            "think_node": _think_node,
            "act_node": _act_node,
            "observe_node": _observe_node,
            "answer_node": _answer_node,
            "verify_node": _verify_node,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
