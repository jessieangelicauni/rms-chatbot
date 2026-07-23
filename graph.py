from langgraph.graph import END, StateGraph

from nodes import generate, generate_direct, retrieve, route_query
from state import RMSChatState


def _decide_route(state: RMSChatState) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(RMSChatState)

    graph.add_node("route_query", route_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("generate_direct", generate_direct)

    graph.set_entry_point("route_query")

    graph.add_conditional_edges(
        "route_query",
        _decide_route,
        {
            "retrieve": "retrieve",
            "direct": "generate_direct",
        },
    )

    # grade_documents is intentionally removed from the active path.
    # A 7B local model cannot reliably judge chunk relevance — it rejects
    # real procedural content while passing metadata headers. Retrieval
    # similarity (nomic-embed-text) is a stronger signal for this corpus.
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("generate_direct", END)

    return graph.compile()
