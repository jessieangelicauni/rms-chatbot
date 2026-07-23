from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from graph import build_graph
from state import RMSChatState


def initial_state(question: str) -> RMSChatState:
    return RMSChatState(
        messages=[HumanMessage(content=question)],
        question=question,
        documents=[],
        answer="",
        route="",
    )


@patch("nodes.get_llm")
@patch("nodes.get_retriever")
def test_graph_retrieval_path_end_to_end(mock_get_retriever, mock_get_llm):
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="EQP group steps", metadata={"source": "manual.docx"})
    ]
    mock_get_retriever.return_value = mock_retriever

    mock_llm = MagicMock()
    # 2 LLM calls: router then generator (grade_documents removed from active graph path)
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "retrieve"}'),
        MagicMock(content="To create an EQP group, follow these steps..."),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("How do I create an EQP group?"))

    assert result["route"] == "retrieve"
    assert len(result["documents"]) == 1
    assert result["answer"] == "To create an EQP group, follow these steps..."


@patch("nodes.get_llm")
def test_graph_direct_path_end_to_end(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "direct"}'),
        MagicMock(content="Hello! How can I help you with RMS?"),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("Hello!"))

    assert result["route"] == "direct"
    assert result["documents"] == []
    assert result["answer"] == "Hello! How can I help you with RMS?"


@patch("nodes.get_llm")
@patch("nodes.get_retriever")
def test_graph_passes_all_retrieved_docs_to_generate(mock_get_retriever, mock_get_llm):
    """Retriever output goes directly to generate — no grading filter in the path."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="chunk one", metadata={"source": "manual.docx"}),
        Document(page_content="chunk two", metadata={"source": "manual.docx"}),
    ]
    mock_get_retriever.return_value = mock_retriever

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "retrieve"}'),
        MagicMock(content="I don't have enough information in the manuals to answer that."),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("What is the weather today?"))

    assert len(result["documents"]) == 2
    assert result["answer"] != ""
