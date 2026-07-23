from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from nodes import (
    _format_context,
    _get_recent_messages,
    generate,
    generate_direct,
    route_query,
)


def make_state(**kwargs):
    defaults = {
        "messages": [],
        "question": "How do I create an EQP group?",
        "documents": [],
        "answer": "",
        "route": "",
    }
    return {**defaults, **kwargs}


def llm_response(content: str):
    mock = MagicMock()
    mock.content = content
    return mock


@patch("nodes.get_llm")
def test_route_query_retrieve(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "retrieve"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state(question="How do I map a parameter?"))
    assert result["route"] == "retrieve"


@patch("nodes.get_llm")
def test_route_query_direct(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "direct"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state(question="Hello!"))
    assert result["route"] == "direct"


@patch("nodes.get_llm")
def test_route_query_defaults_to_retrieve_on_bad_json(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("not json")
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state())
    assert result["route"] == "retrieve"


@patch("nodes.get_llm")
def test_route_query_defaults_to_retrieve_on_unknown_value(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "unknown_value"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state())
    assert result["route"] == "retrieve"


def test_get_recent_messages_truncates_to_last_6():
    messages = [HumanMessage(content=f"q{i}") for i in range(10)]
    result = _get_recent_messages(messages)
    assert len(result) == 6
    assert result[-1].content == "q9"
    assert result[0].content == "q4"


def test_get_recent_messages_returns_all_when_under_limit():
    messages = [HumanMessage(content="hi"), AIMessage(content="hello")]
    result = _get_recent_messages(messages)
    assert len(result) == 2
    assert result[0].content == "hi"
    assert result[1].content == "hello"


def test_format_context_no_docs():
    result = _format_context([])
    assert "No relevant context found" in result


def test_format_context_includes_source_and_content():
    docs = [Document(page_content="step 1", metadata={"source": "eqp.docx"})]
    result = _format_context(docs)
    assert "eqp.docx" in result
    assert "step 1" in result


@patch("nodes.get_llm")
def test_generate_returns_answer(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("Here are the steps.")
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="step 1", metadata={"source": "manual.docx"})]
    result = generate(make_state(documents=docs))
    assert result["answer"] == "Here are the steps."


@patch("nodes.get_llm")
def test_generate_direct_returns_answer(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("Hello! How can I help?")
    mock_get_llm.return_value = mock_llm
    result = generate_direct(make_state(question="Hello!"))
    assert result["answer"] == "Hello! How can I help?"
