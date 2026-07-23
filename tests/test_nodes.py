from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from nodes import (
    route_query, grade_documents, generate, generate_direct,
    _format_chat_history, _format_context,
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


@patch("nodes.get_llm")
def test_grade_documents_keeps_relevant(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        llm_response('{"relevant": "yes"}'),
        llm_response('{"relevant": "no"}'),
    ]
    mock_get_llm.return_value = mock_llm
    docs = [
        Document(page_content="relevant content", metadata={}),
        Document(page_content="irrelevant content", metadata={}),
    ]
    result = grade_documents(make_state(documents=docs))
    assert len(result["documents"]) == 1
    assert result["documents"][0].page_content == "relevant content"


@patch("nodes.get_llm")
def test_grade_documents_falls_back_to_all_when_all_irrelevant(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"relevant": "no"}')
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="content", metadata={})]
    result = grade_documents(make_state(documents=docs))
    # When the grader rejects everything, fall back to all retrieved docs
    # so generation always has context to work with.
    assert result["documents"] == docs


@patch("nodes.get_llm")
def test_grade_documents_keeps_doc_on_bad_json(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("bad json")
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="content", metadata={})]
    result = grade_documents(make_state(documents=docs))
    assert len(result["documents"]) == 1


def test_format_chat_history_truncates_to_last_6():
    messages = [HumanMessage(content=f"q{i}") for i in range(10)]
    result = _format_chat_history(messages)
    assert "q9" in result
    assert "q4" in result
    assert "q3" not in result
    assert "q0" not in result


def test_format_chat_history_formats_roles():
    messages = [HumanMessage(content="hi"), AIMessage(content="hello")]
    result = _format_chat_history(messages)
    assert "Human: hi" in result
    assert "Assistant: hello" in result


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
