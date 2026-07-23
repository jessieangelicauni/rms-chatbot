from langchain_core.messages import AIMessage, HumanMessage

from prompts import DIRECT_PROMPT, RAG_PROMPT, ROUTER_PROMPT


def test_router_prompt_includes_question():
    result = ROUTER_PROMPT.format(question="How do I create an EQP group?")
    assert "How do I create an EQP group?" in result


def test_rag_prompt_includes_context_and_question():
    messages = RAG_PROMPT.format_messages(
        context="Step 1: Navigate to Equipment Groups.",
        chat_history=[HumanMessage(content="Hello"), AIMessage(content="Hi there")],
        question="How do I create an EQP group?",
    )
    combined = " ".join(str(m.content) for m in messages)
    assert "Step 1: Navigate to Equipment Groups." in combined
    assert "How do I create an EQP group?" in combined


def test_rag_prompt_works_with_empty_history():
    messages = RAG_PROMPT.format_messages(
        context="Some context.",
        chat_history=[],
        question="What is EIF?",
    )
    combined = " ".join(str(m.content) for m in messages)
    assert "What is EIF?" in combined


def test_direct_prompt_includes_question():
    messages = DIRECT_PROMPT.format_messages(
        chat_history=[],
        question="Hello!",
    )
    combined = " ".join(str(m.content) for m in messages)
    assert "Hello!" in combined
