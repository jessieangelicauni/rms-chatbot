from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate


ROUTER_PROMPT = PromptTemplate.from_template(
    """You are a router for an RMS (Recipe Management System) assistant.
Classify the user's question:
- "retrieve": questions about RMS procedures, equipment groups, EIF, recipe parameters, simulator, or account setup
- "direct": greetings, thank-you messages, clarifying follow-ups that don't need new information

Question: {question}
Respond with JSON only: {{"route": "retrieve"}} or {{"route": "direct"}}"""
)

GRADER_PROMPT = PromptTemplate.from_template(
    """You are checking if a document chunk is about the same topic as the question.

Answer "yes" if the chunk discusses the topic in any way, even partially.
Answer "no" ONLY if the chunk is completely unrelated to the topic.

Question: {question}
Document chunk: {document}
Respond with JSON only: {{"relevant": "yes"}} or {{"relevant": "no"}}"""
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant for the RMS (Recipe Management System).
Answer the user's question using the provided context from the RMS manuals.
If the context does not contain the specific information needed, respond with:
"I don't have enough information in the loaded manuals to answer this precisely."
Do NOT ask the user to find or provide documents — the system handles retrieval automatically.
Do NOT fabricate steps that are not in the context.

Be concise and structured. For procedural questions, use numbered steps.
Reference the source document when relevant (e.g., "According to the RMS UI Account manual...").

Context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])

DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful RMS assistant. Respond naturally to the user's message.
If they seem to be asking about RMS features, gently redirect them to ask a specific question."""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])
