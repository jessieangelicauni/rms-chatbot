from typing import TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document


class RMSChatState(TypedDict):
    messages: list[BaseMessage]
    question: str
    documents: list[Document]
    answer: str
    route: str
