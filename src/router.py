# -------------------------------------------------------------
# src/router.py — decides if a question needs a fresh search at all
# -------------------------------------------------------------
# TIER 1: free, instant keyword check — only phrases that could NEVER appear
#         inside a genuinely new medical question ("what did I just ask").
# TIER 2: one small LLM call, only when Tier 1 found nothing. It reads the
#         whole sentence instead of keywords, so "summarize the latest research
#         on heart disease" is correctly seen as a NEW medical question.
#
# Labels:  NEW (search the knowledge base) | HISTORY (answer from the chat only)
#          | BOTH (search AND use the chat)
# -------------------------------------------------------------

import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

logger = logging.getLogger(__name__)

FOLLOWUP_SIGNALS = [
    "your answer", "you just said", "you just told me", "what did i ask",
    "my previous question", "my last question", "previous question",
    "just now",
]


def is_followup_query(query: str) -> bool:
    """TIER 1 — cheap, instant, no API cost."""
    q = query.lower()
    return any(signal in q for signal in FOLLOWUP_SIGNALS)


def build_classifier_chain(llm):
    """TIER 2 chain. Built once in app.py with the same llm object, reused every request."""
    classifier_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query router for a medical RAG chatbot. Given the user's "
         "message and the conversation so far, decide ONE label:\n"
         "NEW — needs fresh medical information from the knowledge base.\n"
         "HISTORY — only about this conversation itself: recalling, repeating, "
         "summarizing, simplifying, or reformatting something already said.\n"
         "BOTH — needs new medical info AND ties back to an earlier answer.\n"
         "Reply with exactly one word: NEW, HISTORY, or BOTH."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return classifier_prompt | llm | StrOutputParser()


async def classify_intent(query: str, history_msgs: list, classifier_chain) -> str:
    """TIER 2 — only called when Tier 1 found no obvious signal."""
    try:
        label = await classifier_chain.ainvoke({"input": query, "history": history_msgs})
    except Exception as error:
        # If the classifier call fails, searching the knowledge base is the safe default.
        logger.warning("Router classifier failed (%s) — defaulting to NEW.", error)
        return "NEW"
    label = label.strip().upper()
    return label if label in ("NEW", "HISTORY", "BOTH") else "NEW"


async def route_query(query: str, history_msgs: list, has_history: bool, classifier_chain) -> str:
    """Single entry point app.py calls. Returns "NEW", "HISTORY", or "BOTH"."""
    if not has_history:
        return "NEW"
    if is_followup_query(query):
        return "HISTORY"
    return await classify_intent(query, history_msgs, classifier_chain)
