# -------------------------------------------------------------
# tests/test_sliding_window.py — ISOLATED TEST, touches nothing else
# -------------------------------------------------------------
# Purpose: prove conversation memory (sliding window) works BEFORE
# it gets merged into app.py / prompt.py.
#
# What this file does NOT do:
#   - does not modify src/helper.py
#   - does not modify src/prompt.py
#   - does not modify app.py
# It only IMPORTS from them — same functions your real app already
# uses (fetch_pinecone_context, fetch_pageindex_context, BASE_RULES).
#
# What is NEW here (test-only, lives only in this file):
#   - one new system prompt: BASE_RULES + a history-awareness rule
#   - a MessagesPlaceholder("history") slot in the prompt template
#   - a simple in-memory conversation_history dict, keyed by session_id
#
# How to run (from your project ROOT folder, not from inside tests/):
#   python tests/test_sliding_window.py
#   python tests/test_sliding_window.py precise      <- optional mode
# -------------------------------------------------------------

import asyncio
import logging
import os
import sys
import uuid
from collections import defaultdict
from pathlib import Path

# Make "from src...." imports work no matter where this file is run from.
# Same PROJECT_ROOT pattern your own src/helper.py already uses.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from pageindex import PageIndexClient
from pinecone import Pinecone

# Real, unmodified functions and prompt pieces from your actual project —
# proof that this test uses the SAME engines your live app uses, not a
# reimplementation of them.
from src.helper import fetch_pageindex_context, fetch_pinecone_context, get_embeddings
from src.prompt import BASE_RULES


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# -------------------------------------------------------------
# ENV KEYS + STARTUP OBJECTS — mirrors app.py's setup exactly,
# so this test proves the real pipeline works, not a toy version of it.
# -------------------------------------------------------------

load_dotenv()

PINECONE_API_KEY  = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
HF_TOKEN          = os.getenv("HF_TOKEN")
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY")

for name, val in {
    "PINECONE_API_KEY": PINECONE_API_KEY, "GROQ_API_KEY": GROQ_API_KEY,
    "HF_TOKEN": HF_TOKEN, "PAGEINDEX_API_KEY": PAGEINDEX_API_KEY,
}.items():
    if not val:
        raise EnvironmentError(f"Missing required env var: {name}")

embeddings  = get_embeddings()
vectorstore = PineconeVectorStore.from_existing_index(index_name="medicalbot", embedding=embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": 3})
pi_client   = PageIndexClient(api_key=PAGEINDEX_API_KEY)

llm = ChatGroq(api_key=GROQ_API_KEY, model="openai/gpt-oss-120b", temperature=0.3)
parser = StrOutputParser()

logger.info("Test environment ready: retriever, pi_client, llm all built.")


# -------------------------------------------------------------
# NEW — the ONE new system prompt this test adds.
# It extends your real BASE_RULES (imported, not copied) with exactly
# one new instruction block: how to use conversation history safely.
# -------------------------------------------------------------

HISTORY_AWARE_SYSTEM_PROMPT = BASE_RULES + """
This test mode also gives you the last few turns of this conversation,
provided separately below as message history — in addition to {context}.

{context} and history do two different jobs — do not mix them up:
- {context} is for MEDICAL facts. Keep obeying the strict rule above:
  never state a medical fact that isn't in {context}.
- history is for CONVERSATIONAL facts — what was actually said in this
  chat. If the question is about the conversation itself (e.g. "what did
  I just ask", "what was my last question", "summarize what we've
  discussed"), answer that directly from history. That is not medical
  information, so the "only from {context}" rule does not apply to it —
  refusing to answer it would be wrong, not careful.

Using history to understand the CURRENT question:
- Resolve pronouns and short follow-ups ("it", "that", "and for children?")
  against history before deciding what is actually being asked.
- Never treat something said in an earlier turn as newly retrieved medical
  evidence — a fact mentioned in a past answer still needs {context} to
  support it again if repeated as fact.
- If the current question stands on its own, ignore history completely.

Priority rule when {context} and history conflict:
- Any request to DO SOMETHING with content you already produced in this
  conversation is a history task — not a new retrieval task. This
  includes: recall, repeat, quote, summarize, simplify, shorten, expand,
  reformat (e.g. "as bullet points", "in a table"), rephrase, explain
  more simply, or translate something YOU already said.
- For any of these, the needed material is already sitting in history.
  Use it directly. Do NOT require {context} to independently re-prove
  it, and IGNORE {context} if it is unrelated to the transformation
  being asked for — irrelevant retrieved text must never block a
  reasonable request to work with your own prior answer.
"""

test_prompt = ChatPromptTemplate.from_messages([
    ("system", HISTORY_AWARE_SYSTEM_PROMPT),
    ("system", "Relevant medical context:\n{context}"),
    MessagesPlaceholder(variable_name="history"),   # <- the new slot
    ("human", "{input}"),
])
test_chain = test_prompt | llm | parser


# -------------------------------------------------------------
# Sliding window memory — in-memory only, resets when this script stops.
# -------------------------------------------------------------

conversation_history = defaultdict(list)   # session_id -> [{"role": ..., "content": ...}, ...]
MAX_HISTORY_TURNS = 20                      # keep last 20 messages = last 10 exchanges
# Increased because openai/gpt-oss-120b (via Groq) has a large context
# window — 6 was a conservative default for smaller models, not a hard limit.


FOLLOWUP_SIGNALS = [
    # Only phrases that could NEVER legitimately appear inside a brand-new
    # medical question. Generic verbs like "summarize", "simplify",
    # "translate" were REMOVED — "summarize the latest research on heart
    # disease" is a genuinely new question that happens to contain
    # "summarize", and Tier 1 was wrongly hard-routing it to HISTORY,
    # skipping retrieval entirely. Ambiguous cases now always fall through
    # to Tier 2, which reads full sentence meaning, not just keywords.
    "your answer", "you just said", "you just told me", "what did i ask",
    "my previous question", "my last question", "previous question",
    "just now",
]


def is_followup_query(query: str) -> bool:
    """
    TIER 1 — cheap, instant, no API cost. Catches the obvious cases.
    """
    q = query.lower()
    return any(signal in q for signal in FOLLOWUP_SIGNALS)


CLASSIFIER_PROMPT = ChatPromptTemplate.from_messages([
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
classifier_chain = CLASSIFIER_PROMPT | llm | parser


async def classify_intent(query: str, history_msgs: list) -> str:
    """
    TIER 2 — real Query Router. Only called when Tier 1 found no obvious
    signal, so most turns never pay this extra API call. This is the
    same mechanism behind OpenAI's "function calling": the model decides
    which tool to use, as a small step before the real answer.
    """
    label = await classifier_chain.ainvoke({"input": query, "history": history_msgs})
    label = label.strip().upper()
    return label if label in ("NEW", "HISTORY", "BOTH") else "NEW"  # safe default


async def answer_with_memory(query: str, session_id: str, mode: str = "fast") -> str:
    """
    Same context-fetching logic as app.py's rag_pipeline(), plus history,
    plus a two-tier Query Router deciding whether retrieval is even needed.
    """
    trimmed = conversation_history[session_id][-MAX_HISTORY_TURNS:]
    history_msgs = [
        HumanMessage(content=t["content"]) if t["role"] == "user" else AIMessage(content=t["content"])
        for t in trimmed
    ]
    has_history = len(trimmed) > 0

    route = "NEW"
    if has_history:
        if is_followup_query(query):
            route = "HISTORY"
            print("  [debug] Tier 1 heuristic matched -> HISTORY (no extra API call)")
        else:
            route = await classify_intent(query, history_msgs)
            print(f"  [debug] Tier 2 classifier decided -> {route}")

    if route == "HISTORY":
        context = ""
    elif mode == "precise":
        context = await fetch_pageindex_context(query, pi_client)
    elif mode == "hybrid":
        pine_ctx, page_ctx = await asyncio.gather(
            fetch_pinecone_context(query, retriever),
            fetch_pageindex_context(query, pi_client),
        )
        context = "\n\n".join(c for c in [pine_ctx, page_ctx] if c)
    else:
        context = await fetch_pinecone_context(query, retriever)

    # Trim to the sliding window BEFORE building message objects
    trimmed = conversation_history[session_id][-MAX_HISTORY_TURNS:]
    history_msgs = [
        HumanMessage(content=t["content"]) if t["role"] == "user" else AIMessage(content=t["content"])
        for t in trimmed
    ]

    # DEBUG — proves exactly what the LLM can see this turn, so there is
    # no guessing about whether the sliding window is working correctly.
    print(f"  [debug] sending {len(trimmed)} history messages to LLM:")
    for t in trimmed:
        preview = t["content"][:50].replace("\n", " ")
        print(f"    {t['role']:9s} | {preview}...")

    answer = await test_chain.ainvoke({"context": context, "input": query, "history": history_msgs})

    conversation_history[session_id].append({"role": "user", "content": query})
    conversation_history[session_id].append({"role": "assistant", "content": answer})
    return answer


# -------------------------------------------------------------
# Interactive CLI — run this file directly and chat in your terminal.
# -------------------------------------------------------------

async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"

    # A fresh session_id every run — same as opening the app for the first time.
    session_id = str(uuid.uuid4())

    print(f"\nSliding window memory test — mode='{mode}'")
    print(f"Session: {session_id[:8]}...")
    print("Type a question. Ask a follow-up using 'it'/'that' to test memory.")
    print("Commands: 'newchat' starts a fresh session (old history abandoned),")
    print("          'reset' clears THIS session's history, 'exit' quits.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            break

        if query.lower() == "newchat":
            # This is the real test of your second condition: generating a
            # NEW session_id means conversation_history[new_id] starts as an
            # empty list (defaultdict default) — the old session's messages
            # still technically sit in memory under the OLD key, but nothing
            # can reach them anymore. From the user's point of view, that
            # is "vanished, start fresh" — exactly what a real New Chat
            # button must do: generate a new session_id, not reuse the old one.
            session_id = str(uuid.uuid4())
            print(f"New chat started. Session: {session_id[:8]}... (fresh, empty window)\n")
            continue

        if query.lower() == "reset":
            conversation_history[session_id].clear()
            print("History cleared for this session.\n")
            continue

        if not query:
            continue

        answer = await answer_with_memory(query, session_id, mode=mode)
        print(f"\nMediBot: {answer}\n")
        print(f"[session {session_id[:8]}... | stored turns: {len(conversation_history[session_id])} / window: {MAX_HISTORY_TURNS}]\n")


if __name__ == "__main__":
    asyncio.run(main())