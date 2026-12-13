# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 02 — THE LANGUAGE MODEL (Groq, openai/gpt-oss-120b)            ║
# ║  LIVE test: calls Groq for real (about 8 small calls)                ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Proves the "brain" of MediBot works and obeys YOUR rules, before we blame
#   anything else. It tests the model alone, with no Pinecone, no PageIndex
#   and no database, so if something breaks you know it is the model/prompt.
#
# WHAT IT CHECKS
#   A. Connection   the key is valid, the model name exists, the reply is fast,
#                   and Groq really answers with the model you asked for.
#   B. Prompt rules (using your real prompts from src/prompt.py)
#        - GROUNDED   the answer uses the context it was given.
#        - HONEST     when the context does NOT contain the answer, it does not
#                     invent one (no made-up dosage).
#        - HISTORY    "repeat your last answer" works from the chat history
#                     even when there is no medical context.
#   C. Router brain the small classifier call picks HISTORY for "explain that
#                   more simply" and NEW for a fresh medical question.
#
# IMPORTANT: an AI does not answer word-for-word the same every time. These
# checks look for meaning (keywords), not exact sentences. If ONE check fails
# once, run again before worrying. If it fails every time, it is a real problem.
#
# COST: a few hundred tokens in total.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_02_model_groq.py
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys
import time

from _helpers import Suite, bootstrap, expect

bootstrap()

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from src.prompt import SYSTEM_PROMPTS
from src.router import build_classifier_chain, classify_intent

MODEL_NAME = "openai/gpt-oss-120b"       # keep identical to MODEL_NAME in app.py
suite = Suite(f"TEST 02 — THE MODEL ({MODEL_NAME})")
LLM = None                                 # created in main(), after the key check


def make_chain(mode="fast"):
    """The same chain shape app.py builds: system rules + context + history + question."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPTS[mode]),
        ("system", "Relevant medical context:\n{context}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return prompt | LLM | StrOutputParser()


# ── A. connection ───────────────────────────────────────────────────────
async def model_replies_and_is_fast():
    """Groq answers a simple prompt in under 20 seconds"""
    started = time.perf_counter()
    reply = await LLM.ainvoke("Reply with exactly: SYSTEM OK")
    seconds = time.perf_counter() - started
    suite.info(f"reply: {str(reply.content).strip()[:60]!r}   time: {seconds:.1f}s")
    suite.info(f"token usage: {reply.response_metadata.get('token_usage')}")
    expect("system ok" in str(reply.content).lower(), "the model did not follow a one-line instruction")
    expect(seconds < 20, f"too slow: {seconds:.1f}s")


async def groq_runs_the_model_we_asked_for():
    """Groq reports the same model name we requested"""
    reply = await LLM.ainvoke("Say hi")
    actual = str(reply.response_metadata.get("model_name"))
    suite.info(f"asked for: {MODEL_NAME}   Groq used: {actual}")
    expect("gpt-oss-120b" in actual, f"you asked for {MODEL_NAME} but Groq answered with {actual}")


# ── B. prompt rules ─────────────────────────────────────────────────────
async def answer_uses_the_given_context():
    """GROUNDED: the answer comes from the context it was given"""
    answer = await make_chain().ainvoke({
        "context": "Caffeine overdose can cause restlessness, a racing heartbeat and trouble sleeping.",
        "input": "What are the symptoms of caffeine overdose?",
        "history": [],
    })
    suite.info(f"answer: {answer[:120]!r}")
    low = answer.lower()
    expect(any(w in low for w in ("restless", "heartbeat", "heart", "sleep")), "answer ignored the context")


async def model_does_not_invent_missing_facts():
    """HONEST: with no dosage in the context it must NOT invent a dosage"""
    answer = await make_chain().ainvoke({
        "context": "Acne is a common skin condition that causes pimples.",
        "input": "What is the adult dosage of paracetamol?",
        "history": [],
    })
    suite.info(f"answer: {answer[:160]!r}")
    low = answer.lower()
    invented = any(token in low for token in ("500 mg", "1000 mg", "650 mg", "1 g", "every 4", "every 6"))
    admits = any(p in low for p in ("not", "n't", "no information", "doesn't", "cannot", "unable"))
    expect(not invented, "it invented a dosage that is not in the context (dangerous!)")
    expect(admits, "it did not say the information is missing")


async def history_questions_work_without_context():
    """HISTORY: 'repeat your last answer' works from the chat, with empty context"""
    history = [HumanMessage(content="What is caffeine?"),
               AIMessage(content="Caffeine is a stimulant found in coffee and tea.")]
    answer = await make_chain().ainvoke({
        "context": "",
        "input": "Please repeat your last answer in one short sentence.",
        "history": history,
    })
    suite.info(f"answer: {answer[:120]!r}")
    expect(any(w in answer.lower() for w in ("stimulant", "caffeine", "coffee")), "it could not use the chat history")


# ── C. router brain ─────────────────────────────────────────────────────
async def classifier_picks_history_for_a_rewrite_request():
    """Router brain: 'explain that more simply' -> HISTORY"""
    classifier = build_classifier_chain(LLM)
    history = [HumanMessage(content="What causes diabetes?"),
               AIMessage(content="Diabetes involves problems with insulin production or use.")]
    label = await classify_intent("Please explain that more simply", history, classifier)
    suite.info(f"label: {label}")
    expect(label == "HISTORY", f"expected HISTORY, got {label}")


async def classifier_picks_new_for_a_fresh_question():
    """Router brain: a brand-new medical question -> NEW"""
    classifier = build_classifier_chain(LLM)
    history = [HumanMessage(content="What causes diabetes?"),
               AIMessage(content="Diabetes involves problems with insulin production or use.")]
    label = await classify_intent("What are the symptoms of a fever?", history, classifier)
    suite.info(f"label: {label}")
    expect(label == "NEW", f"expected NEW, got {label}")


async def main() -> int:
    global LLM
    if not os.getenv("GROQ_API_KEY"):
        suite.fail("GROQ_API_KEY", "missing in .env, run test_01_environment.py first")
        return suite.finish()
    LLM = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model=MODEL_NAME, temperature=0.3)

    suite.section("A. Connection")
    await suite.run(model_replies_and_is_fast)
    await suite.run(groq_runs_the_model_we_asked_for)
    suite.section("B. Does the model obey YOUR prompt rules?")
    await suite.run(answer_uses_the_given_context)
    await suite.run(model_does_not_invent_missing_facts)
    await suite.run(history_questions_work_without_context)
    suite.section("C. The router's small classifier call")
    await suite.run(classifier_picks_history_for_a_rewrite_request)
    await suite.run(classifier_picks_new_for_a_fresh_question)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
