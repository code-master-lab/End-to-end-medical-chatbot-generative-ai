# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 04 — PROMPTS AND ROUTER   (offline, free, instant)             ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Two small pieces decide HOW MediBot behaves, and both can be tested without
#   any AI call:
#     - src/prompt.py   the rules the model must follow (3 modes)
#     - src/router.py   the decision "search the documents, or just use the chat?"
#
# WHAT IT CHECKS
#   Prompts
#     - exactly three modes exist: fast, precise, hybrid
#     - every prompt can be filled with {context}, {input} and history
#       (a typo like {contxt} or a stray { } would crash a real chat)
#     - every prompt contains the history rules (proves prompt.py is the NEW one)
#     - the strict "answer ONLY from context" rule is still there in every mode
#   Router (using a fake classifier that counts its own calls)
#     - first message of a chat -> NEW, and the LLM is NOT called (saves money)
#     - phrases like "what did I ask just now" -> HISTORY, LLM NOT called
#     - normal medical questions are not hijacked by the keyword check
#       ("summarize the latest research on heart disease" must stay NEW)
#     - the LLM label is cleaned up ("  both \n" -> BOTH)
#     - garbage label or crashed LLM -> falls back to NEW (the safe choice)
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_04_prompts_and_router.py
# ════════════════════════════════════════════════════════════════════════

import asyncio
import sys

from _helpers import Suite, bootstrap, expect

bootstrap()

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.prompt import SYSTEM_PROMPTS
from src.router import build_classifier_chain, is_followup_query, route_query

suite = Suite("TEST 04 — PROMPTS AND ROUTER")


def build_prompt(system_text):
    """Same shape app.py builds for each mode."""
    return ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("system", "Relevant medical context:\n{context}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])


# ── prompts ─────────────────────────────────────────────────────────────
def three_modes_exist():
    """Exactly three modes exist: fast, precise, hybrid"""
    expect(set(SYSTEM_PROMPTS) == {"fast", "precise", "hybrid"}, f"found: {sorted(SYSTEM_PROMPTS)}")


def every_prompt_fills_correctly():
    """Every prompt fills with {context}, {input} and history (no typos, no stray braces)"""
    for mode, text in SYSTEM_PROMPTS.items():
        prompt = build_prompt(text)
        expect(set(prompt.input_variables) == {"context", "input", "history"},
               f"{mode}: variables are {prompt.input_variables}")
        messages = prompt.format_messages(context="SOME-CONTEXT", input="Q?", history=[])
        expect("SOME-CONTEXT" in messages[0].content, f"{mode}: {{context}} was not filled in")


def every_prompt_has_history_rules():
    """Every prompt contains the history rules (proves prompt.py is the NEW version)"""
    for mode, text in SYSTEM_PROMPTS.items():
        expect("CONVERSATIONAL facts" in text, f"{mode}: history rules are missing")


def every_prompt_keeps_the_strict_grounding_rule():
    """Every prompt still says: answer ONLY from the context, never diagnose"""
    for mode, text in SYSTEM_PROMPTS.items():
        expect("ONLY the information inside {context}" in text, f"{mode}: grounding rule missing")
        expect("Never diagnose" in text, f"{mode}: 'never diagnose' rule missing")


# ── router ──────────────────────────────────────────────────────────────
class FakeClassifier:
    """Pretends to be the Tier-2 LLM chain. Counts calls so tests can prove 'the LLM was not used'."""

    def __init__(self, answer="NEW", error=None):
        self.answer, self.error, self.calls = answer, error, 0

    async def ainvoke(self, payload):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


async def first_message_is_new_without_llm():
    """First message of a chat -> NEW, LLM not called"""
    fake = FakeClassifier("HISTORY")
    expect(await route_query("what is acne?", [], False, fake) == "NEW", "should be NEW")
    expect(fake.calls == 0, "the LLM was called although there is no history")


async def keyword_phrase_is_history_without_llm():
    """'What did I ask just now?' -> HISTORY, LLM not called"""
    fake = FakeClassifier("NEW")
    expect(await route_query("what did I ask just now?", ["x"], True, fake) == "HISTORY", "should be HISTORY")
    expect(fake.calls == 0, "the LLM was called although the keyword check was enough")


async def keyword_check_table():
    """Keyword check: right phrases match, normal questions do not"""
    should_match = ["What did I ask just now?", "repeat your answer", "my last question please",
                    "You just said something odd", "what was my previous question"]
    should_not = ["What are the symptoms of diabetes?", "summarize the latest research on heart disease",
                  "how do I simplify my diet for blood pressure?", "translate: what is insulin?"]
    for text in should_match:
        expect(is_followup_query(text), f"should match: {text!r}")
    for text in should_not:
        expect(not is_followup_query(text), f"should NOT match: {text!r}")


async def llm_label_is_cleaned():
    """LLM label is cleaned: '  both \\n' -> BOTH"""
    expect(await route_query("and for kids?", ["x"], True, FakeClassifier("  both \n")) == "BOTH", "not cleaned")


async def garbage_label_falls_back_to_new():
    """Garbage label from the LLM -> NEW (safe default)"""
    expect(await route_query("hmm", ["x"], True, FakeClassifier("banana")) == "NEW", "should fall back to NEW")


async def crashed_llm_falls_back_to_new():
    """LLM crashes (Groq down) -> NEW, the chat keeps working"""
    fake = FakeClassifier(error=RuntimeError("groq down"))
    expect(await route_query("hmm", ["x"], True, fake) == "NEW", "should fall back to NEW")


def classifier_prompt_builds():
    """Classifier chain can be built from any model-like object"""
    from langchain_core.runnables import RunnableLambda      # smallest possible stand-in 'model'
    chain = build_classifier_chain(RunnableLambda(lambda prompt_value: "NEW"))
    expect(chain is not None, "chain was not built")


async def main() -> int:
    suite.section("Prompts (src/prompt.py)")
    for test in (three_modes_exist, every_prompt_fills_correctly, every_prompt_has_history_rules,
                 every_prompt_keeps_the_strict_grounding_rule):
        await suite.run(test)
    suite.section("Router (src/router.py)")
    for test in (first_message_is_new_without_llm, keyword_phrase_is_history_without_llm, keyword_check_table,
                 llm_label_is_cleaned, garbage_label_falls_back_to_new, crashed_llm_falls_back_to_new,
                 classifier_prompt_builds):
        await suite.run(test)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
