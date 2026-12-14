# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 06 — SLIDING WINDOW MEMORY   (offline, free, ~1 second)        ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Proves the "sliding window" idea works inside YOUR real app.py:
#   the chat remembers recent messages, forgets the oldest ones from the
#   model's view, and the router skips searching when a question only needs
#   the chat.
#
# WHAT IS A SLIDING WINDOW?
#   The store keeps the whole chat (up to 200 messages). But the model only
#   RECEIVES the newest 20 messages (the last 10 question+answer pairs). As the
#   chat grows, the window "slides" forward: the oldest message drops out of the
#   model's view, the newest comes in. This keeps answers fast and cheap.
#
# LOGIN: this test runs with the login switch OFF (the simple mode), so it works even if the
#   login files are not in your project yet. (Guests vs members is tested in test_09.)
#
# HOW THIS TEST WORKS
#   It imports your REAL app.py and calls the REAL rag_pipeline(), but the three
#   outside services are fakes that COUNT what happens (see tests/_helpers.py).
#   So we can PROVE things like "the model received exactly 20 messages" or
#   "this follow-up did not call Pinecone". No internet, no cost, same result
#   every time.
#
# WHAT IT CHECKS
#   1. The window caps what the model sees at 20, while the store keeps all 30.
#   2. The OLDEST messages are the ones dropped (the newest are kept).
#   3. A follow-up ("summarize that") is answered from history: NO search.
#   4. A phrase like "what did I ask just now" is caught by the free keyword
#      check: no search AND no classifier call.
#   5. A brand-new topic after a conversation searches again.
#   6. Two chats (two session ids) never see each other.
#   7. "New Chat" (new session id) starts with an empty memory.
#   8. No session id at all = no memory is read or written.
#   9. If the database is down, the chat still answers (just without memory).
#  10. Hybrid mode searches BOTH engines; precise mode searches only PageIndex.
#  11. Empty or blank messages cost nothing: no model call, nothing saved.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_06_sliding_window.py
# ════════════════════════════════════════════════════════════════════════

import asyncio
import sys

from _helpers import STATS, Suite, expect, import_app_with_fakes, reset_stats

A = import_app_with_fakes(auth=False)  # your real app.py (login OFF) + fake outside services + RAM store
WINDOW = A.MAX_HISTORY_MESSAGES        # 20
suite = Suite(f"TEST 06 — SLIDING WINDOW (window = {WINDOW} messages)")


async def ask(question, session="s1", mode="fast"):
    return await A.rag_pipeline(question, mode=mode, thread_id=session)


async def window_caps_what_the_model_sees():
    """The model never receives more than 20 messages, while the store keeps all 30"""
    reset_stats()
    for i in range(1, 16):                                   # 15 questions -> 30 messages stored
        await ask(f"question {i} about caffeine", "win")
    expected = [min(2 * (k - 1), WINDOW) for k in range(1, 16)]
    suite.info(f"messages the model received per question: {STATS['answer_history_lens']}")
    expect(STATS["answer_history_lens"] == expected, f"expected {expected}")
    expect(len(await A.store.get_history("win")) == 30, "the store should keep all 30 messages")


async def oldest_messages_are_the_ones_dropped():
    """The oldest messages drop out first; the newest stay in the window"""
    reset_stats()
    for i in range(1, 16):
        await ask(f"question {i} about caffeine", "drop")
    seen = STATS["last_history"]
    joined = " ".join(seen)
    suite.info(f"first message the model still sees: {seen[0][:40]!r}")
    expect(seen[0].startswith("question 5 about caffeine"), "the window did not start at question 5")
    expect("question 4 about" not in joined, "question 4 should already be outside the window")
    expect("question 14 about" in joined, "question 14 should be inside the window")


async def follow_up_uses_history_without_searching():
    """A follow-up ('summarize that') is answered from history: no new search"""
    reset_stats()
    await ask("What is caffeine?", "fu")
    expect(STATS["pinecone_calls"] == 1, "first question should search once")
    answer = await ask("Please summarize that", "fu")
    expect(STATS["pinecone_calls"] == 1, "the follow-up searched again (wasted time and money)")
    expect("pinecone=False" in answer, "context should be empty for a history question")
    expect("history=2" in answer, "the model should have received the 2 earlier messages")


async def keyword_phrase_skips_search_and_classifier():
    """'what did I ask just now' is caught by the free keyword check"""
    reset_stats()
    await ask("What is caffeine?", "kw")
    await ask("what did I ask just now?", "kw")
    expect(STATS["pinecone_calls"] == 1, "searched although the question was about the chat")
    expect(STATS["router_calls"] == 0, "the paid classifier ran although the keyword check was enough")


async def new_topic_searches_again():
    """A new medical topic after a conversation searches again"""
    reset_stats()
    await ask("What is caffeine?", "nt")
    await ask("What are the symptoms of acne?", "nt")
    expect(STATS["pinecone_calls"] == 2, f"expected 2 searches, got {STATS['pinecone_calls']}")
    expect(STATS["router_calls"] == 1, "the classifier should run once, for the second question")


async def chats_do_not_leak():
    """Two chats (two session ids) never see each other's messages"""
    reset_stats()
    await ask("secret question in chat A", "A")
    await ask("hello from chat B", "B")
    expect(STATS["answer_history_lens"] == [0, 0], f"chat B saw chat A: {STATS['answer_history_lens']}")


async def new_chat_starts_empty():
    """'New Chat' (a new session id) starts with an empty memory"""
    reset_stats()
    await ask("What is caffeine?", "old-chat")
    await ask("And for children?", "old-chat")
    await ask("What is caffeine?", "fresh-chat")
    expect(STATS["answer_history_lens"][-1] == 0, "the new chat inherited old messages")


async def no_session_means_no_memory():
    """No session id = nothing is read, nothing is saved"""
    reset_stats()
    before = dict(A.store._data)
    await A.rag_pipeline("first", mode="fast", thread_id="")
    await A.rag_pipeline("second", mode="fast", thread_id="")
    expect(STATS["answer_history_lens"] == [0, 0], "memory was used without a session id")
    expect(dict(A.store._data) == before, "something was saved without a session id")


async def chat_survives_a_database_outage():
    """If the database is down, the chat still answers"""
    reset_stats()
    async def broken(*args, **kwargs):
        raise RuntimeError("database down")
    original = (A.store.get_history, A.store.append)
    A.store.get_history, A.store.append = broken, broken
    try:
        answer = await ask("What is caffeine?", "outage")
    finally:
        A.store.get_history, A.store.append = original
    expect("FAKE-ANSWER" in answer, f"the chat failed instead of answering: {answer!r}")


async def modes_use_the_right_engines():
    """hybrid searches both engines, precise searches only PageIndex"""
    reset_stats()
    await ask("caffeine?", "h", mode="hybrid")
    expect(STATS["pinecone_calls"] == 1 and STATS["pageindex_calls"] == 1, f"hybrid: {STATS}")
    reset_stats()
    await ask("caffeine?", "p", mode="precise")
    expect(STATS["pinecone_calls"] == 0 and STATS["pageindex_calls"] == 1, f"precise: {STATS}")


async def blank_messages_cost_nothing():
    """Empty or blank messages: no model call, nothing saved"""
    reset_stats()
    for blank in ("", "   ", "\n\t"):
        answer = await ask(blank, "blank")
        expect("valid medical question" in answer, f"unexpected reply: {answer!r}")
    expect(STATS["answer_calls"] == 0, "the model was called for an empty message")
    expect(await A.store.get_history("blank") == [], "an empty message was saved")


async def main() -> int:
    suite.info(f"store used in this test: {type(A.store).__name__} (RAM, on purpose)")
    suite.section("The window")
    for test in (window_caps_what_the_model_sees, oldest_messages_are_the_ones_dropped):
        await suite.run(test)
    suite.section("The router inside the pipeline")
    for test in (follow_up_uses_history_without_searching, keyword_phrase_skips_search_and_classifier,
                 new_topic_searches_again):
        await suite.run(test)
    suite.section("Separate chats")
    for test in (chats_do_not_leak, new_chat_starts_empty, no_session_means_no_memory):
        await suite.run(test)
    suite.section("Safety")
    for test in (chat_survives_a_database_outage, blank_messages_cost_nothing):
        await suite.run(test)
    suite.section("Modes")
    await suite.run(modes_use_the_right_engines)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
