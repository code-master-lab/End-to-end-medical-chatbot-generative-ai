# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 08 — LIVE CONVERSATION (the final exam)                        ║
# ║  LIVE: real Groq + real Pinecone + your real store (RAM or MongoDB)  ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Everything else tested one piece at a time. This file has ONE real
#   conversation with the complete system, exactly like a user on the website:
#   question -> follow-ups -> summary -> "New Chat" -> delete.
#   If this passes, the whole chain works together:
#   router + search + model + prompt rules + memory + storage + delete.
#
# THE CONVERSATION (one session)
#   1. "What are the symptoms of caffeine overdose?"   -> a real answer about caffeine
#   2. "What was my first question?"                    -> must remember "caffeine"
#   3. "Is it dangerous for children?"                  -> "it" is understood, no error
#   4. "Summarize your answer in one sentence."         -> shorter than the answer it summarizes
#   5. NEW CHAT, same question "What was my first question?"
#                                                       -> must NOT know about caffeine
#   6. The chat is really in the store (MongoDB if MONGODB_URI is set)
#   7. Delete the chat -> it is gone
#
# SAFETY: chats are saved in the separate collection "threads_live_test" and
# the test deletes them itself at the end.
#
# COST: about 8 model calls. If one check fails once, run again (AI wording
# varies). Fails every time = real problem.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_08_live_conversation.py                  (fast mode)
#   python tests/test_08_live_conversation.py --mode hybrid    (slower: also PageIndex)
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys
import uuid

from _helpers import Suite, bootstrap, expect, import_real_app

bootstrap()
MODE = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "fast"
suite = Suite(f"TEST 08 — LIVE CONVERSATION (mode={MODE})")

STATE = {}      # answers and ids shared between the steps
USER_ID = "live-test-user"     # the conversation runs as a LOGGED-IN user, so it is saved like a real member's chat


async def ask(question, session):
    answer = await A.rag_pipeline(question, mode=MODE, thread_id=session, user_id=USER_ID)
    suite.info(f"you: {question}")
    suite.info(f"bot: {answer[:150].replace(chr(10), ' ')}")
    expect(not answer.startswith("Sorry, something went wrong"), "the pipeline returned its error message")
    return answer


async def step1_first_answer_is_about_caffeine():
    """1. A real medical question gets a real answer about caffeine"""
    STATE["a1"] = await ask("What are the symptoms of caffeine overdose?", STATE["session"])
    expect("caffeine" in STATE["a1"].lower() and len(STATE["a1"]) > 40, "answer is empty or off-topic")


async def step2_remembers_the_first_question():
    """2. 'What was my first question?' is answered from the chat (mentions caffeine)"""
    answer = await ask("What was my first question?", STATE["session"])
    expect("caffeine" in answer.lower(), "it could not recall the first question")


async def step3_understands_pronouns():
    """3. 'Is it dangerous for children?' is understood and answered"""
    STATE["a3"] = await ask("Is it dangerous for children?", STATE["session"])
    expect(len(STATE["a3"]) > 20, "empty answer")


async def step4_summary_is_shorter():
    """4. 'Summarize your answer in one sentence' is shorter than the answer it summarizes"""
    answer = await ask("Summarize your answer in one sentence.", STATE["session"])
    expect(0 < len(answer) < len(STATE["a3"]), f"summary ({len(answer)}) is not shorter than the answer ({len(STATE['a3'])})")


async def step5_new_chat_has_no_memory():
    """5. A NEW chat does not remember the old one"""
    STATE["session2"] = f"live-{uuid.uuid4().hex[:8]}"
    answer = await ask("What was my first question?", STATE["session2"])
    expect("caffeine" not in answer.lower(), "the new chat knew about the old chat (memory leak!)")


async def step6_chat_is_in_the_store():
    """6. The conversation is really in the store (8 messages for 4 exchanges)"""
    messages = await A.store.get_history(STATE["session"], user_id=USER_ID)
    suite.info(f"store: {type(A.store).__name__}, collection: {getattr(A.store, '_collection_name', 'RAM')}")
    expect(len(messages) == 8, f"expected 8 stored messages, found {len(messages)}")
    expect(messages[0]["role"] == "user" and messages[1]["role"] == "assistant", "wrong order of roles")


async def step7_delete_removes_the_chat():
    """7. Deleting the chat removes it completely"""
    expect(await A.store.delete_thread(STATE["session"], user_id=USER_ID) is True, "delete reported nothing to delete")
    expect(await A.store.get_history(STATE["session"], user_id=USER_ID) == [], "chat still readable after delete")


async def main() -> int:
    global A
    for key in ("GROQ_API_KEY", "PINECONE_API_KEY", "PAGEINDEX_API_KEY"):
        if not os.getenv(key):
            suite.fail(key, "missing in .env, run test_01_environment.py first")
            return suite.finish()
    A = import_real_app("threads_live_test")
    try:
        await A.store.setup()
    except Exception as error:
        suite.fail("store setup", f"{type(error).__name__}: {error}")
        return suite.finish()

    STATE["session"] = f"live-{uuid.uuid4().hex[:8]}"
    try:
        suite.section("One real conversation")
        for step in (step1_first_answer_is_about_caffeine, step2_remembers_the_first_question,
                     step3_understands_pronouns, step4_summary_is_shorter, step5_new_chat_has_no_memory,
                     step6_chat_is_in_the_store, step7_delete_removes_the_chat):
            await suite.run(step)
    finally:
        await A.store.delete_user_threads(USER_ID)       # never leave test chats behind
        await A.store.close()
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
