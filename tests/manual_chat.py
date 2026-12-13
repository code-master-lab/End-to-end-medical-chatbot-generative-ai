# ╔══════════════════════════════════════════════════════════════════════╗
# ║  MANUAL CHAT — talk to MediBot in your terminal                      ║
# ║  Not an automatic test: YOU type, YOU read the answers.              ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   The numbered tests check things automatically. This one lets you SEE it:
#   chat with the REAL pipeline (the same rag_pipeline() the website calls),
#   then look inside the store to see exactly what was saved.
#   Great for learning and for showing someone how the memory works.
#
# WHAT HAPPENS
#   - It imports your real app.py (real Groq, Pinecone, PageIndex, real store).
#   - History goes to MongoDB if MONGODB_URI is set, otherwise to RAM. The first
#     line it prints tells you which.
#   - Chats are saved in the separate collection "threads_cli_test", with ids
#     starting "cli-", so your real chats are never touched.
#   - It uses your API quota (Groq / Pinecone / PageIndex).
#
# COMMANDS (type them instead of a question)
#   history   show what is stored for this chat RIGHT NOW (read back from the store)
#   newchat   start a fresh chat (new session id, like the New Chat button)
#   reset     empty this chat's messages but keep the chat
#   delete    delete this chat completely from the store
#   exit      quit
#
# TRY THIS:  ask "What is caffeine?" -> type history -> ask "summarize that"
#            -> type history -> type newchat -> ask "what did I ask?" -> delete
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/manual_chat.py            (fast mode)
#   python tests/manual_chat.py hybrid     (or precise)
# ════════════════════════════════════════════════════════════════════════

import asyncio
import sys
import uuid

from _helpers import bootstrap, import_real_app

bootstrap()
A = import_real_app("threads_cli_test")      # separate collection, real chats stay safe


USER_ID = "cli-user"      # chats are saved as if this member were logged in


def new_session():
    return f"cli-{uuid.uuid4().hex[:8]}"


async def show_history(session_id):
    messages = await A.store.get_history(session_id, user_id=USER_ID)
    print(f"  stored in {type(A.store).__name__}: {len(messages)} message(s)")
    for m in messages:
        print(f"    {m['role']:9s} | {m['content'][:70].replace(chr(10), ' ')}")
    print()


async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
    await A.store.setup()                    # on the website this runs at startup

    if isinstance(A.store, A.MongoConversationStore):
        where = f"MongoDB  db={A.MONGODB_DB_NAME}  collection={A.MONGODB_COLLECTION}"
    else:
        where = "RAM (MONGODB_URI is not set: history is lost when this script stops)"
    session_id = new_session()
    print(f"\nManual chat | mode={mode} | session={session_id}\nHistory is stored in: {where}\n")

    try:
        while True:
            query = (await asyncio.to_thread(input, "You: ")).strip()
            command = query.lower()
            if command in ("exit", "quit"):
                break
            if not query:
                continue
            if command == "history":
                await show_history(session_id); continue
            if command == "newchat":
                session_id = new_session()
                print(f"  new chat started: {session_id}\n"); continue
            if command == "reset":
                await A.store.clear(session_id, user_id=USER_ID)
                print("  messages cleared (chat kept)\n"); continue
            if command == "delete":
                print(f"  chat deleted: {await A.store.delete_thread(session_id, user_id=USER_ID)}\n"); continue
            answer = await A.rag_pipeline(query, mode=mode, thread_id=session_id, user_id=USER_ID)
            print(f"\nMediBot: {answer}\n")
    finally:
        await A.store.close()


if __name__ == "__main__":
    asyncio.run(main())
