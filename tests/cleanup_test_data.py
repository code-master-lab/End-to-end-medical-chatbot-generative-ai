# ╔══════════════════════════════════════════════════════════════════════╗
# ║  CLEAN UP — delete the chats that your tests left in MongoDB         ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   While you test, chats are saved in MongoDB. This small tool lets you SEE them
#   and DELETE them, so your database stays clean.
#
# WHERE THE CHATS LIVE (all inside the database "medibot")
#   threads_test        used by test_05            (the test cleans it itself)
#   threads_live_test   used by test_08            (the test deletes its own chat)
#   threads_cli_test    used by manual_chat.py     (stays until you delete it)
#   threads             the REAL chats of the website (app.py). Never touched
#                       unless you ask with --real.
#
# COMMANDS (run from the project ROOT folder)
#   python tests/cleanup_test_data.py --list            show how many chats are in each place
#   python tests/cleanup_test_data.py                   delete everything in the 3 TEST places
#   python tests/cleanup_test_data.py --thread  ID      delete ONE chat (by its thread id) everywhere
#   python tests/cleanup_test_data.py --real            ALSO delete the real website chats
#                                                       (it asks you to type DELETE first)
#
# It uses the same MongoConversationStore class as the app, so the connection works the same way.
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys

from _helpers import bootstrap

bootstrap()

from src.memory_store import MongoConversationStore

TEST_COLLECTIONS = ["threads_test", "threads_live_test", "threads_cli_test"]


async def main() -> int:
    uri = os.getenv("MONGODB_URI")
    if not uri:
        print("MONGODB_URI is not set in .env, so there is nothing in MongoDB to clean.")
        return 0
    db_name = os.getenv("MONGODB_DB_NAME", "medibot")
    real = os.getenv("MONGODB_COLLECTION", "threads")
    include_real = "--real" in sys.argv

    places = TEST_COLLECTIONS + ([real] if include_real or "--list" in sys.argv or "--thread" in sys.argv else [])
    stores = {name: MongoConversationStore(uri, db_name, name) for name in places}
    try:
        if "--list" in sys.argv:
            print(f"\nChats in MongoDB (database '{db_name}'):")
            for name, store in stores.items():
                label = "REAL website chats" if name == real else "test chats"
                print(f"  {name:20s} {await store._col().count_documents({}):4d}   ({label})")
            return 0

        if "--thread" in sys.argv:
            thread_id = sys.argv[sys.argv.index("--thread") + 1]
            total = 0
            for name, store in stores.items():
                result = await store._col().delete_many({"thread_id": thread_id})
                total += result.deleted_count
                if result.deleted_count:
                    print(f"  deleted from {name}")
            print(f"\nDeleted {total} chat(s) with thread id {thread_id!r}.")
            return 0

        if include_real:
            answer = await asyncio.to_thread(
                input, f"This deletes ALL real website chats in '{real}'. Type DELETE to continue: ")
            if answer.strip() != "DELETE":
                print("Cancelled. Nothing was deleted.")
                return 0
        for name, store in stores.items():
            result = await store._col().delete_many({})
            print(f"  {name:20s} deleted {result.deleted_count} chat(s)")
        print("\nDone.")
        return 0
    finally:
        for store in stores.values():
            await store.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
