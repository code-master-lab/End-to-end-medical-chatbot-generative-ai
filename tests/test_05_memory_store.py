# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 05 — CHAT STORAGE: RAM, MongoDB AND DELETING                   ║
# ║  Free. RAM always runs. MongoDB runs only if MONGODB_URI is set.     ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Proves that src/memory_store.py keeps chats correctly, and that chats can
#   be DELETED (one chat, or every chat of a user for "Delete Account").
#   The SAME checks run on both storages, because the app must behave
#   identically whether history is in RAM or in MongoDB.
#
# WHAT IT CHECKS (on RAM, then on MongoDB)
#   - save and read messages, in the right order
#   - "limit" returns only the newest N messages
#   - chats do not mix; an unknown chat is simply empty
#   - clear() empties a chat, and the chat still works afterwards
#   - the size cap keeps only the newest messages
#   - 10 saves at the same moment are all kept (this is the async test)
#   - Hindi/Marathi/emoji text is stored and read back unchanged
#   - OWNERSHIP: another user (or a guest) can NOT read, write, clear or delete your chat
#   - list_threads() gives a user their own chats, newest first, titled by the first question
#   - the guest RAM store forgets its oldest chat when full
#   - delete_thread() removes exactly one chat
#   - delete_user_threads() removes ALL chats of one user and nobody else's
#   - delete_user_threads("") refuses to run (it must never wipe anonymous chats)
#   MongoDB only:
#   - a brand-new connection sees the data (= it is stored in MongoDB, not RAM)
#   - user_id and updated_at are really written into the document
#   - the unique index on thread_id and the index on user_id exist
#
# SAFETY: MongoDB tests use their own collection ("threads_test"), never your
# real "threads". Test chats are named "test-..." and removed at the end.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_05_memory_store.py
# If the MongoDB connection fails, the password in MONGODB_URI is wrong or the
# Atlas network access list blocks your IP.
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys
import uuid

from _helpers import Suite, bootstrap, expect

bootstrap()

from src.memory_store import InMemoryConversationStore, MongoConversationStore, ThreadAccessError

TEST_COLLECTION = os.getenv("MONGODB_TEST_COLLECTION", "threads_test")
suite = Suite("TEST 05 — CHAT STORAGE")


def new_id(prefix="test"):
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ── tests that run on BOTH storages ─────────────────────────────────────
async def saves_and_reads_in_order(store):
    """Messages are saved and read back in the right order"""
    t = new_id()
    await store.append(t, "user", "hi")
    await store.append(t, "assistant", "hello")
    expect(await store.get_history(t) == [{"role": "user", "content": "hi"},
                                          {"role": "assistant", "content": "hello"}], "wrong content or order")


async def limit_returns_only_the_newest(store):
    """limit=2 returns only the last two messages"""
    t = new_id()
    for i in range(6):
        await store.append(t, "user", f"m{i}")
    got = [m["content"] for m in await store.get_history(t, limit=2)]
    expect(got == ["m4", "m5"], f"got {got}")


async def chats_do_not_mix(store):
    """Two chats never see each other's messages"""
    a, b = new_id(), new_id()
    await store.append(a, "user", "only in A")
    expect(await store.get_history(b) == [], "chat B saw chat A's message")


async def unknown_chat_is_empty(store):
    """Reading a chat that never existed gives an empty list"""
    expect(await store.get_history(new_id("test-never")) == [], "should be empty")


async def clear_empties_but_chat_keeps_working(store):
    """clear() empties a chat; new messages still work afterwards"""
    t = new_id()
    await store.append(t, "user", "x")
    await store.clear(t)
    expect(await store.get_history(t) == [], "not empty after clear")
    await store.append(t, "user", "after clear")
    expect([m["content"] for m in await store.get_history(t)] == ["after clear"], "chat broke after clear")


async def size_cap_keeps_the_newest(store):
    """Size cap: only the newest messages are kept"""
    t = new_id()
    original = store.MAX_STORED_MESSAGES
    store.MAX_STORED_MESSAGES = 5
    try:
        for i in range(8):
            await store.append(t, "user", f"m{i}")
        got = [m["content"] for m in await store.get_history(t)]
    finally:
        store.MAX_STORED_MESSAGES = original
    expect(got == ["m3", "m4", "m5", "m6", "m7"], f"got {got}")


async def simultaneous_saves_are_all_kept(store):
    """10 saves at the same moment are all kept (async safety)"""
    t = new_id()
    await asyncio.gather(*[store.append(t, "user", f"c{i}") for i in range(10)])
    got = await store.get_history(t)
    expect(len(got) == 10 and {m["content"] for m in got} == {f"c{i}" for i in range(10)}, f"got {len(got)} messages")
    if isinstance(store, MongoConversationStore):
        count = await store._col().count_documents({"thread_id": t})
        expect(count == 1, f"expected 1 thread document, found {count}")


async def unicode_text_survives(store):
    """Hindi, Marathi and emoji text is stored and read back unchanged"""
    t = new_id()
    texts = ["मधुमेह के लक्षण क्या हैं?", "ताप म्हणजे काय?", "Fever 🌡️ and ‘quotes’ — dash"]
    for text in texts:
        await store.append(t, "user", text)
    expect([m["content"] for m in await store.get_history(t)] == texts, "text was changed in storage")


async def delete_thread_removes_only_that_chat(store):
    """delete_thread() removes exactly one chat"""
    keep, drop = new_id(), new_id()
    await store.append(keep, "user", "keep me")
    await store.append(drop, "user", "delete me")
    expect(await store.delete_thread(drop) is True, "should return True for an existing chat")
    expect(await store.get_history(drop) == [], "chat still readable after delete")
    expect(await store.delete_thread(drop) is False, "second delete should return False")
    expect(len(await store.get_history(keep)) == 1, "the other chat was damaged")
    if isinstance(store, MongoConversationStore):
        expect(await store._col().count_documents({"thread_id": drop}) == 0, "document still in MongoDB")


async def delete_account_removes_only_that_users_chats(store):
    """delete_user_threads() removes ALL chats of one user and nobody else's"""
    alice, bob = new_id("test-user-alice"), new_id("test-user-bob")
    a1, a2, a3, b1, anon = (new_id() for _ in range(5))
    for thread, owner in [(a1, alice), (a2, alice), (a3, alice), (b1, bob), (anon, None)]:
        await store.append(thread, "user", f"chat of {owner}", user_id=owner)
    deleted = await store.delete_user_threads(alice)
    expect(deleted == 3, f"expected 3 deleted, got {deleted}")
    for thread in (a1, a2, a3):
        expect(await store.get_history(thread, user_id=alice) == [], "an Alice chat survived")
    expect(len(await store.get_history(b1, user_id=bob)) == 1, "Bob's chat was deleted by mistake")
    expect(len(await store.get_history(anon)) == 1, "the guest chat was deleted by mistake")
    expect(await store.delete_user_threads(alice) == 0, "second delete should find nothing")


async def delete_account_refuses_empty_user_id(store):
    """delete_user_threads('') refuses (must never wipe anonymous chats)"""
    anon = new_id()
    await store.append(anon, "user", "anonymous chat")
    for bad in ("", None):
        try:
            await store.delete_user_threads(bad)
        except ValueError:
            continue
        raise AssertionError(f"delete_user_threads({bad!r}) should raise ValueError")
    expect(len(await store.get_history(anon)) == 1, "an anonymous chat was deleted")


async def owners_are_enforced(store):
    """Another user or a guest can NOT read, write, clear or delete someone's chat"""
    t, alice, bob = new_id(), new_id("test-user-alice"), new_id("test-user-bob")
    await store.append(t, "user", "alice's secret", user_id=alice)
    expect(await store.get_history(t, user_id=bob) == [], "Bob could read Alice's chat")
    expect(await store.get_history(t) == [], "a guest could read Alice's chat")
    for intruder in (bob, None):
        try:
            await store.append(t, "user", "intruder", user_id=intruder)
        except ThreadAccessError:
            continue
        raise AssertionError(f"{intruder!r} could write into Alice's chat")
    await store.clear(t, user_id=bob)
    expect(await store.delete_thread(t, user_id=bob) is False, "Bob could delete Alice's chat")
    got = await store.get_history(t, user_id=alice)
    expect([m["content"] for m in got] == ["alice's secret"], f"Alice's chat was damaged: {got}")


async def guest_chats_are_unreachable_for_members(store):
    """A chat without an owner (guest) cannot be taken over by a logged-in user"""
    t, bob = new_id(), new_id("test-user-bob")
    await store.append(t, "user", "guest text")
    expect(await store.get_history(t, user_id=bob) == [], "a member could read a guest chat")
    try:
        await store.append(t, "user", "takeover", user_id=bob)
    except ThreadAccessError:
        return
    raise AssertionError("a member could write into a guest chat")


async def simultaneous_first_messages_by_an_owner(store):
    """10 simultaneous first messages by a logged-in user: all kept, one chat"""
    t, alice = new_id(), new_id("test-user-alice")
    await asyncio.gather(*[store.append(t, "user", f"c{i}", user_id=alice) for i in range(10)])
    got = await store.get_history(t, user_id=alice)
    expect(len(got) == 10, f"kept {len(got)} of 10 messages")
    if isinstance(store, MongoConversationStore):
        expect(await store._col().count_documents({"thread_id": t}) == 1, "more than one document for one chat")


async def list_threads_newest_first_with_titles(store):
    """list_threads: own chats only, newest first, titled by the first question"""
    alice, bob = new_id("test-user-alice"), new_id("test-user-bob")
    c1, c2, c3, other = new_id(), new_id(), new_id(), new_id()
    await store.append(c1, "user", "first chat question", user_id=alice)
    await store.append(c2, "user", "second chat question", user_id=alice)
    await store.append(other, "user", "bob's chat", user_id=bob)
    await asyncio.sleep(0.01)
    await store.append(c1, "assistant", "reply", user_id=alice)          # c1 becomes the newest
    listed = await store.list_threads(alice)
    expect([t["thread_id"] for t in listed] == [c1, c2], f"order/content wrong: {[t['thread_id'] for t in listed]}")
    expect(listed[0]["title"] == "first chat question", f"title: {listed[0]['title']!r}")
    expect(listed[0]["updated_at"] is not None, "updated_at missing")
    expect(await store.list_threads(new_id("test-user-nobody")) == [], "a stranger got a list")
    try:
        await store.list_threads("")
    except ValueError:
        return
    raise AssertionError("list_threads('') should raise ValueError")


BOTH = [saves_and_reads_in_order, limit_returns_only_the_newest, chats_do_not_mix, unknown_chat_is_empty,
        clear_empties_but_chat_keeps_working, size_cap_keeps_the_newest, simultaneous_saves_are_all_kept,
        simultaneous_first_messages_by_an_owner, owners_are_enforced, guest_chats_are_unreachable_for_members,
        list_threads_newest_first_with_titles,
        unicode_text_survives, delete_thread_removes_only_that_chat,
        delete_account_removes_only_that_users_chats, delete_account_refuses_empty_user_id]


# ── MongoDB-only tests ──────────────────────────────────────────────────
async def data_really_lives_in_mongodb(store):
    """A brand-new connection sees the data (= stored in MongoDB, not RAM)"""
    t = new_id()
    await store.append(t, "user", "remember me")
    other = MongoConversationStore(store._uri, store._db_name, store._collection_name)
    try:
        got = await other.get_history(t)
    finally:
        await other.close()
    expect([m["content"] for m in got] == ["remember me"], f"new connection saw: {got}")


async def owner_and_time_are_written(store):
    """user_id and updated_at are written into the MongoDB document"""
    t, owner = new_id(), new_id("test-user")
    await store.append(t, "user", "hello", user_id=owner)
    doc = await store._col().find_one({"thread_id": t})
    expect(doc and doc.get("user_id") == owner, f"user_id missing in document: {doc}")
    expect(doc.get("updated_at") is not None, "updated_at missing")


async def indexes_exist(store):
    """Indexes exist: unique thread_id and user_id"""
    keys = [v["key"] for v in (await store._col().index_information()).values()]
    expect([("thread_id", 1)] in keys, f"thread_id index missing: {keys}")
    expect(any(k and k[0] == ("user_id", 1) for k in keys), f"user_id index missing: {keys}")


MONGO_ONLY = [data_really_lives_in_mongodb, owner_and_time_are_written, indexes_exist]


async def guest_store_forgets_the_oldest_chat():
    """RAM guest store: when full, the least recently used chat is dropped"""
    guest = InMemoryConversationStore(max_threads=2)
    await guest.append("g1", "user", "one")
    await guest.append("g2", "user", "two")
    await guest.append("g1", "user", "one again")          # g1 is now more recent than g2
    await guest.append("g3", "user", "three")              # over the limit: g2 must go
    expect(await guest.get_history("g2") == [], "g2 should have been dropped")
    expect(len(await guest.get_history("g1")) == 2 and len(await guest.get_history("g3")) == 1, "wrong chat dropped")


async def main() -> int:
    suite.section("RAM storage")
    ram = InMemoryConversationStore()
    for test in BOTH:
        await suite.run(test, ram)
    await suite.run(guest_store_forgets_the_oldest_chat)

    uri = os.getenv("MONGODB_URI")
    if not uri:
        suite.section("MongoDB storage")
        suite.skip("MONGODB_URI is not set in .env")
        return suite.finish()

    expect(TEST_COLLECTION != "threads", "refusing to run tests on the real 'threads' collection")
    db_name = os.getenv("MONGODB_DB_NAME", "medibot")
    suite.section(f"MongoDB storage (db={db_name}, collection={TEST_COLLECTION})")
    mongo = MongoConversationStore(uri, db_name, TEST_COLLECTION)
    try:
        await mongo.setup()
    except Exception as error:
        suite.fail("connect to MongoDB", f"{type(error).__name__}: {error}")
        suite.info("check the password inside MONGODB_URI and the Atlas network access list")
        return suite.finish()
    try:
        for test in BOTH + MONGO_ONLY:
            await suite.run(test, mongo)
    finally:
        await mongo._col().delete_many({"thread_id": {"$regex": "^test-"}})   # remove our test chats
        await mongo.close()
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
