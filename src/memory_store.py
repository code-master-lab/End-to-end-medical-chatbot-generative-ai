# -------------------------------------------------------------
# src/memory_store.py — where CHAT history lives (RAM or MongoDB)
# -------------------------------------------------------------
# app.py never touches storage directly. It only calls these methods:
#
#     setup() / close()              connect at startup / disconnect at shutdown
#     get_history(thread, limit, user_id)   read a chat
#     append(thread, role, text, user_id)   save one message
#     clear(thread, user_id)         empty a chat but keep it
#     delete_thread(thread, user_id) delete ONE chat completely
#     delete_user_threads(user_id)   delete ALL chats of one user (Delete Account)
#     list_threads(user_id)          the "My chats" list
#
# OWNERSHIP RULE (this is what makes login safe)
#   Every method takes the CALLER's user_id (None = a guest).
#   A chat can only be touched by its owner:
#     - reading someone else's chat returns an empty list (no hint it exists),
#     - writing to someone else's chat raises ThreadAccessError,
#     - deleting / clearing someone else's chat does nothing.
#   A chat created with user_id=None has no owner and is only reachable with
#   user_id=None again. An owned chat is NEVER reachable with None.
#
# STORES
#   InMemoryConversationStore  RAM. Lost on restart. Used for GUEST chats
#                              (so guest chats never reach the database)
#                              and as the fallback when MONGODB_URI is empty.
#   MongoConversationStore     MongoDB Atlas. Used for logged-in users.
# -------------------------------------------------------------

import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TITLE_LENGTH = 60


class ThreadAccessError(Exception):
    """The chat exists but belongs to another user."""


class ConversationStore(ABC):
    """The contract every storage backend must follow."""

    MAX_STORED_MESSAGES = 200      # one chat never keeps more than this many messages

    async def setup(self) -> None:
        return None

    async def close(self) -> None:
        return None

    @abstractmethod
    async def get_history(self, thread_id: str, limit: Optional[int] = None,
                          user_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Messages of this chat, oldest first (only if the caller owns it)."""

    @abstractmethod
    async def append(self, thread_id: str, role: str, content: str, user_id: Optional[str] = None) -> None:
        """Save one message. Raises ThreadAccessError if the chat belongs to someone else."""

    @abstractmethod
    async def clear(self, thread_id: str, user_id: Optional[str] = None) -> None:
        """Empty this chat's messages (the chat stays). Does nothing if the caller is not the owner."""

    @abstractmethod
    async def delete_thread(self, thread_id: str, user_id: Optional[str] = None) -> bool:
        """Delete this chat. True if it existed AND the caller owns it."""

    @abstractmethod
    async def delete_user_threads(self, user_id: str) -> int:
        """Delete EVERY chat owned by user_id. Returns how many."""

    @abstractmethod
    async def list_threads(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """The user's chats, newest first: [{thread_id, title, updated_at}]."""


def _require_user_id(user_id) -> None:
    # An empty user_id must never match "all guest chats".
    if not user_id:
        raise ValueError("user_id is required")


class InMemoryConversationStore(ConversationStore):
    """RAM only. max_threads (optional) keeps memory bounded: the oldest chat is dropped first."""

    def __init__(self, max_threads: Optional[int] = None):
        self._data: "OrderedDict[str, List[Dict[str, str]]]" = OrderedDict()
        self._owners: Dict[str, Optional[str]] = {}
        self._titles: Dict[str, str] = {}
        self._updated: Dict[str, datetime] = {}
        self._max_threads = max_threads

    def _allowed(self, thread_id: str, user_id: Optional[str]) -> bool:
        return self._owners.get(thread_id) == user_id

    def _forget(self, thread_id: str) -> None:
        self._data.pop(thread_id, None)
        self._owners.pop(thread_id, None)
        self._titles.pop(thread_id, None)
        self._updated.pop(thread_id, None)

    async def get_history(self, thread_id, limit=None, user_id=None):
        if thread_id not in self._data or not self._allowed(thread_id, user_id):
            return []
        messages = self._data[thread_id]
        return list(messages[-limit:]) if limit else list(messages)

    async def append(self, thread_id, role, content, user_id=None):
        if thread_id in self._data and not self._allowed(thread_id, user_id):
            raise ThreadAccessError("this chat belongs to another user")
        if thread_id not in self._data:
            self._data[thread_id] = []
            self._owners[thread_id] = user_id
            if role == "user":
                self._titles[thread_id] = content[:TITLE_LENGTH]
        messages = self._data[thread_id]
        messages.append({"role": role, "content": content})
        if len(messages) > self.MAX_STORED_MESSAGES:
            del messages[: len(messages) - self.MAX_STORED_MESSAGES]
        self._updated[thread_id] = datetime.now(timezone.utc)
        self._data.move_to_end(thread_id)
        while self._max_threads and len(self._data) > self._max_threads:
            self._forget(next(iter(self._data)))          # drop the least recently used chat

    async def clear(self, thread_id, user_id=None):
        if thread_id in self._data and self._allowed(thread_id, user_id):
            self._data[thread_id].clear()

    async def delete_thread(self, thread_id, user_id=None):
        if thread_id in self._data and self._allowed(thread_id, user_id):
            self._forget(thread_id)
            return True
        return False

    async def delete_user_threads(self, user_id):
        _require_user_id(user_id)
        owned = [t for t, owner in self._owners.items() if owner == user_id]
        for thread_id in owned:
            self._forget(thread_id)
        return len(owned)

    async def list_threads(self, user_id, limit=50):
        _require_user_id(user_id)
        mine = [t for t, owner in self._owners.items() if owner == user_id]
        mine.sort(key=lambda t: self._updated[t], reverse=True)
        return [{"thread_id": t, "title": self._titles.get(t, "New chat"), "updated_at": self._updated[t]}
                for t in mine[:limit]]


class MongoConversationStore(ConversationStore):
    """
    MongoDB Atlas backend. One document per chat:
        { thread_id, user_id (None for unowned), title, messages: [{role, content}], updated_at }

    Uses PyMongo's built-in async client (AsyncMongoClient); the old "Motor" library is retired.
    Ownership is part of EVERY query filter, so a wrong user simply matches nothing.
    """

    def __init__(self, connection_string: str, db_name: str = "medibot", collection_name: str = "threads"):
        self._uri = connection_string
        self._db_name = db_name
        self._collection_name = collection_name
        self._client = None
        self._collection = None

    def _col(self):
        # Created on first use, inside the running event loop (an async client must live in one loop).
        if self._collection is None:
            from pymongo import AsyncMongoClient
            self._client = AsyncMongoClient(self._uri, serverSelectionTimeoutMS=5000)
            self._collection = self._client[self._db_name][self._collection_name]
        return self._collection

    async def setup(self) -> None:
        col = self._col()
        await self._client.admin.command("ping")                                  # URI + password + network OK?
        await col.create_index("thread_id", unique=True)                           # one document per chat
        await col.create_index([("user_id", 1), ("updated_at", -1)])               # "my chats" + delete-by-user
        logger.info("MongoDB chats ready. db=%s collection=%s", self._db_name, self._collection_name)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
            self._collection = None

    @staticmethod
    def _filter(thread_id: str, user_id: Optional[str]) -> dict:
        # user_id=None matches "no owner" (null or missing). Equality on both fields = ownership check.
        return {"thread_id": thread_id, "user_id": user_id}

    async def get_history(self, thread_id, limit=None, user_id=None):
        projection = {"messages": {"$slice": -limit}} if limit else {"messages": 1}
        doc = await self._col().find_one(self._filter(thread_id, user_id), projection)
        return doc.get("messages", []) if doc else []

    async def append(self, thread_id, role, content, user_id=None):
        from pymongo.errors import DuplicateKeyError
        update: Dict[str, Any] = {
            "$push": {"messages": {"$each": [{"role": role, "content": content}],
                                   "$slice": -self.MAX_STORED_MESSAGES}},
            "$set": {"updated_at": datetime.now(timezone.utc)},
        }
        if role == "user":
            update["$setOnInsert"] = {"title": content[:TITLE_LENGTH]}      # the first question names the chat
        flt = self._filter(thread_id, user_id)
        for attempt in (1, 2):
            try:
                await self._col().update_one(flt, update, upsert=True)
                return
            except DuplicateKeyError:
                # Either two first messages raced (then our own chat exists now: retry once),
                # or the chat belongs to somebody else (then it never matches our filter).
                mine = await self._col().find_one(flt, {"_id": 1})
                if mine is None or attempt == 2:
                    raise ThreadAccessError("this chat belongs to another user")

    async def clear(self, thread_id, user_id=None):
        await self._col().update_one(self._filter(thread_id, user_id), {"$set": {"messages": []}})

    async def delete_thread(self, thread_id, user_id=None):
        result = await self._col().delete_one(self._filter(thread_id, user_id))
        return result.deleted_count == 1

    async def delete_user_threads(self, user_id):
        _require_user_id(user_id)
        result = await self._col().delete_many({"user_id": user_id})
        return result.deleted_count

    async def list_threads(self, user_id, limit=50):
        _require_user_id(user_id)
        cursor = (self._col()
                  .find({"user_id": user_id}, {"_id": 0, "thread_id": 1, "title": 1, "updated_at": 1})
                  .sort("updated_at", -1).limit(limit))
        docs = await cursor.to_list(length=limit)
        return [{"thread_id": d["thread_id"], "title": d.get("title") or "New chat",
                 "updated_at": d.get("updated_at")} for d in docs]
