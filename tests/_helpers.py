# ╔══════════════════════════════════════════════════════════════════════╗
# ║  tests/_helpers.py — shared tools used by every test file            ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# This file is NOT a test. It has no "test_" in its name on purpose, so it is
# never run by itself. Every numbered test file imports it.
#
# WHAT IS INSIDE
#   1. bootstrap()        stands in the project root, loads .env, fixes imports.
#   2. Suite              prints PASS / FAIL / SKIP lines and a final summary.
#   3. FAKE services      pretend Groq, Pinecone and PageIndex (no internet,
#                         no cost). They also COUNT how often they were used,
#                         so a test can prove "the follow-up did not search".
#   4. import_app_with_fakes() / import_real_app()
#                         load your real app.py either with the fakes (offline
#                         tests) or with your real keys (live tests).
#
# WHY FAKES ARE SAFE
#   The fakes replace ONLY the three outside services. Everything that is YOUR
#   code (app.py, router, prompts, memory store, helper.py) still runs for real.
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── colours (green = good, red = bad, yellow = look at this) ────────────
if os.name == "nt":
    os.system("")                       # switches on ANSI colours in old Windows consoles
_COLOR = sys.stdout.isatty()


def _paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def green(text):  return _paint("32", text)
def red(text):    return _paint("31", text)
def yellow(text): return _paint("33", text)
def dim(text):    return _paint("2", text)


# ── tiny assertion helpers ──────────────────────────────────────────────
class SkipTest(Exception):
    """Raise this inside a test to say 'not applicable here' (counted as SKIP, not FAIL)."""


def expect(condition, message="check failed"):
    """Like `assert`, but always active and with a readable message."""
    if not condition:
        raise AssertionError(message)


# ── project bootstrap ───────────────────────────────────────────────────
def bootstrap():
    """Make `from src...` imports work, stand in the project root, load .env."""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(PROJECT_ROOT)              # app.py serves ./frontend_part, so the folder matters
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")  # never overrides values that are already set


# ── the Suite: runs tests and prints results ────────────────────────────
class Suite:
    def __init__(self, title: str):
        self.title = title
        self.passed = self.failed = self.skipped = self.warnings = 0
        print("\n" + "=" * 72)
        print(title)
        print("=" * 72)

    def section(self, name: str):
        print(f"\n-- {name} --")

    def info(self, message: str):
        print(dim(f"        {message}"))

    def warn(self, message: str):
        self.warnings += 1
        print(yellow(f"  WARN  {message}"))

    def skip(self, message: str):
        self.skipped += 1
        print(yellow(f"  SKIP  {message}"))

    def fail(self, label: str, message: str):
        self.failed += 1
        print(red(f"  FAIL  {label}"))
        print(red(f"        -> {message}"))

    @staticmethod
    def _label(fn) -> str:
        doc = (fn.__doc__ or fn.__name__.replace("_", " ")).strip()
        return doc.splitlines()[0]

    def _record(self, fn, started, error):
        label = self._label(fn)
        if error is None:
            self.passed += 1
            print(green("  PASS  ") + f"{label} " + dim(f"({time.perf_counter() - started:.2f}s)"))
        elif isinstance(error, SkipTest):
            self.skipped += 1
            print(yellow(f"  SKIP  {label}  ({error})"))
        else:
            self.fail(label, f"{type(error).__name__}: {error}")

    async def run(self, fn, *args):
        """Run one test (async or normal function)."""
        started = time.perf_counter()
        try:
            result = fn(*args)
            if asyncio.iscoroutine(result):
                await result
        except Exception as error:
            self._record(fn, started, error)
        else:
            self._record(fn, started, None)

    def run_sync(self, fn, *args):
        """Run one normal (non-async) test."""
        started = time.perf_counter()
        try:
            fn(*args)
        except Exception as error:
            self._record(fn, started, error)
        else:
            self._record(fn, started, None)

    def finish(self) -> int:
        line = f"{self.passed} passed, {self.failed} failed, {self.skipped} skipped, {self.warnings} warnings"
        print("\n" + (red(line) if self.failed else green(line)) + "\n")
        return 1 if self.failed else 0


# ════════════════════════════════════════════════════════════════════════
# FAKE SERVICES (used by the offline tests)
# ════════════════════════════════════════════════════════════════════════
# STATS is a scoreboard the fakes write to. Tests read it to prove behaviour:
#   pinecone_calls / pageindex_calls  how many searches really happened
#   router_calls                      how many times the Tier-2 LLM classifier ran
#   answer_calls                      how many times the answer model ran
#   answer_history_lens               for every answer: how many history messages it received
#   last_history                      the exact history texts of the latest answer call
#   last_context_flags                (pinecone text present?, pageindex text present?)
STATS: dict = {}


def reset_stats():
    STATS.clear()
    STATS.update(
        pinecone_calls=0, pageindex_calls=0, router_calls=0, answer_calls=0,
        answer_history_lens=[], last_history=[], last_context_flags=(False, False),
    )


def _build_fakes():
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class FakeGroq(BaseChatModel):
        """Pretends to be Groq. Answers instantly, never uses the internet."""
        api_key: Any = None
        model: str = ""
        temperature: float = 0

        @property
        def _llm_type(self):
            return "fake-groq"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            system_text = " ".join(str(m.content) for m in messages if m.type == "system")
            others = [m for m in messages if m.type != "system"]
            question = str(others[-1].content)
            history = others[:-1]

            if "query router" in system_text:                    # the Tier-2 classifier is calling
                STATS["router_calls"] += 1
                words = question.lower()
                is_history = any(w in words for w in ("summarize", "shorter", "simpler", "repeat"))
                text = "HISTORY" if is_history else "NEW"
            else:                                                # the real answer model is calling
                STATS["answer_calls"] += 1
                STATS["answer_history_lens"].append(len(history))
                STATS["last_history"] = [str(m.content) for m in history]
                flags = ("pineconeCHUNK" in system_text, "PAGEINDEXpassage" in system_text)
                STATS["last_context_flags"] = flags
                text = (f"FAKE-ANSWER to: {question} | history={len(history)} "
                        f"| pinecone={flags[0]} | pageindex={flags[1]}")
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    class FakeIndex:
        def search_records(self, namespace, query, fields):
            STATS["pinecone_calls"] += 1
            hit = SimpleNamespace(fields={"text": f"pineconeCHUNK about {query['inputs']['text']}"})
            return SimpleNamespace(result=SimpleNamespace(hits=[hit]))

    class FakePinecone:
        def __init__(self, api_key=None):
            pass

        def Index(self, name=None, host=None):
            return FakeIndex()

    class FakePageIndex:
        def __init__(self, api_key=None):
            pass

        def is_retrieval_ready(self, doc_id):
            return True

        def submit_query(self, doc_id, query, thinking=True):
            STATS["pageindex_calls"] += 1
            return {"retrieval_id": "fake-retrieval"}

        def get_retrieval(self, retrieval_id):
            return {"status": "completed", "retrieved_nodes": [{"relevant_content": "PAGEINDEXpassage"}]}

    return FakeGroq, FakePinecone, FakePageIndex


def import_app_with_fakes(auth: bool = True):
    """
    Import YOUR real app.py, but with fake Groq / Pinecone / PageIndex and the RAM stores.
    auth=True  -> the login switch is ON  (AUTH_ENABLED=true, with a test JWT_SECRET)
    auth=False -> the login switch is OFF (AUTH_ENABLED=false, and NO JWT_SECRET at all)
    """
    # Fake keys are set FIRST, so .env can never override them (your real keys stay unused).
    os.environ.update(PINECONE_API_KEY="fake", GROQ_API_KEY="fake", PAGEINDEX_API_KEY="fake")
    os.environ["MONGODB_URI"] = ""      # empty on purpose -> app.py falls back to the RAM stores
    os.environ["AUTH_ENABLED"] = "true" if auth else "false"
    os.environ["JWT_SECRET"] = ("test-secret-" + "x" * 40) if auth else ""     # login signing key (tests only)
    os.environ["COOKIE_SECURE"] = "false"                         # tests talk plain http, so the cookie must not be Secure-only
    os.environ["GOOGLE_CLIENT_ID"] = "fake-client-id.apps.googleusercontent.com" if auth else ""
    os.environ["TRUST_PROXY"] = "false"
    import langchain_groq, pageindex, pinecone
    FakeGroq, FakePinecone, FakePageIndex = _build_fakes()
    langchain_groq.ChatGroq = FakeGroq
    pinecone.Pinecone = FakePinecone
    pageindex.PageIndexClient = FakePageIndex
    reset_stats()
    bootstrap()
    import app
    return app


def import_real_app(collection: str = "threads_live_test"):
    """Import YOUR real app.py with your REAL keys (live tests). Chats go to a separate test collection."""
    os.environ["MONGODB_COLLECTION"] = collection      # BEFORE the import, so real chats stay untouched
    bootstrap()
    import app
    return app
