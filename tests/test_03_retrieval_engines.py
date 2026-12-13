# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 03 — THE TWO SEARCH ENGINES (Pinecone + PageIndex)             ║
# ║  LIVE test: calls Pinecone (cheap). PageIndex only with a flag.      ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   MediBot only answers from what the search engines hand it. If retrieval is
#   wrong, even a perfect model gives wrong answers. This file tests retrieval
#   on its own: no model, no memory, no database.
#
# WHAT IT CHECKS
#   Engine 1 — Pinecone (fast, vector search, Pinecone makes the embeddings)
#     - the index exists and really contains records
#     - a medical question returns relevant text (caffeine -> text about caffeine)
#     - top_k works: asking for 1 result gives 1, asking for 5 gives 5
#     - it answers quickly (under 5 seconds)
#     - NONSENSE input still returns something. This is NORMAL for vector search
#       (it always returns the "nearest" text). It is the reason your PROMPT must
#       tell the model to refuse irrelevant context. Test 02 checks that part.
#   Engine 2 — PageIndex (slow, reasons over the document tree)
#     - the document is ready for retrieval
#     - a real question returns text (takes 20-90 seconds)
#     Skipped by default because it is slow. Add the flag to run it.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_03_retrieval_engines.py                    (Pinecone only)
#   python tests/test_03_retrieval_engines.py --with-pageindex   (both engines)
# ════════════════════════════════════════════════════════════════════════

import asyncio
import os
import sys
import time

from _helpers import Suite, SkipTest, bootstrap, expect

bootstrap()

from pageindex import PageIndexClient
from pinecone import Pinecone

from src.helper import _load_doc_id, fetch_pageindex_context, fetch_pinecone_context

WITH_PAGEINDEX = "--with-pageindex" in sys.argv
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medicalbot-integrated")
QUESTION = "What are the symptoms of caffeine overdose?"

suite = Suite("TEST 03 — RETRIEVAL ENGINES")
INDEX = None
PI_CLIENT = None


# ── Engine 1: Pinecone ──────────────────────────────────────────────────
async def pinecone_index_has_records():
    """Pinecone index exists and contains records"""
    stats = await asyncio.to_thread(INDEX.describe_index_stats)
    suite.info(f"index: {INDEX_NAME}   records: {stats.total_vector_count}")
    expect(stats.total_vector_count > 0, "the index is empty, run the migration/upload first")


async def pinecone_returns_relevant_text():
    """A medical question returns text about the topic (caffeine)"""
    context = await fetch_pinecone_context(QUESTION, INDEX, 3)
    suite.info(f"{len(context)} characters returned. Start: {context[:100]!r}")
    expect(context.strip(), "empty result")
    expect("caffeine" in context.lower(), "none of the returned text mentions caffeine, retrieval looks wrong")


async def pinecone_top_k_is_respected():
    """top_k works: asking for 1 gives 1 result, asking for 5 gives 5"""
    for k in (1, 5):
        response = await asyncio.to_thread(
            INDEX.search_records, namespace="",
            query={"inputs": {"text": QUESTION}, "top_k": k}, fields=["text"])
        hits = getattr(getattr(response, "result", response), "hits", [])
        expect(len(hits) == k, f"asked for {k}, got {len(hits)}")


async def pinecone_is_fast():
    """Pinecone answers in under 5 seconds"""
    started = time.perf_counter()
    await fetch_pinecone_context("What is a normal heart rate?", INDEX, 3)
    seconds = time.perf_counter() - started
    suite.info(f"{seconds:.2f}s")
    expect(seconds < 5, f"too slow: {seconds:.1f}s")


async def pinecone_nonsense_still_returns_something():
    """Nonsense input still returns text (normal! the prompt must refuse it)"""
    context = await fetch_pinecone_context("zzxq blorptang flimflam", INDEX, 3)
    suite.info("Vector search always returns the 'nearest' text, even for nonsense.")
    expect(isinstance(context, str), "unexpected type")


# ── Engine 2: PageIndex ─────────────────────────────────────────────────
async def pageindex_document_is_ready():
    """PageIndex document is ready for retrieval"""
    if not WITH_PAGEINDEX:
        raise SkipTest("slow test, add --with-pageindex to run it")
    doc_id = _load_doc_id()
    ready = await asyncio.to_thread(PI_CLIENT.is_retrieval_ready, doc_id)
    expect(ready, f"document {doc_id} is not ready for retrieval")


async def pageindex_returns_text():
    """PageIndex returns text for a real question (20-90 seconds)"""
    if not WITH_PAGEINDEX:
        raise SkipTest("slow test, add --with-pageindex to run it")
    started = time.perf_counter()
    context = await fetch_pageindex_context(QUESTION, PI_CLIENT)
    seconds = time.perf_counter() - started
    suite.info(f"{len(context)} characters in {seconds:.0f}s. Start: {context[:100]!r}")
    expect(context.strip(), "PageIndex returned nothing (timeout, failed job, or document does not cover this)")


async def main() -> int:
    global INDEX, PI_CLIENT
    for key in ("PINECONE_API_KEY", "PAGEINDEX_API_KEY"):
        if not os.getenv(key):
            suite.fail(key, "missing in .env, run test_01_environment.py first")
            return suite.finish()
    INDEX = Pinecone(api_key=os.getenv("PINECONE_API_KEY")).Index(name=INDEX_NAME)
    PI_CLIENT = PageIndexClient(api_key=os.getenv("PAGEINDEX_API_KEY"))

    suite.section("Engine 1: Pinecone (fast vector search)")
    for test in (pinecone_index_has_records, pinecone_returns_relevant_text, pinecone_top_k_is_respected,
                 pinecone_is_fast, pinecone_nonsense_still_returns_something):
        await suite.run(test)

    suite.section("Engine 2: PageIndex (slow, reasons over the document)")
    for test in (pageindex_document_is_ready, pageindex_returns_text):
        await suite.run(test)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
