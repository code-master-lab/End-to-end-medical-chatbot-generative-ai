"""Small, reusable helpers for the two document-search engines.

Read this file in two parts:

* Pinecone helpers: turn text into vectors and return similar PDF chunks.
* PageIndex helpers: ask PageIndex to search an already uploaded document,
  wait for its retrieval job, and return the matching text.

This file only retrieves context. It does not write the chatbot's final
answer. app.py passes the returned context and the user's question to the
Groq LLM, which writes the final response.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pageindex import PageIndexClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pinecone setup helpers
# ---------------------------------------------------------------------------
# Pinecone now owns both embedding and vector search.  This deliberately
# replaces the retired Hugging Face Inference API route: it returned HTTP 402
# once that account's hosted-inference credits were exhausted.

def load_pdf_file(data_folder: str):
    """Load every PDF in ``data_folder``."""
    return DirectoryLoader(data_folder, glob="*.pdf", loader_cls=PyPDFLoader).load()


def text_split(extracted_data):
    """Break loaded PDF pages into overlapping pieces for vector search."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    return splitter.split_documents(extracted_data)


async def fetch_pinecone_context(query: str, index, top_k: int = 3) -> str:
    """Return matching PDF chunks using Pinecone's integrated embedding.

    ``medicalbot-integrated`` was built with Pinecone's
    ``llama-text-embed-v2`` model.  Passing plain text here makes Pinecone
    embed the question and search the same model's document vectors, so the
    application neither downloads a model nor calls Hugging Face.
    """
    response = await asyncio.to_thread(
        index.search_records,
        namespace="",
        query={"inputs": {"text": query}, "top_k": top_k},
        fields=["text"],
    )

    result = getattr(response, "result", response)
    hits = getattr(result, "hits", [])
    chunks = []
    for hit in hits:
        fields = getattr(hit, "fields", {}) or {}
        text = fields.get("text")
        if text:
            chunks.append(text)

    return "\n\n".join(chunks)


# ---------------------------------------------------------------------------
# PageIndex configuration
# ---------------------------------------------------------------------------
# ``__file__`` is this file (src/helper.py). Its parent is src/, and the
# parent of src/ is the project root: the folder containing app.py and Data2/.
# This makes the path work even when Python is started from another folder.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOC_ID_PATH = PROJECT_ROOT / "Data2" / "medical_doc_id.json"

# Values come from environment variables loaded from .env by app.py.
RETRIEVAL_POLL_INTERVAL = int(os.getenv("PAGEINDEX_POLL_INTERVAL", "2"))
RETRIEVAL_MAX_WAIT = int(os.getenv("PAGEINDEX_MAX_WAIT", "90"))
PAGEINDEX_THINKING = os.getenv("PAGEINDEX_THINKING", "true").lower() == "true"


def _load_doc_id() -> str:
    """Read the ID of the document that was uploaded to PageIndex once."""
    if not DOC_ID_PATH.exists():
        raise FileNotFoundError(
            f"doc_id file not found at {DOC_ID_PATH}. "
            "Run the PageIndex ingestion notebook first."
        )

    with DOC_ID_PATH.open(encoding="utf-8") as file:
        return json.load(file)["doc_id"]


def _extract_relevant_contents(value) -> list:
    """Find every ``relevant_content`` string in PageIndex's nested result."""
    if isinstance(value, dict):
        contents = [value["relevant_content"]] if value.get("relevant_content") else []
        for child in value.values():
            if isinstance(child, (dict, list)):
                contents.extend(_extract_relevant_contents(child))
        return contents

    if isinstance(value, list):
        contents = []
        for item in value:
            contents.extend(_extract_relevant_contents(item))
        return contents

    return []


async def fetch_pageindex_context(
    query: str,
    pi_client: PageIndexClient,
    doc_id: Optional[str] = None,
) -> str:
    """Return PageIndex text relevant to ``query``.

    PageIndex uses an asynchronous retrieval job. The important calls are:

    1. ``submit_query(...)`` sends only the document ID, question, and
       thinking option to PageIndex. It returns a ``retrieval_id``.
    2. ``get_retrieval(retrieval_id)`` asks PageIndex for that job's state.
    3. When state is ``completed``, ``retrieved_nodes`` contains source text.

    ``completed`` does not mean this function has written a chatbot answer.
    It only means PageIndex has finished finding context. app.py sends that
    context to the LLM to generate the final answer.
    """
    document_id = doc_id or _load_doc_id()
    logger.info("[PageIndex] searching document %s", document_id)

    is_ready = await asyncio.to_thread(pi_client.is_retrieval_ready, document_id)
    if not is_ready:
        logger.warning("[PageIndex] document is not ready for retrieval")
        return ""

    # This is the exact line that sends the user's question to PageIndex.
    submission = await asyncio.to_thread(
        pi_client.submit_query,
        document_id,
        query,
        thinking=PAGEINDEX_THINKING,
    )
    retrieval_id = submission["retrieval_id"]
    logger.info("[PageIndex] retrieval job started: %s", retrieval_id)

    waited_seconds = 0
    while waited_seconds < RETRIEVAL_MAX_WAIT:
        # This is the exact line that asks whether PageIndex has finished.
        result = await asyncio.to_thread(pi_client.get_retrieval, retrieval_id)
        status = result.get("status")
        logger.info(
            "[PageIndex] retrieval %s status=%s after %ss",
            retrieval_id,
            status,
            waited_seconds,
        )

        if status == "completed":
            # This is the exact place where returned PageIndex text is read.
            nodes = result.get("retrieved_nodes", [])
            contents = _extract_relevant_contents(nodes)
            return "\n\n".join(contents)

        if status == "failed":
            logger.warning("[PageIndex] retrieval failed: %s", result)
            return ""

        # The job is still pending/running. Wait without blocking the server,
        # then ask PageIndex for the same retrieval ID again.
        await asyncio.sleep(RETRIEVAL_POLL_INTERVAL)
        waited_seconds += RETRIEVAL_POLL_INTERVAL

    logger.warning("[PageIndex] retrieval timed out after %ss", RETRIEVAL_MAX_WAIT)
    return ""
