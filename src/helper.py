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

from huggingface_hub import InferenceClient
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pageindex import PageIndexClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pinecone setup helpers
# ---------------------------------------------------------------------------
# These are used when the original vector-search engine is prepared.

def load_pdf_file(data_folder: str):
    """Load every PDF in ``data_folder``."""
    return DirectoryLoader(data_folder, glob="*.pdf", loader_cls=PyPDFLoader).load()


def text_split(extracted_data):
    """Break loaded PDF pages into overlapping pieces for vector search."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    return splitter.split_documents(extracted_data)


class HFCustomEmbedder:
    """Use Hugging Face to convert text into vectors for Pinecone."""

    def __init__(self):
        self.model = "sentence-transformers/all-MiniLM-L6-v2"
        self.client = InferenceClient(
            provider="hf-inference",
            api_key=os.getenv("HF_TOKEN"),
        )

    def embed_query(self, text):
        data = self.client.feature_extraction(text, model=self.model)
        if hasattr(data, "tolist"):
            data = data.tolist()
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(f"HuggingFace embedding failed: {data['error']}")
        if isinstance(data, list) and data and isinstance(data[0], list):
            return data[0]  # The API sometimes wraps one vector in a list.
        if isinstance(data, list) and data and isinstance(data[0], (int, float)):
            return data
        raise RuntimeError(f"Unexpected HuggingFace embedding response: {data}")

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def get_embeddings():
    """Create the embedder that Pinecone needs."""
    return HFCustomEmbedder()


async def fetch_pinecone_context(query: str, retriever) -> str:
    """Return the Pinecone chunks that are most similar to ``query``."""
    # ``retriever.invoke`` blocks, so run it in a worker thread.
    documents = await asyncio.to_thread(retriever.invoke, query)
    return "\n\n".join(document.page_content for document in documents)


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
