"""One-time, safe migration from Hugging Face vectors to Pinecone embeddings.

Why this exists
---------------
The retired ``medicalbot`` index contains 384-dimensional vectors created by
Hugging Face's ``sentence-transformers/all-MiniLM-L6-v2``. Pinecone's hosted
``llama-text-embed-v2`` model uses a different vector space, so mixing a new
Pinecone query vector with those old vectors would produce invalid retrieval.

This script creates ``medicalbot-integrated``, sends the existing PDF chunks as
plain text, and lets Pinecone embed both documents and future questions. The
old index is deleted only after the new index has uploaded and answered a
verification query, and only when ``--delete-old`` is supplied.
"""

import argparse
import os
import time

from dotenv import load_dotenv
from pinecone import IndexEmbed, Pinecone

from src.helper import load_pdf_file, text_split

OLD_INDEX = "medicalbot"
NEW_INDEX = "medicalbot-integrated"
MODEL = "llama-text-embed-v2"
BATCH_SIZE = 64


def _wait_for_count(index, expected_count: int, timeout_seconds: int = 300) -> None:
    """Wait for eventual indexing before verification or old-index deletion."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        count = index.describe_index_stats().total_vector_count
        print(f"New index contains {count}/{expected_count} records.")
        if count >= expected_count:
            return
        time.sleep(5)
    raise TimeoutError("Pinecone did not finish indexing before the timeout.")


def _records(chunks):
    """Keep the PDF text plus minimal useful page metadata in each record."""
    records = []
    for number, chunk in enumerate(chunks):
        if not chunk.page_content.strip():
            continue
        metadata = chunk.metadata
        records.append(
            {
                "_id": f"gale-medical-{number}",
                "text": chunk.page_content,
                "source": str(metadata.get("source", "")),
                "page": int(metadata.get("page", -1)),
                "page_label": str(metadata.get("page_label", "")),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delete-old",
        action="store_true",
        help="Delete the retired Hugging Face index after successful verification.",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing PINECONE_API_KEY in .env")

    pc = Pinecone(api_key=api_key)
    if pc.has_index(NEW_INDEX):
        raise RuntimeError(
            f"{NEW_INDEX} already exists. Refusing to overwrite an existing index. "
            "Inspect it first, or deliberately delete it in the Pinecone console."
        )

    print("Loading the original PDF from Data/ and preserving its 500-character chunks...")
    chunks = text_split(load_pdf_file("Data"))
    records = _records(chunks)
    if not records:
        raise RuntimeError("No non-empty PDF chunks were produced.")

    print(
        f"Creating {NEW_INDEX} with Pinecone integrated model {MODEL}. "
        "This is a new vector space, so the old Hugging Face vectors are not reused."
    )
    index_model = pc.create_index_for_model(
        name=NEW_INDEX,
        cloud="aws",
        region="us-east-1",
        # Explicit metric keeps this compatible with the project’s Pinecone
        # SDK version, which rejects an omitted metric for model indexes.
        embed=IndexEmbed(model=MODEL, field_map={"text": "text"}, metric="cosine"),
        deletion_protection="enabled",
    )
    index = pc.Index(host=index_model.host)

    print(f"Uploading {len(records)} text records; Pinecone embeds them during upsert.")
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        index.upsert_records(namespace="", records=batch)
        print(f"Uploaded {min(start + len(batch), len(records))}/{len(records)} records.")

    _wait_for_count(index, len(records))

    verification = index.search_records(
        namespace="",
        query={"inputs": {"text": "What are the symptoms of caffeine overdose?"}, "top_k": 3},
        fields=["text", "page", "page_label"],
    )
    hits = getattr(getattr(verification, "result", verification), "hits", [])
    if not hits:
        raise RuntimeError("Verification search returned no hits; old index was not deleted.")
    print("Verification search succeeded. First matching chunk:")
    print((getattr(hits[0], "fields", {}) or {}).get("text", "")[:500])

    if args.delete_old and pc.has_index(OLD_INDEX):
        old_description = pc.describe_index(OLD_INDEX)
        if str(old_description.deletion_protection).lower() == "enabled":
            pc.configure_index(OLD_INDEX, deletion_protection="disabled")
        pc.delete_index(OLD_INDEX)
        print(f"Deleted retired index: {OLD_INDEX}")
    elif not args.delete_old:
        print(f"Kept {OLD_INDEX}; run again with --delete-old after reviewing this result.")

    print(f"Migration complete. Set PINECONE_INDEX_NAME={NEW_INDEX} for the application.")


if __name__ == "__main__":
    main()
