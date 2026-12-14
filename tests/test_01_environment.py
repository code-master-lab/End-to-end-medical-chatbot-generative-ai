# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 01 — ENVIRONMENT CHECK   (offline, free, takes ~1 second)      ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Answers one question: "Is my computer and my project set up correctly?"
#   Run this FIRST. If this fails, every other test will fail for a boring
#   reason (missing key, wrong file) instead of a real bug.
#
# WHAT IT CHECKS (it never prints a secret value, only "set" or "MISSING")
#   1. .env       the three required keys exist and are not placeholders; JWT_SECRET (login
#                 signing key) is long enough; GOOGLE_CLIENT_ID is flagged if missing;
#                 MONGODB_URI is a real address (not "YOUR_PASSWORD"); the old
#                 names HF_TOKEN / MONGO_URI are flagged.
#   2. Packages   every library the app imports can be imported; pymongo is new
#                 enough for the async client.
#   3. Files      the project folders and files exist.
#   4. Versions   your files are the NEW versions (prompt has history rules,
#                 app.py has router + memory store, chat.html sends session_id).
#   5. Safety     .gitignore protects .env (so keys never reach GitHub).
#
# NO internet calls, NO API cost.
#
# HOW TO RUN (from the project ROOT folder):
#   python tests/test_01_environment.py
#
# IF A TEST FAILS: read the "->" line under FAIL. It says exactly what to fix.
# ════════════════════════════════════════════════════════════════════════

import asyncio
import importlib
import json
import os
import sys

from _helpers import PROJECT_ROOT, Suite, SkipTest, bootstrap, expect

bootstrap()
suite = Suite("TEST 01 — ENVIRONMENT CHECK")

REQUIRED_KEYS = ["PINECONE_API_KEY", "GROQ_API_KEY", "PAGEINDEX_API_KEY"]
AUTH_ON = os.getenv("AUTH_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")   # the login switch


# ── 1. .env ─────────────────────────────────────────────────────────────
def required_keys_are_present():
    """Required keys (Pinecone, Groq, PageIndex) are set in .env"""
    missing = [k for k in REQUIRED_KEYS if not os.getenv(k)]
    expect(not missing, f"missing in .env: {', '.join(missing)}")


def keys_are_not_placeholders():
    """Keys are real values, not placeholders like YOUR_KEY"""
    for key in REQUIRED_KEYS:
        value = (os.getenv(key) or "").upper()
        expect("YOUR_" not in value and "CHANGE" not in value and "XXX" not in value,
               f"{key} still looks like a placeholder")


def mongodb_uri_is_valid_if_set():
    """MONGODB_URI (if set) is a real MongoDB address with a real password"""
    uri = os.getenv("MONGODB_URI", "")
    if not uri:
        suite.warn("MONGODB_URI is empty -> the app will keep history in RAM (lost on restart)")
        return
    expect(uri.startswith(("mongodb://", "mongodb+srv://")), "must start with mongodb:// or mongodb+srv://")
    expect("YOUR_PASSWORD" not in uri, "replace YOUR_PASSWORD in MONGODB_URI with the real password")
    expect("<password>" not in uri.lower(), "replace <password> in MONGODB_URI with the real password")


def login_settings_are_valid():
    """JWT_SECRET is set and long enough (32+ characters) to sign logins safely"""
    if not AUTH_ON:
        raise SkipTest("login is OFF (AUTH_ENABLED is not true), so no JWT_SECRET is needed yet")
    secret = os.getenv("JWT_SECRET", "")
    expect(len(secret) >= 32, 'JWT_SECRET missing or too short. Create one: python -c "import secrets; print(secrets.token_urlsafe(48))"')
    if not os.getenv("GOOGLE_CLIENT_ID"):
        suite.warn("GOOGLE_CLIENT_ID is empty -> the Google sign-in button will be hidden")
    if os.getenv("COOKIE_SECURE", "true").lower() != "true":
        suite.warn("COOKIE_SECURE is not true -> fine on your computer, but it MUST be true on Render (https)")


def old_variable_names_are_gone():
    """No leftovers from the old setup (HF_TOKEN, MONGO_URI)"""
    if os.getenv("HF_TOKEN"):
        suite.warn("HF_TOKEN is still in .env. Hugging Face is no longer used: delete that line.")
    if os.getenv("MONGO_URI") and not os.getenv("MONGODB_URI"):
        raise AssertionError("you set MONGO_URI but the app reads MONGODB_URI (rename it)")


# ── 2. packages ─────────────────────────────────────────────────────────
def packages_can_be_imported():
    """Every library the app needs can be imported"""
    needed = ["fastapi", "uvicorn", "multipart", "dotenv", "langchain_core", "langchain_groq",
              "langchain_community", "langchain_text_splitters", "pinecone", "pageindex", "pymongo"]
    if AUTH_ON:                                    # the login libraries are only needed when login is ON
        needed += ["argon2", "jwt", "google.oauth2.id_token"]
    broken = []
    for name in needed:
        try:
            importlib.import_module(name)
        except Exception as error:
            broken.append(f"{name} ({type(error).__name__})")
    expect(not broken, "cannot import: " + ", ".join(broken) + "   -> run: pip install -r requirements.txt")


def pymongo_has_the_async_client():
    """pymongo is new enough to have AsyncMongoClient (needs 4.13 or newer)"""
    import pymongo
    expect(hasattr(pymongo, "AsyncMongoClient"), f"pymongo {pymongo.version} is too old -> pip install -U 'pymongo>=4.13'")


# ── 3. files ────────────────────────────────────────────────────────────
def project_files_exist():
    """All project files and folders exist"""
    must_exist = [
        "app.py", "requirements.txt", ".env",
        "src/__init__.py", "src/helper.py", "src/prompt.py", "src/router.py", "src/memory_store.py",
        "frontend_part/chat.html", "frontend_part/style.css", "frontend_part/favicon.svg",
        "Data2/medical_doc_id.json",
    ]
    if AUTH_ON:
        must_exist += ["src/user_store.py", "src/auth.py", "src/auth_routes.py"]
    missing = [p for p in must_exist if not (PROJECT_ROOT / p).exists()]
    expect(not missing, "missing: " + ", ".join(missing))


def pageindex_doc_id_is_valid():
    """Data2/medical_doc_id.json contains a doc_id"""
    data = json.loads((PROJECT_ROOT / "Data2" / "medical_doc_id.json").read_text(encoding="utf-8"))
    expect(data.get("doc_id"), "doc_id is empty")


# ── 4. versions ─────────────────────────────────────────────────────────
def _read(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def prompt_py_is_the_new_version():
    """src/prompt.py has the history rules (new version)"""
    expect("HISTORY_RULES" in _read("src/prompt.py"), "this is the OLD prompt.py, replace it with the new one")


def app_py_is_the_new_version():
    """app.py uses the router and the memory store (new version)"""
    text = _read("app.py")
    expect("src.router" in text and "src.memory_store" in text and "session_id" in text,
           "this is the OLD app.py (no router / memory store / session_id), replace it")
    expect("HF_TOKEN" not in text, "app.py still requires HF_TOKEN (old Hugging Face version)")


def chat_html_sends_session_id():
    """chat.html sends session_id with every message (needed for memory)"""
    expect("session_id" in _read("frontend_part/chat.html"), "chat.html does not send session_id, so memory cannot work")


def requirements_has_the_new_libraries():
    """requirements.txt lists pymongo, argon2-cffi, PyJWT and google-auth"""
    text = _read("requirements.txt").lower()
    wanted = ("pymongo", "argon2-cffi", "pyjwt", "google-auth") if AUTH_ON else ("pymongo",)
    missing = [n for n in wanted if n not in text]
    expect(not missing, "add to requirements.txt: " + ", ".join(missing))


# ── 5. safety ───────────────────────────────────────────────────────────
def gitignore_protects_env():
    """.gitignore protects .env (keys never reach GitHub)"""
    path = PROJECT_ROOT / ".gitignore"
    expect(path.exists(), ".gitignore does not exist")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    expect(".env" in lines or ".env*" in lines, "add a line '.env' to .gitignore")


async def main() -> int:
    suite.info(f"Login switch: AUTH_ENABLED is {'ON' if AUTH_ON else 'OFF'} (login checks run only when it is ON)")
    suite.section("1. .env file (values are never printed)")
    for key in REQUIRED_KEYS + ["JWT_SECRET", "MONGODB_URI", "GOOGLE_CLIENT_ID"]:
        suite.info(f"{key}: {'set' if os.getenv(key) else 'MISSING / empty'}")
    for test in (required_keys_are_present, keys_are_not_placeholders, login_settings_are_valid,
                 mongodb_uri_is_valid_if_set, old_variable_names_are_gone):
        await suite.run(test)

    suite.section("2. Python packages")
    suite.info(f"Python {sys.version.split()[0]}")
    for test in (packages_can_be_imported, pymongo_has_the_async_client):
        await suite.run(test)

    suite.section("3. Project files")
    for test in (project_files_exist, pageindex_doc_id_is_valid):
        await suite.run(test)

    suite.section("4. Are these the NEW versions of your files?")
    for test in (prompt_py_is_the_new_version, app_py_is_the_new_version,
                 chat_html_sends_session_id, requirements_has_the_new_libraries):
        await suite.run(test)

    suite.section("5. Safety")
    await suite.run(gitignore_protects_env)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
