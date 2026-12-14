# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 07 — THE WEB API (the URLs the browser talks to)               ║
# ║  Offline, free. Needs:  pip install httpx                            ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Tests MediBot the way a browser does: by sending real HTTP requests to your
#   real FastAPI app (in memory, no server needed). Fake services stand in for
#   Groq / Pinecone / PageIndex, so it is free and gives the same result always.
#
# LOGIN: runs with the login switch OFF (the simple mode), so it works without any login files.
#
# WHY THIS FILE MATTERS FOR AUTHENTICATION
#   When we add login, the URLs will change (for example /get will need a token).
#   Run this file BEFORE and AFTER adding login: every FAIL shows you exactly
#   which behaviour changed. It is your safety net for that big change.
#
# WHAT IT CHECKS
#   - GET /            the chat page loads and contains the session_id code
#   - GET /health      returns {"status": "ok"} (Render uses this)
#   - GET /favicon.ico redirects to the real icon
#   - GET /static/...  CSS and favicon files are served
#   - POST /get        answers with JSON {"answer": "...", "saved": true}  (login OFF: every chat with a chat id is saved)
#   - POST /get        blank message -> friendly message; unknown mode -> fast
#   - POST /get        very long text, emoji and Hindi text are accepted
#   - memory through HTTP: same session_id = remembers, different = does not
#   - 8 users chatting at the same moment never get each other's answers
#   - wrong method (GET /get) -> 405; unknown URL -> 404
#
# HOW TO RUN (from the project ROOT folder):
#   pip install httpx
#   python tests/test_07_api_endpoints.py
# ════════════════════════════════════════════════════════════════════════

import sys
from concurrent.futures import ThreadPoolExecutor

from _helpers import STATS, Suite, expect, import_app_with_fakes, reset_stats

try:
    from fastapi.testclient import TestClient
except Exception:                                    # httpx not installed
    print("Please run:  pip install httpx")
    sys.exit(1)

A = import_app_with_fakes(auth=False)           # login OFF: the simple mode
suite = Suite("TEST 07 — WEB API")
CLIENT = None


def post(message, mode="fast", session="api-1", client=None):
    data = {"msg": message, "mode": mode}
    if session is not None:
        data["session_id"] = session
    return (client or CLIENT).post("/get", data=data)


# ── pages and files ─────────────────────────────────────────────────────
def home_page_loads():
    """GET / loads the chat page and it contains the session_id code"""
    response = CLIENT.get("/")
    expect(response.status_code == 200, f"status {response.status_code}")
    expect("MediBot" in response.text, "page text is missing")
    expect("session_id" in response.text, "chat.html does not send session_id")


def health_check_works():
    """GET /health returns {'status': 'ok'}"""
    response = CLIENT.get("/health")
    expect(response.status_code == 200 and response.json() == {"status": "ok"}, response.text)


def favicon_redirects():
    """GET /favicon.ico redirects to /static/favicon.svg"""
    response = CLIENT.get("/favicon.ico", follow_redirects=False)
    expect(response.status_code in (302, 307), f"status {response.status_code}")
    expect(response.headers["location"].endswith("/static/favicon.svg"), response.headers.get("location"))


def static_files_are_served():
    """CSS and favicon files are served from /static"""
    for path in ("/static/style.css", "/static/favicon.svg"):
        expect(CLIENT.get(path).status_code == 200, f"{path} was not served")


# ── the chat endpoint ───────────────────────────────────────────────────
def chat_endpoint_returns_json_answer():
    """POST /get answers with JSON {'answer': '...', 'saved': true}"""
    response = post("What is caffeine?")
    expect(response.status_code == 200, f"status {response.status_code}")
    body = response.json()
    expect(set(body) == {"answer", "saved"} and isinstance(body["answer"], str) and body["answer"], f"body: {body}")
    expect(body["saved"] is True, "with login OFF a chat that has a chat id must report saved=True")


def blank_message_gets_a_friendly_reply():
    """A blank message gets a friendly reply, not an error"""
    for blank in ("", "   "):
        response = post(blank)
        expect(response.status_code == 200, f"status {response.status_code}")
        expect("valid medical question" in response.json()["answer"], response.text)


def unknown_mode_falls_back_to_fast():
    """An unknown mode name falls back to fast"""
    answer = post("What is caffeine?", mode="banana", session="api-mode").json()["answer"]
    expect("pinecone=True" in answer, answer)


def very_long_and_unusual_text_is_accepted():
    """20,000 characters, emoji and Hindi text are accepted"""
    for text in ("x" * 20000, "बुखार के लक्षण क्या हैं? 🌡️"):
        response = post(text, session="api-text")
        expect(response.status_code == 200 and response.json()["answer"], f"failed for {text[:20]!r}")


def memory_works_through_http():
    """Same session_id remembers; a different session_id does not"""
    post("What is caffeine?", session="mem-A")
    second = post("And for children?", session="mem-A").json()["answer"]
    other = post("And for children?", session="mem-B").json()["answer"]
    expect("history=2" in second, f"same session should remember: {second}")
    expect("history=0" in other, f"different session should not: {other}")


def eight_users_at_once_never_mix():
    """8 users chatting at the same moment never get each other's answers"""
    def one_user(number):
        from fastapi.testclient import TestClient as Client
        client = Client(A.app)
        response = post(f"unique question number {number}", session=f"user-{number}", client=client)
        return number, response.json()["answer"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one_user, range(8)))
    for number, answer in results:
        expect(f"unique question number {number}" in answer, f"user {number} got: {answer!r}")


def wrong_method_and_unknown_url():
    """GET /get gives 405 and an unknown URL gives 404"""
    expect(CLIENT.get("/get").status_code == 405, "GET /get should be 405")
    expect(CLIENT.get("/no-such-page").status_code == 404, "unknown URL should be 404")


def main() -> int:
    global CLIENT
    reset_stats()
    with TestClient(A.app) as client:               # 'with' also runs startup and shutdown (lifespan)
        CLIENT = client
        suite.section("Pages and files")
        for test in (home_page_loads, health_check_works, favicon_redirects, static_files_are_served):
            suite.run_sync(test)
        suite.section("The chat endpoint  POST /get")
        for test in (chat_endpoint_returns_json_answer, blank_message_gets_a_friendly_reply,
                     unknown_mode_falls_back_to_fast, very_long_and_unusual_text_is_accepted,
                     memory_works_through_http, eight_users_at_once_never_mix):
            suite.run_sync(test)
        suite.section("Wrong requests")
        suite.run_sync(wrong_method_and_unknown_url)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(main())
