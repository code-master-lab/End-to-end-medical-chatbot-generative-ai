# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 10 — THE APP WITH THE LOGIN SWITCH OFF  (offline, free)        ║
# ║  Needs:  pip install httpx                                           ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   While you are still learning and testing, you run MediBot with
#   AUTH_ENABLED=false (the default). This file proves that mode is correct:
#   the app works, saves chats, and does not need ANY of the login code.
#
# WHAT IT CHECKS (with AUTH_ENABLED=false and NO JWT_SECRET at all)
#   - the app starts without a JWT_SECRET
#   - the login files and libraries are never even loaded
#   - the page tells the browser "login is off" (so the Log in button is hidden)
#   - the login and chat-list addresses do not exist (404)
#   - chats ARE saved in the main store (MongoDB when you set MONGODB_URI),
#     because with login off there are no "guests": everybody is saved
#   - memory (follow-ups) works through the website's address
#   - different chat ids still never mix
#   - the web page, health check and static files still work
#
# HOW TO RUN (from the project ROOT folder):
#   pip install httpx
#   python tests/test_10_auth_off.py
# ════════════════════════════════════════════════════════════════════════

import asyncio
import sys

from _helpers import STATS, Suite, expect, import_app_with_fakes, reset_stats

try:
    from fastapi.testclient import TestClient
except Exception:
    print("Please run:  pip install httpx")
    sys.exit(1)

A = import_app_with_fakes(auth=False)          # login switch OFF, no JWT_SECRET
suite = Suite("TEST 10 — LOGIN SWITCH OFF")
CLIENT = None


def post(message, session="off-1", mode="fast"):
    return CLIENT.post("/get", data={"msg": message, "mode": mode, "session_id": session})


def app_starts_without_a_secret():
    """The app starts with login OFF and no JWT_SECRET"""
    expect(A.AUTH_ENABLED is False, "AUTH_ENABLED should be False")
    expect(A.auth_service is None and A.user_store is None, "login objects were built although login is OFF")


def login_code_is_never_loaded():
    """With login OFF, the login files are not even imported"""
    loaded = [name for name in ("src.auth", "src.auth_routes", "src.user_store") if name in sys.modules]
    expect(not loaded, f"these login modules were imported: {loaded}")


def page_says_login_is_off():
    """/auth/config says login is off, /auth/me says nobody is logged in"""
    expect(CLIENT.get("/auth/config").json() == {"auth_enabled": False, "google_client_id": None}, "wrong config")
    expect(CLIENT.get("/auth/me").json() == {"user": None}, "wrong /auth/me")


def login_addresses_do_not_exist():
    """Signup, login, chat list and delete-account addresses do not exist (404)"""
    for method, path in (("post", "/auth/signup"), ("post", "/auth/login"), ("post", "/auth/google"),
                         ("get", "/chats"), ("post", "/auth/delete-account")):
        status = CLIENT.request(method.upper(), path).status_code
        expect(status in (404, 405), f"{method.upper()} {path} answered {status} (should not exist)")


def everyones_chat_is_saved_in_the_main_store():
    """With login OFF every chat is saved in the main store (not the guest RAM store)"""
    reset_stats()
    response = post("What is caffeine?", "off-save")
    expect(response.json()["saved"] is True, f"saved should be True: {response.text}")
    stored = asyncio.run(A.store.get_history("off-save"))
    expect(len(stored) == 2, f"main store has {len(stored)} messages, expected 2")
    expect(asyncio.run(A.guest_store.get_history("off-save")) == [], "the chat went to the guest store")


def memory_works_through_http():
    """Follow-up questions remember the chat; another chat id starts empty"""
    reset_stats()
    post("What is caffeine?", "off-mem-A")
    second = post("And for children?", "off-mem-A").json()["answer"]
    other = post("And for children?", "off-mem-B").json()["answer"]
    expect("history=2" in second, f"same chat should remember: {second}")
    expect("history=0" in other, f"another chat must not: {other}")


def no_chat_id_means_not_saved():
    """Without a chat id nothing is remembered or saved (saved = false)"""
    response = CLIENT.post("/get", data={"msg": "hello", "mode": "fast"})
    expect(response.status_code == 200 and response.json()["saved"] is False, response.text)


def page_and_files_still_work():
    """The chat page, health check and static files still work"""
    expect(CLIENT.get("/").status_code == 200, "chat page failed")
    expect(CLIENT.get("/health").json() == {"status": "ok"}, "health failed")
    expect(CLIENT.get("/static/style.css").status_code == 200, "css failed")


def main() -> int:
    global CLIENT
    reset_stats()
    with TestClient(A.app) as client:
        CLIENT = client
        suite.section("Starting without login")
        for test in (app_starts_without_a_secret, login_code_is_never_loaded):
            suite.run_sync(test)
        suite.section("What the browser sees")
        for test in (page_says_login_is_off, login_addresses_do_not_exist, page_and_files_still_work):
            suite.run_sync(test)
        suite.section("Chatting (everybody is saved, because there is no login)")
        for test in (everyones_chat_is_saved_in_the_main_store, memory_works_through_http, no_chat_id_means_not_saved):
            suite.run_sync(test)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(main())
