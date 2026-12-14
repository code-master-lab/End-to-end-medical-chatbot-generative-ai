# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TEST 09 — AUTHENTICATION (login, Google, ownership, delete account) ║
# ║  Offline, free. Needs:  pip install httpx                            ║
# ╚══════════════════════════════════════════════════════════════════════╝
#
# PURPOSE
#   Proves the login system is correct AND hard to abuse. It uses your real
#   app.py, real hashing, real cookies, real stores (RAM). Only Groq, Pinecone,
#   PageIndex and Google are faked (see tests/_helpers.py).
#
# THE BUILDING BLOCKS (tested alone, fast)
#   - passwords are stored as Argon2 hashes, never plain; wrong/overlong passwords fail
#   - the login token: valid one works; forged, expired, wrong-key and
#     "alg: none" tokens are all rejected
#   - email / password rules
#   - the "too many attempts" limiter (with a fake clock)
#   - a missing or short JWT_SECRET stops the app from starting
#
# GUESTS AND MEMBERS INSIDE THE PIPELINE
#   - guest chats stay in RAM only and never reach the main (database) store
#   - member chats are saved in the main store with the user as owner
#   - a member cannot read or write another member's chat, even knowing its id
#
# THE WEB API (tested like a browser does, with cookies)
#   Accounts   signup, duplicate email (any letter case), weak password, bad email
#   Cookie     HttpOnly + SameSite=Lax; the page can never read it; a tampered cookie = guest
#   Login      right password ok; wrong password and unknown email give the SAME message
#   Brute force  5 wrong tries lock the account/IP for a while, even for the right password
#   Logout     really ends the login
#   Chats      guest chats are NOT saved; member chats are saved, listed, readable, deletable
#   Ownership  user B cannot read, delete or write into user A's chat
#   Delete account  needs DELETE (+ password); removes the user AND all their chats
#   Google     new user, returning user, refuses to merge into a password account,
#              never merges into an existing password account (pre-hijacking protection),
#              unverified email rejected, bad credential rejected, not-configured = 503
#
# WHY IT MATTERS
#   Auth bugs are silent: everything "works" until someone else reads your data.
#   Every check here is one way that could happen.
#
# IF THE LOGIN FILES ARE NOT IN YOUR PROJECT YET (src/auth.py, src/auth_routes.py, src/user_store.py)
#   this file prints SKIPPED and stops with exit code 3 (run_all.py shows SKIP, not FAIL).
#   That is fine while login is OFF.
#
# HOW TO RUN (from the project ROOT folder):
#   pip install httpx
#   python tests/test_09_auth.py
# ════════════════════════════════════════════════════════════════════════

import asyncio
import dataclasses
import os
import sys
import time

from _helpers import PROJECT_ROOT, Suite, expect, import_app_with_fakes, reset_stats

try:
    from fastapi.testclient import TestClient
except Exception:
    print("Please run:  pip install httpx")
    sys.exit(1)

# ── skip politely if the login files or libraries are not installed yet ──
_missing = [p for p in ("src/auth.py", "src/auth_routes.py", "src/user_store.py") if not (PROJECT_ROOT / p).exists()]
for _lib in ("argon2", "jwt", "google.oauth2.id_token"):
    try:
        __import__(_lib)
    except ImportError:
        _missing.append(f"library {_lib} (run: pip install -r requirements.txt)")
if _missing:
    print("SKIPPED test_09: the login part is not installed yet. Missing: " + ", ".join(_missing))
    print("This is fine while login is OFF. Add the login files and libraries, then run this test again.")
    sys.exit(3)

import jwt

A = import_app_with_fakes()
from src import auth                                   # noqa: E402  (after the app, same module objects)
from src.auth import AuthSettings, SlidingWindowLimiter   # noqa: E402

suite = Suite("TEST 09 — AUTHENTICATION")
PASSWORD = "Tr0ub4dor&3xyz"
SETTINGS = AuthSettings(jwt_secret="s" * 40)
_counter = [0]


def email(label="user"):
    _counter[0] += 1
    return f"{label}{_counter[0]}@example.com"


def client():
    return TestClient(A.app)


def fresh_limiters():
    """Without this, the tests themselves would hit the 'too many signups' limit (10 per hour per address)."""
    A.auth_service.signup_limiter = SlidingWindowLimiter(max_events=10, window_seconds=3600)
    A.auth_service.login_limiter = SlidingWindowLimiter(max_events=5, window_seconds=900)


def signup(c, address=None, password=PASSWORD):
    address = address or email()
    response = c.post("/auth/signup", json={"email": address, "password": password})
    return address, response


def chat(c, text, session):
    return c.post("/get", data={"msg": text, "mode": "fast", "session_id": session})


def user_id_of(address):
    return asyncio.run(A.user_store.get_by_email(address))["user_id"]


# ════════════════ BUILDING BLOCKS ════════════════
async def passwords_are_hashed_not_stored():
    """A password is stored as an Argon2 hash (never plain), with a different salt every time"""
    first, second = await auth.hash_password(PASSWORD), await auth.hash_password(PASSWORD)
    expect(first.startswith("$argon2") and PASSWORD not in first, "not an argon2 hash")
    expect(first != second, "two hashes of the same password are identical (no salt)")


async def password_checking_is_correct():
    """Right password passes; wrong, empty, overlong and missing-account all fail"""
    stored = await auth.hash_password(PASSWORD)
    expect(await auth.verify_password(PASSWORD, stored) is True, "right password rejected")
    expect(await auth.verify_password("wrong-password", stored) is False, "wrong password accepted")
    expect(await auth.verify_password("", stored) is False, "empty password accepted")
    expect(await auth.verify_password("x" * 500, stored) is False, "overlong password accepted")
    expect(await auth.verify_password(PASSWORD, None) is False, "a missing account accepted a password")
    expect(await auth.verify_password(PASSWORD, "not-a-hash") is False, "a broken hash accepted a password")


async def tokens_roundtrip():
    """A fresh login token returns the same user id"""
    token = auth.create_access_token("user-123", SETTINGS)
    expect(auth.decode_access_token(token, SETTINGS) == "user-123", "token did not round-trip")


async def bad_tokens_are_rejected():
    """Forged, expired, wrong-key, 'alg none' and garbage tokens are all rejected"""
    good = auth.create_access_token("user-123", SETTINGS)
    tampered = good[:-3] + ("AAA" if not good.endswith("AAA") else "BBB")
    expired = auth.create_access_token("user-123", SETTINGS, now=time.time() - 10 * 24 * 3600)
    other_key = auth.create_access_token("user-123", AuthSettings(jwt_secret="o" * 40))
    alg_none = jwt.encode({"sub": "user-123", "exp": int(time.time()) + 600}, key=None, algorithm="none")
    no_subject = jwt.encode({"exp": int(time.time()) + 600}, SETTINGS.jwt_secret, algorithm="HS256")
    for name, token in [("tampered", tampered), ("expired", expired), ("wrong key", other_key),
                        ("alg none", alg_none), ("no subject", no_subject), ("garbage", "not.a.token"), ("empty", "")]:
        expect(auth.decode_access_token(token, SETTINGS) is None, f"a {name} token was accepted")


async def input_rules():
    """Email and password rules accept good input and reject bad input"""
    expect(auth.normalize_email("  A@B.Com ") == "a@b.com", "email not normalised")
    for good in ("a@b.co", "first.last@mail.example.org"):
        expect(auth.is_valid_email(good), f"rejected valid email {good}")
    for bad in ("", "no-at-sign", "a@b", "a b@c.de", "@c.de", "a@" + "x" * 260 + ".com"):
        expect(not auth.is_valid_email(bad), f"accepted bad email {bad!r}")
    expect(auth.validate_password(PASSWORD, "a@b.co") is None, "rejected a good password")
    for bad in ("short1", "x" * 200, "aaaaaaaaaa", "a@b.co"):
        expect(auth.validate_password(bad, "a@b.co") is not None, f"accepted bad password {bad[:12]!r}")


async def limiter_blocks_and_recovers():
    """Limiter: blocks after N events, frees up after the window, can be reset"""
    now = [0.0]
    limiter = SlidingWindowLimiter(max_events=3, window_seconds=60, clock=lambda: now[0])
    for _ in range(3):
        expect(not limiter.is_blocked("k"), "blocked too early")
        limiter.record("k")
    expect(limiter.is_blocked("k"), "not blocked after 3 events")
    expect(not limiter.is_blocked("other"), "one key blocked another")
    now[0] = 61
    expect(not limiter.is_blocked("k"), "still blocked after the window")
    for _ in range(3):
        limiter.record("k")
    limiter.reset("k")
    expect(not limiter.is_blocked("k"), "reset did not clear")


async def short_secret_stops_startup():
    """A missing or short JWT_SECRET stops the app from starting"""
    original = os.environ.get("JWT_SECRET")
    try:
        for bad in ("", "short"):
            os.environ["JWT_SECRET"] = bad
            try:
                AuthSettings.from_env()
            except EnvironmentError:
                continue
            raise AssertionError(f"JWT_SECRET={bad!r} was accepted")
    finally:
        os.environ["JWT_SECRET"] = original


# ════════════════ WEB API ════════════════
def signup_logs_you_in_and_hides_secrets():
    """Signup creates the account, logs in, and never returns the hash"""
    c = client()
    address, response = signup(c)
    expect(response.status_code == 200, f"{response.status_code} {response.text}")
    body = response.json()["user"]
    expect(body["email"] == address and body["has_password"] is True, f"user: {body}")
    expect("hash" not in response.text.lower() and PASSWORD not in response.text, "secret data in the response")
    me = c.get("/auth/me").json()["user"]
    expect(me and me["email"] == address, "not logged in after signup")


def cookie_is_httponly_and_samesite():
    """The login cookie is HttpOnly + SameSite=Lax (JavaScript cannot read it, other sites cannot use it)"""
    c = client()
    _, response = signup(c)
    cookie = response.headers["set-cookie"].lower()
    expect(auth.COOKIE_NAME in cookie, "cookie name missing")
    expect("httponly" in cookie, "cookie is not HttpOnly")
    expect("samesite=lax" in cookie, "cookie is not SameSite=Lax")
    expect("path=/" in cookie, "cookie path missing")


def secure_flag_follows_the_setting():
    """With COOKIE_SECURE=true the cookie carries the Secure flag (for https on Render)"""
    original = A.auth_service.settings
    A.auth_service.settings = dataclasses.replace(original, cookie_secure=True)
    try:
        _, response = signup(client())
    finally:
        A.auth_service.settings = original
    expect("secure" in response.headers["set-cookie"].lower().replace("samesite", ""), "Secure flag missing")


def duplicate_email_is_refused_in_any_case():
    """The same email cannot sign up twice (even with different letter case)"""
    address, _ = signup(client())
    _, response = signup(client(), address.upper())
    expect(response.status_code == 409, f"expected 409, got {response.status_code}")


def bad_signups_are_refused():
    """Weak password and invalid email are refused with a clear message"""
    _, weak = signup(client(), password="short")
    expect(weak.status_code == 400 and "8 characters" in weak.json()["detail"], weak.text)
    _, bad = signup(client(), address="not-an-email")
    expect(bad.status_code == 400, f"expected 400, got {bad.status_code}")


def login_works_and_failures_look_identical():
    """Right password logs in; wrong password and unknown email give the SAME message"""
    address, _ = signup(client())
    ok = client().post("/auth/login", json={"email": address.upper(), "password": PASSWORD})
    expect(ok.status_code == 200, f"login failed: {ok.text}")
    wrong = client().post("/auth/login", json={"email": address, "password": "not-the-password"})
    unknown = client().post("/auth/login", json={"email": email("nobody"), "password": PASSWORD})
    expect(wrong.status_code == unknown.status_code == 401, f"{wrong.status_code}/{unknown.status_code}")
    expect(wrong.json() == unknown.json(), "the two failures reveal whether the account exists")


def too_many_wrong_passwords_lock_login():
    """5 wrong passwords lock login for a while, even for the right password"""
    address, _ = signup(client())
    c = client()
    for _ in range(5):
        c.post("/auth/login", json={"email": address, "password": "wrong-password"})
    locked = c.post("/auth/login", json={"email": address, "password": PASSWORD})
    expect(locked.status_code == 429, f"expected 429, got {locked.status_code}")
    expect("retry-after" in {k.lower() for k in locked.headers}, "Retry-After header missing")


def logout_ends_the_login():
    """Logout really ends the login"""
    c = client()
    signup(c)
    expect(c.post("/auth/logout").json() == {"ok": True}, "logout failed")
    expect(c.get("/auth/me").json()["user"] is None, "still logged in after logout")


def tampered_cookie_means_guest():
    """A forged or broken cookie is treated as a guest"""
    c = client()
    c.cookies.set(auth.COOKIE_NAME, "forged.cookie.value")
    expect(c.get("/auth/me").json()["user"] is None, "a forged cookie logged someone in")
    expect(c.get("/chats").status_code == 401, "a forged cookie reached /chats")


def guest_chats_are_not_saved():
    """A guest can chat, nothing is saved, and /chats needs login"""
    c = client()
    response = chat(c, "guest question", "guest-session-1")
    expect(response.status_code == 200 and response.json()["saved"] is False, response.text)
    expect(c.get("/chats").status_code == 401, "/chats open to guests")
    expect(all("guest-session-1" not in t for t in A.store._data), "a guest chat reached the main store")


def member_chats_are_saved_listed_and_readable():
    """A member's chat is saved, listed with a title, and readable"""
    c = client()
    signup(c)
    response = chat(c, "What is caffeine?", "member-chat-1")
    expect(response.json()["saved"] is True, response.text)
    chat(c, "And for kids?", "member-chat-1")
    listing = c.get("/chats").json()["chats"]
    expect(len(listing) == 1 and listing[0]["thread_id"] == "member-chat-1", f"listing: {listing}")
    expect(listing[0]["title"] == "What is caffeine?", f"title: {listing[0]['title']!r}")
    messages = c.get("/chats/member-chat-1").json()["messages"]
    expect(len(messages) == 4 and messages[0]["role"] == "user", f"messages: {messages}")


def users_cannot_touch_each_others_chats():
    """User B cannot read, delete or write into user A's chat"""
    a, b = client(), client()
    signup(a)
    signup(b)
    chat(a, "A's private question", "a-private-chat")
    expect(b.get("/chats/a-private-chat").status_code == 404, "B could read A's chat")
    expect(b.delete("/chats/a-private-chat").status_code == 404, "B could delete A's chat")
    answer = chat(b, "B tries to join", "a-private-chat").json()["answer"]
    expect("history=0" in answer, f"B received A's history: {answer}")
    messages = a.get("/chats/a-private-chat").json()["messages"]
    expect(len(messages) == 2 and "B tries" not in str(messages), f"B wrote into A's chat: {messages}")
    expect(b.get("/chats").json()["chats"] == [], "B's list shows A's chat")


def member_can_delete_own_chat():
    """A member can delete their own chat"""
    c = client()
    signup(c)
    chat(c, "to be deleted", "delete-me")
    expect(c.delete("/chats/delete-me").json() == {"deleted": True}, "delete failed")
    expect(c.get("/chats/delete-me").status_code == 404, "chat still readable")
    expect(c.delete("/chats/delete-me").status_code == 404, "second delete should be 404")
    expect(c.get("/chats/bad id!").status_code == 404, "invalid id not rejected")


def delete_account_removes_user_and_all_chats():
    """Delete Account needs DELETE (+ password) and removes the user AND all their chats"""
    c = client()
    address, _ = signup(c)
    uid = user_id_of(address)
    chat(c, "chat one", "acct-1")
    chat(c, "chat two", "acct-2")
    other = client()
    signup(other)
    chat(other, "somebody else's chat", "other-1")

    expect(c.post("/auth/delete-account", json={"confirm": "nope", "password": PASSWORD}).status_code == 400, "no DELETE accepted")
    expect(c.post("/auth/delete-account", json={"confirm": "DELETE", "password": "wrong"}).status_code == 403, "wrong password accepted")
    expect(c.post("/auth/delete-account", json={"confirm": "DELETE"}).status_code == 403, "missing password accepted")
    expect(asyncio.run(A.store.list_threads(uid)) != [], "chats vanished before confirmation")

    done = c.post("/auth/delete-account", json={"confirm": "DELETE", "password": PASSWORD})
    expect(done.status_code == 200 and done.json() == {"deleted": True, "deleted_chats": 2}, done.text)
    expect(asyncio.run(A.store.list_threads(uid)) == [], "chats survived account deletion")
    expect(asyncio.run(A.user_store.get_by_email(address)) is None, "the user record survived")
    expect(c.get("/auth/me").json()["user"] is None, "the old cookie still works")
    expect(client().post("/auth/login", json={"email": address, "password": PASSWORD}).status_code == 401, "login works after deletion")
    expect(len(other.get("/chats").json()["chats"]) == 1, "another user's chat was deleted")


def signup_is_rate_limited():
    """Too many signups from one address are blocked"""
    original = A.auth_service.signup_limiter
    A.auth_service.signup_limiter = SlidingWindowLimiter(max_events=2, window_seconds=60)
    try:
        codes = [signup(client())[1].status_code for _ in range(3)]
    finally:
        A.auth_service.signup_limiter = original
    expect(codes == [200, 200, 429], f"status codes: {codes}")


# ════════════════ GOOGLE ════════════════
class FakeGoogle:
    """Replaces the real Google check, so no internet is needed. Set .claims or .fail before each call."""
    claims: dict = {}
    fail = False

    async def __call__(self, credential, client_id):
        if self.fail or credential == "bad":
            raise ValueError("invalid token")
        return dict(self.claims)


GOOGLE = FakeGoogle()


def with_google(test):
    def wrapper():
        original = auth.verify_google_credential
        auth.verify_google_credential = GOOGLE
        GOOGLE.fail = False
        try:
            test()
        finally:
            auth.verify_google_credential = original
    wrapper.__doc__ = test.__doc__
    wrapper.__name__ = test.__name__
    return wrapper


def google_login(c, credential="good"):
    return c.post("/auth/google", json={"credential": credential})


@with_google
def google_creates_a_new_account():
    """Google sign-in creates a new account without a password, and logs in"""
    GOOGLE.claims = {"sub": "g-1001", "email": "New.Person@Gmail.com", "email_verified": True, "name": "New Person"}
    c = client()
    response = google_login(c)
    expect(response.status_code == 200, response.text)
    user = response.json()["user"]
    expect(user["email"] == "new.person@gmail.com" and user["has_password"] is False and user["has_google"], f"user: {user}")
    expect(c.get("/auth/me").json()["user"]["email"] == "new.person@gmail.com", "not logged in")
    expect(client().post("/auth/login", json={"email": "new.person@gmail.com", "password": PASSWORD}).status_code == 401,
           "a Google-only account accepted a password login")


@with_google
def google_returning_user_gets_the_same_account():
    """Signing in with Google twice gives the same account (no duplicates)"""
    GOOGLE.claims = {"sub": "g-2002", "email": "returning@gmail.com", "email_verified": True}
    google_login(client())
    google_login(client())
    users = [u for u in A.user_store._users.values() if u["email"] == "returning@gmail.com"]
    expect(len(users) == 1, f"{len(users)} accounts for one Google user")


@with_google
def google_never_merges_into_a_password_account():
    """SECURITY: Google sign-in does NOT take over an existing password account (pre-hijacking protection)"""
    # An attacker registers the victim's email with the attacker's password. Because signup does not verify
    # email yet, the victim later signing in with Google must NOT land inside that attacker-controlled account.
    address, _ = signup(client(), "victim@example.com")
    GOOGLE.claims = {"sub": "g-3003", "email": address, "email_verified": True}
    response = google_login(client())
    expect(response.status_code == 409, f"expected 409, got {response.status_code}: {response.text}")
    expect("log in with your password" in response.json()["detail"].lower(), response.text)
    stored = asyncio.run(A.user_store.get_by_email(address))
    expect(stored["google_sub"] is None, "the Google identity was attached to the password account")
    expect(sum(1 for u in A.user_store._users.values() if u["email"] == address) == 1, "a duplicate account was created")
    expect(client().post("/auth/login", json={"email": address, "password": PASSWORD}).status_code == 200,
           "the password login stopped working")


@with_google
def google_rejects_unverified_and_invalid():
    """Unverified Google email, bad credential and a second Google identity on the same email are rejected"""
    GOOGLE.claims = {"sub": "g-4004", "email": "unverified@gmail.com", "email_verified": False}
    expect(google_login(client()).status_code == 401, "an unverified email was accepted")
    expect(google_login(client(), "bad").status_code == 401, "a bad credential was accepted")
    GOOGLE.claims = {"sub": "g-5005-first", "email": "twoaccounts@gmail.com", "email_verified": True}
    google_login(client())
    GOOGLE.claims = {"sub": "g-5005-second", "email": "twoaccounts@gmail.com", "email_verified": True}
    expect(google_login(client()).status_code == 409, "a second Google identity took over the account")


def google_not_configured_is_503():
    """Without GOOGLE_CLIENT_ID the Google route says 'not configured'"""
    original = A.auth_service.settings
    A.auth_service.settings = dataclasses.replace(original, google_client_id=None)
    try:
        expect(google_login(client()).status_code == 503, "should be 503")
        expect(client().get("/auth/config").json()["google_client_id"] is None, "config should be null")
    finally:
        A.auth_service.settings = original


def config_exposes_the_google_client_id():
    """/auth/config gives the page the Google client id (it is public by design)"""
    expect(client().get("/auth/config").json()["google_client_id"] == "fake-client-id.apps.googleusercontent.com", "wrong id")


async def guests_stay_in_ram_members_go_to_the_main_store():
    """Guest chats never reach the main store; member chats do, with the user as owner"""
    reset_stats()
    await A.rag_pipeline("guest question", mode="fast", thread_id="g-1")
    await A.rag_pipeline("member question", mode="fast", thread_id="u-1", user_id="user-A")
    expect(await A.store.get_history("g-1") == [] and await A.store.get_history("g-1", user_id="user-A") == [],
           "a guest chat leaked into the main (database) store")
    expect(len(await A.guest_store.get_history("g-1")) == 2, "the guest chat was not kept in guest RAM")
    expect(len(await A.store.get_history("u-1", user_id="user-A")) == 2, "the member chat was not saved")
    expect(await A.guest_store.get_history("u-1") == [], "a member chat leaked into guest RAM")


async def members_cannot_use_each_others_chats():
    """Member B cannot read or write member A's chat, even knowing its id"""
    reset_stats()
    await A.rag_pipeline("A's private question", mode="fast", thread_id="shared-id", user_id="user-A")
    answer = await A.rag_pipeline("B tries A's chat", mode="fast", thread_id="shared-id", user_id="user-B")
    expect("history=0" in answer, f"B saw A's history: {answer}")
    stored = await A.store.get_history("shared-id", user_id="user-A")
    expect(len(stored) == 2 and "B tries" not in " ".join(m["content"] for m in stored), "B wrote into A's chat")


async def run_unit_tests():
    suite.section("Building blocks (passwords, tokens, rules, limiter)")
    for test in (passwords_are_hashed_not_stored, password_checking_is_correct, tokens_roundtrip,
                 bad_tokens_are_rejected, input_rules, limiter_blocks_and_recovers, short_secret_stops_startup):
        await suite.run(test)
    suite.section("Guests and members inside the pipeline")
    for test in (guests_stay_in_ram_members_go_to_the_main_store, members_cannot_use_each_others_chats):
        await suite.run(test)


def main() -> int:
    reset_stats()
    asyncio.run(run_unit_tests())
    api_sections = [
        ("Accounts and the login cookie", (signup_logs_you_in_and_hides_secrets, cookie_is_httponly_and_samesite,
                                           secure_flag_follows_the_setting, duplicate_email_is_refused_in_any_case,
                                           bad_signups_are_refused)),
        ("Login, brute force, logout", (login_works_and_failures_look_identical, too_many_wrong_passwords_lock_login,
                                        logout_ends_the_login, tampered_cookie_means_guest, signup_is_rate_limited)),
        ("Chats: guests, members and ownership", (guest_chats_are_not_saved, member_chats_are_saved_listed_and_readable,
                                                  users_cannot_touch_each_others_chats, member_can_delete_own_chat)),
        ("Delete account", (delete_account_removes_user_and_all_chats,)),
        ("Google sign-in (Google itself is faked)", (google_creates_a_new_account, google_returning_user_gets_the_same_account,
                                                     google_never_merges_into_a_password_account,
                                                     google_rejects_unverified_and_invalid, google_not_configured_is_503,
                                                     config_exposes_the_google_client_id)),
    ]
    for title, tests in api_sections:
        suite.section(title)
        for test in tests:
            fresh_limiters()                 # every test starts with clean "too many attempts" counters
            suite.run_sync(test)
    return suite.finish()


if __name__ == "__main__":
    sys.exit(main())
