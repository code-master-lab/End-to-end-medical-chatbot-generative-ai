# ── IMPORTS ───────────────────────────────────────────────────────────────────

# Standard Library
import asyncio               # lets Pinecone + PageIndex run at the same time (hybrid mode)
import logging                # every status line in the terminal comes from this
import os                     # reads values from the .env file
from contextlib import asynccontextmanager
from typing import Optional

# Third-Party
from dotenv import load_dotenv
load_dotenv()                 # must run before importing src.helper
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from pageindex import PageIndexClient
from pinecone import Pinecone
import uvicorn

# Local
from src.helper import fetch_pinecone_context, fetch_pageindex_context
from src.prompt import SYSTEM_PROMPTS
from src.memory_store import InMemoryConversationStore, MongoConversationStore, ThreadAccessError
from src.router import route_query, build_classifier_chain
# (the login files — user_store, auth, auth_routes — are imported further down, ONLY if AUTH_ENABLED=true)


# ── LOGGING SETUP ─────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logger.info("Imports loaded and logging configured successfully.")


# ── ENV KEYS ──────────────────────────────────────────────────────────────────
# Validated once at startup so a missing key fails immediately with a clear
# message instead of crashing confusingly mid-chat.

PINECONE_API_KEY  = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY")

for key_name, key_val in {
    "PINECONE_API_KEY":  PINECONE_API_KEY,
    "GROQ_API_KEY":      GROQ_API_KEY,
    "PAGEINDEX_API_KEY": PAGEINDEX_API_KEY,
}.items():
    if not key_val:
        raise EnvironmentError(f"Missing required env var: {key_name}")

logger.info("All required environment keys loaded successfully.")
# MONGODB_URI is deliberately NOT required — see the stores block below.


# ── PINECONE (Engine 1) ───────────────────────────────────────────────────────
# Pinecone does the embedding AND the search (llama-text-embed-v2), so there is
# no Hugging Face anywhere. Built once here, reused for every request.

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medicalbot-integrated")
TOP_K_RESULTS       = 3

pc_client      = Pinecone(api_key=PINECONE_API_KEY)
pinecone_index = pc_client.Index(name=PINECONE_INDEX_NAME)
logger.info("Pinecone integrated retriever ready. Index: %s, k=%s", PINECONE_INDEX_NAME, TOP_K_RESULTS)


# ── PAGEINDEX CLIENT (Engine 2) ───────────────────────────────────────────────

pi_client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
logger.info("PageIndex client ready.")


# ── GROQ LLM ──────────────────────────────────────────────────────────────────

MODEL_NAME  = "openai/gpt-oss-120b"
TEMPERATURE = 0.3

llm = ChatGroq(api_key=GROQ_API_KEY, model=MODEL_NAME, temperature=TEMPERATURE)


# ── THE LOGIN SWITCH ──────────────────────────────────────────────────────────
# AUTH_ENABLED=false (default): NO login at all. Everyone is an anonymous visitor and every chat is
#                               saved in the main store (MongoDB if MONGODB_URI is set, else RAM).
# AUTH_ENABLED=true           : login, Google, "My chats", Delete Account. Guests chat in RAM only;
#                               only logged-in members get saved history.
AUTH_ENABLED = os.getenv("AUTH_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


# ── STORES: chats (and accounts, when login is on) ────────────────────────────
#   store        the main chat store. MongoDB if MONGODB_URI is set, else RAM.
#                Login OFF: all chats. Login ON: chats of logged-in members.
#   guest_store  chats of GUESTS when login is ON. Always RAM (never the database) and bounded.
#   user_store   the accounts (email, password hash, Google id). Only exists when login is ON.
# These if/else blocks are the ONLY places that decide where data lives.

MONGODB_URI          = os.getenv("MONGODB_URI")
MONGODB_DB_NAME      = os.getenv("MONGODB_DB_NAME", "medibot")
MONGODB_COLLECTION   = os.getenv("MONGODB_COLLECTION", "threads")          # tests use another one, real chats stay safe
MONGODB_USERS        = os.getenv("MONGODB_USERS_COLLECTION", "users")   # only used when login is ON
MAX_HISTORY_MESSAGES = 20          # the model sees the last 20 messages = last 10 question/answer pairs
GUEST_MAX_CHATS      = 1000        # guest chats kept in RAM; the least recently used is dropped first

if MONGODB_URI:
    store = MongoConversationStore(MONGODB_URI, MONGODB_DB_NAME, MONGODB_COLLECTION)
    logger.info("Chats: MongoDB (db=%s, collection=%s).", MONGODB_DB_NAME, MONGODB_COLLECTION)
else:
    store = InMemoryConversationStore()
    logger.warning("MONGODB_URI not set — chats live in RAM and are lost on restart.")

guest_store = InMemoryConversationStore(max_threads=GUEST_MAX_CHATS)


# ── AUTHENTICATION (only built when AUTH_ENABLED=true) ────────────────────────
# With the switch OFF none of the login code is even loaded, so you do not need the login libraries.

user_store = None
auth_service = None

if AUTH_ENABLED:
    from src.user_store import InMemoryUserStore, MongoUserStore
    from src.auth import AuthSettings
    from src.auth_routes import AuthService

    if MONGODB_URI:
        user_store = MongoUserStore(MONGODB_URI, MONGODB_DB_NAME, MONGODB_USERS)
    else:
        user_store = InMemoryUserStore()
        logger.warning("MONGODB_URI not set — ACCOUNTS live in RAM and are lost on restart.")
    auth_settings = AuthSettings.from_env()        # stops here (with the exact fix) if JWT_SECRET is missing
    auth_service = AuthService(auth_settings, user_store, store)
    logger.info("Authentication is ON (Google sign-in: %s, secure cookie: %s).",
                "on" if auth_settings.google_client_id else "off", auth_settings.cookie_secure)
else:
    logger.info("Authentication is OFF (set AUTH_ENABLED=true in .env to turn it on). "
                "Everyone chats anonymously and every chat is saved under its chat id.")


# ── QUERY ROUTER ──────────────────────────────────────────────────────────────

classifier_chain = build_classifier_chain(llm)
logger.info("Query router ready (Tier 1 keywords + Tier 2 LLM classifier).")


# ── PROMPT TEMPLATES + CHAINS (one per mode, history-aware) ───────────────────

parser = StrOutputParser()

chains = {}
for mode_name, mode_system_prompt in SYSTEM_PROMPTS.items():
    mode_prompt = ChatPromptTemplate.from_messages([
        ("system", mode_system_prompt),                           # this mode's personality + rules
        ("system", "Relevant medical context:\n{context}"),       # retrieved chunks
        MessagesPlaceholder(variable_name="history"),             # recent conversation
        ("human", "{input}"),                                     # the user's question
    ])
    chains[mode_name] = mode_prompt | llm | parser

logger.info("LLM chains ready for modes: %s. Model: %s, temperature: %s",
            list(chains.keys()), MODEL_NAME, TEMPERATURE)


# ── RAG PIPELINE (dual-engine + memory + router) ──────────────────────────────

async def rag_pipeline(query: str, mode: str = "fast", thread_id: str = "", user_id: Optional[str] = None) -> str:
    """
    Flow: load history -> router decides NEW/HISTORY/BOTH -> fetch context
    (unless HISTORY) -> mode's chain writes the answer -> save the exchange.

    thread_id : this chat's id. Empty = answer with NO memory at all.
    user_id   : who is logged in. None = a guest (or anyone, when login is OFF).
                Login OFF : every chat goes to `store`.
                Login ON  : logged-in chats go to `store` (saved, owned by the user);
                            guest chats go to `guest_store` (RAM only, never the database).
    """
    if not query or not query.strip():
        return "Please enter a valid medical question."

    if mode not in chains:
        logger.warning("Unrecognized mode '%s' — falling back to 'fast'.", mode)
        mode = "fast"

    use_memory = bool(thread_id)
    chat_store = store if (user_id or not AUTH_ENABLED) else guest_store
    if not use_memory:
        logger.warning("No session_id received — answering without memory.")

    logger.info("Query received: %s... | mode=%s | thread=%s | %s",
                query[:80], mode, thread_id[:8], "user" if user_id else "guest")

    try:
        # Step 1: load recent history. If the store is down, chat still works (just without memory).
        history_msgs = []
        if use_memory:
            try:
                recent = await chat_store.get_history(thread_id, limit=MAX_HISTORY_MESSAGES, user_id=user_id)
                history_msgs = [
                    HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
                    for m in recent
                ]
            except Exception as error:
                logger.warning("Could not load history (%s) — continuing without it.", error)

        # Step 2: router — does this question need a fresh search?
        route = await route_query(query, history_msgs, len(history_msgs) > 0, classifier_chain)
        logger.info("Router decided: %s", route)

        # Step 3: fetch context — which engine(s) run depends on mode
        if route == "HISTORY":
            context = ""
        elif mode == "precise":
            context = await fetch_pageindex_context(query, pi_client)
        elif mode == "hybrid":
            # gather() starts both at once; total time = the slower one, not the sum
            pinecone_context, pageindex_context = await asyncio.gather(
                fetch_pinecone_context(query, pinecone_index, TOP_K_RESULTS),
                fetch_pageindex_context(query, pi_client),
            )
            context = "\n\n".join(c for c in [pinecone_context, pageindex_context] if c)
        else:  # "fast"
            context = await fetch_pinecone_context(query, pinecone_index, TOP_K_RESULTS)

        logger.info("Context chars: %s | mode=%s | route=%s", len(context), mode, route)

        # Step 4: the mode's chain writes the answer
        answer = await chains[mode].ainvoke({
            "context": context,
            "input":   query,
            "history": history_msgs,
        })

        # Step 5: save the exchange. A save failure must never lose the answer the user already got.
        if use_memory:
            try:
                await chat_store.append(thread_id, "user", query, user_id=user_id)
                await chat_store.append(thread_id, "assistant", answer, user_id=user_id)
            except ThreadAccessError:
                logger.warning("Chat %s belongs to another user — nothing was saved.", thread_id[:8])
            except Exception as error:
                logger.warning("Could not save history (%s).", error)

        logger.info("Answer generated successfully.")
        return answer

    except Exception as error:
        logger.exception("RAG pipeline failed: %s", error)
        return "Sorry, something went wrong. Please try again."


# ── FASTAPI APP ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: connects to MongoDB (if used) so a wrong password
    # shows up in the terminal right away, not on the first chat message.
    for name, backend in (("chat store", store), ("user store", user_store)):
        if backend is None:            # no user store when login is OFF
            continue
        try:
            await backend.setup()
        except Exception as error:
            logger.error("%s setup FAILED: %s — check MONGODB_URI / Atlas access.", name, error)
    yield
    await store.close()          # shutdown: disconnect cleanly
    if user_store is not None:
        await user_store.close()


app = FastAPI(title="MediBot AI", lifespan=lifespan)
if AUTH_ENABLED:
    app.include_router(auth_service.router)           # /auth/... and /chats...
else:
    # Login is OFF: only tell the page so, so it hides the login button.
    @app.get("/auth/config", include_in_schema=False)
    def auth_config_off():
        return {"auth_enabled": False, "google_client_id": None}

    @app.get("/auth/me", include_in_schema=False)
    def auth_me_off():
        return {"user": None}
app.mount("/static", StaticFiles(directory="frontend_part"), name="static")
templates = Jinja2Templates(directory="frontend_part")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="chat.html", context={})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return RedirectResponse(url="/static/favicon.svg")


# Used by the hosting platform (render.yaml healthCheckPath) to confirm the app is alive.
@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


# Receives {msg, mode, session_id} from chat.html, runs the pipeline, returns JSON.
# Works for guests AND logged-in users: the login cookie (if any) decides which.
@app.post("/get")
async def get_bot_response(
    request: Request,
    msg: str = Form(default=""),
    mode: str = Form(default="fast"),
    session_id: str = Form(default=""),   # this IS the thread_id
):
    query = msg.strip()
    thread_id = session_id.strip()
    user = await auth_service.get_current_user(request) if auth_service else None
    user_id = user["user_id"] if user else None
    logger.info("Chat request received: %s... | mode=%s", query[:80], mode)
    answer = await rag_pipeline(query, mode=mode, thread_id=thread_id, user_id=user_id)
    saved = bool(thread_id) and (bool(user_id) or not AUTH_ENABLED)     # was this chat put in the main store?
    return JSONResponse(content={"answer": answer, "saved": saved})


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "127.0.0.1")
    logger.info("Starting FastAPI server at http://%s:%s", host, port)
    uvicorn.run(app, host=host, port=port)
