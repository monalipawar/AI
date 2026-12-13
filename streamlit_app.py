"""Streamlit chat app powered by the Gemini API, with accounts and saved chats.

Streamlit Cloud -> Settings -> Secrets:
    GEMINI_API_KEY = "..."      (AI replies; without it the offline bot answers)
    SUPABASE_URL   = "..."      (accounts + saved chats; without them it's guest-only)
    SUPABASE_KEY   = "..."      (the Supabase *secret* key)
"""

import os
import re
import time

import streamlit as st

try:
    from Chatbot import ChatBot, try_math
except ImportError:
    from chatbot import ChatBot, try_math

try:
    import db  # accounts + saved chats (needs db.py and SUPABASE_* secrets)
except ImportError:
    db = None

MODEL = "gemini-3.8-flash"   # change here if Google renames or retires the model
MAX_TOKENS = 2048            # max length of a reply; too low cuts answers off mid-sentence
HISTORY_LIMIT = 12           # fewer past messages sent = faster replies
SYSTEM_BASE = "You are a friendly, helpful AI assistant in a small web chat app. "
STYLES = {  # Settings -> Reply style
    "Brief": "Keep answers very short: one to three sentences.",
    "Balanced": "Answer directly and briefly (a few sentences) unless the user asks for detail.",
    "Detailed": "Give thorough, well-organized answers with examples where helpful.",
}
SPEEDS = {  # Settings -> Typing speed: (characters per update, seconds between updates)
    "Instant": (10**9, 0.0), "Fast": (8, 0.008), "Normal": (4, 0.015), "Slow": (2, 0.03),
}
GREETING = "Systems online. Ask me anything."
AVATARS = {"user": "🧑‍🚀", "assistant": "🛰️"}
SUGGESTIONS = [
    "Explain black holes simply",
    "Write a short poem about the ocean",
    "Give me 3 healthy dinner ideas",
    "What is 24 * (7 + 5)?",
]

st.set_page_config(page_title="Nova AI", page_icon="🛰️", layout="centered")

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');

:root {
  --bg: #060914;
  --panel: rgba(255, 255, 255, 0.045);
  --panel-border: rgba(140, 160, 255, 0.18);
  --cyan: #38e8ff;
  --violet: #8b5cff;
  --pink: #ff4fd8;
  --text: #e8ecff;
  --muted: #8f9bc7;
}

html, body, .stApp, .stMarkdown, p, label, button, textarea { font-family: 'Inter', system-ui, sans-serif; }
/* Force readable colors even if the viewer's Streamlit theme is light */
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp strong, .stApp em, .stApp td, .stApp th, [data-testid="stMarkdownContainer"] { color: var(--text); }
[data-testid="stChatMessage"], [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong, [data-testid="stChatMessage"] em,
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3 { color: var(--text) !important; }
.stApp a { color: var(--cyan); }
/* Avatar tile: first child of each message */
[data-testid="stChatMessage"] > div:first-child {
  background: rgba(255,255,255,.07) !important; border: 1px solid var(--panel-border); border-radius: 14px !important;
}
/* Keep Streamlit's icon font so icons don't turn into words */
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }

/* Animated aurora background */
.stApp {
  background:
    radial-gradient(900px 500px at 12% -10%, rgba(139, 92, 255, 0.28), transparent 60%),
    radial-gradient(800px 500px at 95% 5%, rgba(56, 232, 255, 0.18), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(255, 79, 216, 0.14), transparent 60%),
    var(--bg);
  background-attachment: fixed;
  color: var(--text);
}

/* Hide default Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 7rem; max-width: 820px; }

/* Hero header */
.hero { text-align: center; margin: 0 0 1.4rem 0; animation: fadeUp .8s ease both; }
.hero h1 {
  font-family: 'Space Grotesk', sans-serif; font-weight: 700;
  font-size: clamp(2.2rem, 6vw, 3.4rem); letter-spacing: -0.02em; margin: 0;
  background: linear-gradient(100deg, var(--cyan), var(--violet), var(--pink), var(--violet), var(--cyan));
  background-size: 200% auto; -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; animation: shimmer 6s linear infinite;
}
.hero p { color: var(--muted); margin: .35rem 0 0 0; font-size: .98rem; }
.pill {
  display: inline-flex; align-items: center; gap: .5rem; margin-top: .9rem;
  padding: .3rem .85rem; border-radius: 999px; font-size: .78rem; color: var(--muted);
  background: var(--panel); border: 1px solid var(--panel-border); backdrop-filter: blur(10px);
}
.dot { width: 8px; height: 8px; border-radius: 50%; background: #3dffa0;
       box-shadow: 0 0 10px #3dffa0; animation: pulse 2s ease-in-out infinite; }
.dot.off { background: #ffb347; box-shadow: 0 0 10px #ffb347; }

/* Chat bubbles: glass cards that fade in */
[data-testid="stChatMessage"] {
  background: var(--panel); border: 1px solid var(--panel-border);
  border-radius: 18px; padding: 1rem 1.15rem; margin-bottom: .9rem;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.28);
  animation: fadeUp .45s cubic-bezier(.2,.8,.2,1) both;
  transition: border-color .25s ease, transform .25s ease;
}
[data-testid="stChatMessage"]:hover { border-color: rgba(56, 232, 255, 0.4); }
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatMessage"] code { color: var(--cyan); background: rgba(56,232,255,.08); border-radius: 6px; }

/* User messages get a violet-to-cyan accent */
[data-testid="stChatMessage"]:has(.user-msg) {
  background: linear-gradient(135deg, rgba(139,92,255,.22), rgba(56,232,255,.08));
  border-color: rgba(139, 92, 255, 0.4);
}
/* The marker itself is invisible and takes no space */
[data-testid="stElementContainer"]:has(.user-msg) { display: none; }

/* Starter prompt chips */
.stButton, [data-testid="stButton"],
[data-testid="stColumn"] [data-testid="stElementContainer"],
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stButton) { width: 100% !important; }
.stButton > button {
  width: 100%; border-radius: 14px; border: 1px solid var(--panel-border);
  background: var(--panel) !important; color: var(--text) !important; padding: .7rem 1rem; font-weight: 500;
  backdrop-filter: blur(10px); transition: all .25s ease;
}
.stButton > button:hover {
  border-color: var(--cyan); color: #fff; transform: translateY(-2px);
  box-shadow: 0 0 0 1px rgba(56,232,255,.35), 0 8px 28px rgba(56,232,255,.18);
}
.stButton > button:active { transform: translateY(0); }

/* Chat input: glowing pill */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stChatInput"] {
  background: rgba(12, 17, 40, 0.85); border: 1px solid var(--panel-border);
  border-radius: 20px; backdrop-filter: blur(16px);
  box-shadow: 0 10px 40px rgba(0,0,0,.45); transition: box-shadow .3s ease, border-color .3s ease;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--violet);
  box-shadow: 0 0 0 1px var(--violet), 0 0 36px rgba(139, 92, 255, 0.45);
}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: rgba(12, 17, 40, 0.92) !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; caret-color: var(--cyan); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInput"] button { background: linear-gradient(135deg, var(--violet), var(--cyan)); border: 0; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: rgba(8, 12, 30, 0.75); border-right: 1px solid var(--panel-border);
  backdrop-filter: blur(18px);
}
.side-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.15rem; margin-bottom: .2rem; color: var(--text); }
.side-sub { color: var(--muted); font-size: .85rem; margin-bottom: 1rem; }
.stButton > button p { color: inherit !important; }

/* Account line, search box, popover/download buttons share the button look */
.acct { color: var(--muted); font-size: .88rem; margin: .9rem 0 .4rem 0; }
.acct b { color: var(--cyan); }
[data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100% !important; }
.stDownloadButton, [data-testid="stPopover"] { width: 100%; }
.stDownloadButton > button, [data-testid="stPopover"] > button, [data-testid="stPopover"] button {
  width: 100%; border-radius: 14px; border: 1px solid var(--panel-border);
  background: var(--panel) !important; color: var(--text) !important; padding: .7rem 1rem;
  font-weight: 500; backdrop-filter: blur(10px); transition: all .25s ease;
}
.stDownloadButton > button:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--cyan); transform: translateY(-2px);
  box-shadow: 0 0 0 1px rgba(56,232,255,.35), 0 8px 28px rgba(56,232,255,.18);
}
.stDownloadButton > button:disabled, .stButton > button:disabled { opacity: .4; transform: none; box-shadow: none; }
.stDownloadButton > button p, [data-testid="stPopover"] button p { color: inherit !important; }

/* Popovers, the log-in dialog and form fields stay dark in any theme */
[data-testid="stPopoverBody"], [data-testid="stDialog"] > div {
  background: rgba(10, 14, 34, 0.97) !important; border: 1px solid var(--panel-border) !important;
  border-radius: 18px !important; backdrop-filter: blur(18px);
}
[data-testid="stDialog"] > div { box-shadow: 0 24px 80px rgba(0, 0, 0, .6); }
[data-testid="stDialog"] [role="dialog"] { background: transparent !important; }
:is([data-testid="stPopoverBody"], [data-testid="stDialog"]) :is(h1, h2, h3, p, label, li, span) { color: var(--text) !important; }
[data-testid="stDialog"] button[aria-label="Close"], [data-testid="stDialog"] button[aria-label="Close"] svg { color: var(--muted) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }

/* Text boxes, dropdowns and their menus */
[data-testid="stTextInputRootElement"], [data-testid="stSelectbox"] [role="group"],
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, .06) !important; border: 1px solid var(--panel-border) !important;
  border-radius: 12px !important;
}
[data-testid="stTextInputRootElement"]:focus-within { border-color: var(--violet) !important; box-shadow: 0 0 0 1px var(--violet); }
[data-testid="stTextInputField"], [data-testid="stSelectbox"] input, [data-baseweb="input"] input {
  color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; background: transparent !important;
}
[data-testid="stTextInputField"]::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; opacity: 1; }
[data-testid="stSelectbox"] [role="group"] * { color: var(--text) !important; }
[data-testid="stTextInputRootElement"] button { color: var(--muted) !important; background: transparent !important; border: 0 !important; box-shadow: none !important; }
[data-testid="stSelectboxVirtualDropdown"], [data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {
  background: #0e1430 !important; border-radius: 12px;
}
[role="option"], [data-baseweb="popover"] li { color: var(--text) !important; background: transparent !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: rgba(139, 92, 255, .28) !important; }

/* Tabs and form buttons in the log-in dialog */
[role="tab"] p, [data-baseweb="tab"] p { color: var(--muted) !important; }
[role="tab"][aria-selected="true"] p, [data-baseweb="tab"][aria-selected="true"] p { color: var(--cyan) !important; }
[data-baseweb="tab-highlight"], .react-aria-SelectionIndicator { background: linear-gradient(90deg, var(--violet), var(--cyan)) !important; }
[data-testid="stTooltipIcon"] svg { color: var(--muted) !important; fill: var(--muted) !important; }
[data-testid="stForm"] { border: 0 !important; padding: 0 !important; }
[data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: linear-gradient(135deg, var(--violet), var(--cyan)) !important; color: #fff !important; border: 0 !important;
}
[data-testid="stFormSubmitButton"] button p { color: #fff !important; }
[data-testid="stSidebar"] [data-testid="stTextInput"] input { padding: .6rem .8rem; }

/* Errors read as errors, not warnings */
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: rgba(255, 90, 120, .09) !important; border: 1px solid rgba(255, 90, 120, .35) !important; color: #ffb4c2 !important;
}

/* Chat list in the sidebar */
.chats-label { text-transform: uppercase; letter-spacing: .08em; font-size: .7rem; margin-top: 1.3rem; }
[class*="st-key-chat_"] button { justify-content: flex-start; text-align: left; padding: .55rem .8rem; }
[class*="st-key-chat_"] button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
[class*="st-key-del_"] button { padding: .55rem 0; opacity: .55; min-width: 0; }
[class*="st-key-del_"] button:hover { opacity: 1; border-color: #ff6b8b; box-shadow: 0 0 0 1px rgba(255,107,139,.35), 0 8px 28px rgba(255,107,139,.18); }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, rgba(139,92,255,.38), rgba(56,232,255,.14)) !important;
  border-color: var(--violet) !important; color: #fff !important;
}

/* Alerts */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {
  border-radius: 14px; border: 1px solid rgba(255, 179, 71, 0.3);
  background: rgba(255, 179, 71, 0.07) !important; color: #ffd9a0 !important;
  backdrop-filter: blur(10px);
}

/* Scrollbar */
::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-thumb { background: linear-gradient(var(--violet), var(--cyan)); border-radius: 10px; }
::-webkit-scrollbar-track { background: transparent; }

/* "Thinking..." dots while waiting for the first words */
.thinking { color: var(--muted); font-style: italic; }
.thinking span { animation: blink 1.2s infinite; }
.thinking span:nth-child(2) { animation-delay: .2s; }
.thinking span:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .15; } 40% { opacity: 1; } }

@keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes shimmer { to { background-position: 200% center; } }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


api_key = get_api_key()

if api_key:
    from google import genai
    from google.genai import types

    @st.cache_resource
    def get_client(key):
        return genai.Client(api_key=key)  # created once, reused for every message

    client = get_client(api_key)
    status_html = f'<span class="dot"></span>Online · {MODEL}'
else:
    client = None
    status_html = '<span class="dot off"></span>Offline mode · rule-based bot'

st.markdown(
    f"""
    <div class="hero">
      <h1>Nova AI</h1>
      <p>Your assistant from the future. Ask anything.</p>
      <span class="pill">{status_html}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if client is None:
    st.warning(
        "No API key found, so this is running the simple rule-based bot. "
        "Add GEMINI_API_KEY under Settings -> Secrets to enable the AI."
    )

# --------------------------------------------------------------------------
# Accounts (optional: needs SUPABASE_URL + SUPABASE_KEY in Secrets)
# --------------------------------------------------------------------------


@st.cache_resource
def _make_store(url, key):
    return db.Store(url, key)


def get_store():
    if db is None:
        return None
    try:
        url, key = st.secrets.get("SUPABASE_URL"), st.secrets.get("SUPABASE_KEY")
    except Exception:
        url = key = None
    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")
    return _make_store(url, key) if url and key else None


store = get_store()

# --------------------------------------------------------------------------
# Chats: kept in memory while the page is open; saved to the account if signed in
# --------------------------------------------------------------------------

MAX_CHATS = 30       # most recent chats kept in the sidebar, so memory stays bounded
DEFAULT_TITLE = "New chat"
GREETING_MSG = {"role": "assistant", "content": GREETING}


def short(text, n=26):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def new_chat():
    chats = st.session_state.chats
    st.session_state.next_id += 1
    cid = st.session_state.next_id
    chats[cid] = {
        "title": DEFAULT_TITLE,
        "messages": [dict(GREETING_MSG)],
        "bot": ChatBot(),  # each chat has its own memory for the offline bot
        "db_id": None,     # row id in the database once saved
    }
    st.session_state.current = cid
    while len(chats) > MAX_CHATS:
        oldest = next(iter(chats))
        if oldest == cid:
            break
        del chats[oldest]


def reset_chats():
    st.session_state.chats = {}
    st.session_state.next_id = 0
    new_chat()


def persist(c):
    """Save a chat to the signed-in user's account (does nothing for guests)."""
    user = st.session_state.get("user")
    if not (store and user) or len(c["messages"]) < 2:
        return
    try:
        c["db_id"] = store.save_chat(user["id"], c.get("db_id"), c["title"], c["messages"])
    except db.StoreError:
        st.toast("Couldn't save this chat to your account.", icon="⚠️")


def forget(c):
    """Remove a chat's saved copy from the account."""
    user = st.session_state.get("user")
    if store and user and c.get("db_id"):
        try:
            store.delete_chat(user["id"], c["db_id"])
        except db.StoreError:
            st.toast("Couldn't delete the saved copy.", icon="⚠️")
    c["db_id"] = None


def clean_messages(raw):
    ok = [m for m in (raw or []) if isinstance(m, dict) and m.get("role") in AVATARS
          and isinstance(m.get("content"), str)]
    return ok or [dict(GREETING_MSG)]


def sign_in(user):
    """Log in: keep anything written as a guest, then load the account's chats."""
    for c in st.session_state.chats.values():
        if len(c["messages"]) > 1 and not c.get("db_id"):
            c["db_id"] = store.save_chat(user["id"], None, c["title"], c["messages"])
    rows = store.list_chats(user["id"])[-(MAX_CHATS - 1):]
    st.session_state.user = user
    st.session_state.chats, st.session_state.next_id = {}, 0
    for r in rows:
        st.session_state.next_id += 1
        st.session_state.chats[st.session_state.next_id] = {
            "title": r["title"], "messages": clean_messages(r["messages"]),
            "bot": ChatBot(), "db_id": r["id"],
        }
    new_chat()  # always land on a fresh, empty chat


def sign_out():
    st.session_state.user = None
    st.session_state.pop("chat_search", None)
    reset_chats()


def auth_attempt(kind, username, password):
    """Run a log-in or sign-up. Closes the dialog on success."""
    now = time.time()
    if now < st.session_state.get("locked_until", 0):
        st.error(f"Too many attempts. Try again in {int(st.session_state.locked_until - now) + 1}s.")
        return
    try:
        user = store.login(username, password) if kind == "login" else store.create_user(username, password)
        sign_in(user)
    except db.AuthError as exc:
        if kind == "login":
            st.session_state.fails = st.session_state.get("fails", 0) + 1
            if st.session_state.fails >= 5:  # slow down guessing
                st.session_state.fails, st.session_state.locked_until = 0, now + 60
        st.error(str(exc))
        return
    except db.StoreError:
        st.error("Couldn't reach the database. Please try again in a moment.")
        return
    st.session_state.fails = 0
    st.rerun()


@st.dialog("Welcome to Nova AI")
def auth_dialog():
    st.caption("Sign in to save your chats and reopen them any time.")
    tab_in, tab_up = st.tabs(["Log in", "Create account"])
    with tab_in:
        with st.form("login_form", clear_on_submit=False):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            go = st.form_submit_button("Log in")
        if go:
            auth_attempt("login", u, p)
    with tab_up:
        with st.form("signup_form", clear_on_submit=False):
            u2 = st.text_input("Choose a username", help="3-20 letters, numbers or underscores")
            p2 = st.text_input("Choose a password", type="password", help="At least 8 characters")
            p3 = st.text_input("Repeat password", type="password")
            go2 = st.form_submit_button("Create account")
        if go2:
            if p2 != p3:
                st.error("Passwords don't match.")
            else:
                auth_attempt("signup", u2, p2)


def chat_markdown(c):
    lines = [f"# {c['title']}", ""]
    for m in c["messages"]:
        lines += [f"**{'You' if m['role'] == 'user' else 'Nova'}:** {m['content']}", ""]
    return "\n".join(lines)


st.session_state.setdefault("user", None)
st.session_state.setdefault("style", "Balanced")
st.session_state.setdefault("speed", "Normal")
if "chats" not in st.session_state:
    reset_chats()

chat = st.session_state.chats[st.session_state.current]
messages = chat["messages"]

# Read the input first: the starter chips hide as soon as a message is sent,
# and the chat gets its title from the first message before the sidebar is drawn.
typed = st.chat_input("Message Nova...")
prompt = typed or st.session_state.pop("queued", None)
if prompt and chat["title"] == DEFAULT_TITLE:
    chat["title"] = short(prompt)

# Sidebar is drawn before the reply is typed out, so it doesn't look faded meanwhile.
with st.sidebar:
    st.markdown('<div class="side-title">🛰️ Nova AI</div>', unsafe_allow_html=True)
    if st.button("✨ New chat", key="new_chat"):
        if len(messages) > 1:  # don't pile up empty chats
            new_chat()
        st.rerun()

    # -- account ----------------------------------------------------------
    user = st.session_state.user
    if user:
        st.markdown(f'<div class="acct">👤 Signed in as <b>{user["username"]}</b></div>',
                    unsafe_allow_html=True)
        if st.button("🚪 Log out", key="logout"):
            sign_out()
            st.rerun()
    elif store:
        st.markdown('<div class="acct">👤 Guest · chats aren\'t saved</div>', unsafe_allow_html=True)
        if st.button("🔐 Log in / Sign up", key="open_auth"):
            auth_dialog()
    else:
        st.markdown('<div class="acct">👤 Guest · accounts not set up yet</div>', unsafe_allow_html=True)

    # -- chat list --------------------------------------------------------
    st.markdown('<div class="side-sub chats-label">Your chats</div>', unsafe_allow_html=True)
    query = st.text_input("Search chats", key="chat_search", placeholder="🔍 Search chats, then press Enter",
                          label_visibility="collapsed").strip().lower()
    shown = 0
    for cid in reversed(list(st.session_state.chats)):  # newest first
        c = st.session_state.chats[cid]
        if query and query not in c["title"].lower() and not any(
                query in m["content"].lower() for m in c["messages"]):
            continue
        shown += 1
        row = st.columns([5, 1], gap="small")
        is_current = cid == st.session_state.current
        if row[0].button(
            f"💬 {c['title']}", key=f"chat_{cid}",
            type="primary" if is_current else "secondary",
        ):
            st.session_state.current = cid
            st.rerun()
        if row[1].button("🗑", key=f"del_{cid}"):
            forget(c)
            del st.session_state.chats[cid]
            if not st.session_state.chats:
                new_chat()
            elif st.session_state.current == cid:
                st.session_state.current = next(reversed(st.session_state.chats))
            st.rerun()
    if query and not shown:
        st.caption("No chats match your search.")

    # -- tools for the current chat ---------------------------------------
    st.markdown('<div class="side-sub chats-label">Tools</div>', unsafe_allow_html=True)
    with st.popover("✏️ Rename chat"):
        new_name = st.text_input("Chat name", value=chat["title"], max_chars=40,
                                 key=f"rename_{st.session_state.current}")
        if st.button("Save name", key="save_name"):
            chat["title"] = short(new_name, 40) or DEFAULT_TITLE
            persist(chat)
            st.rerun()

    slug = re.sub(r"[^a-z0-9]+", "-", chat["title"].lower()).strip("-") or "chat"
    st.download_button("📥 Export chat", data=chat_markdown(chat), file_name=f"nova-{slug}.md",
                       mime="text/markdown", key="export", disabled=len(messages) < 2)

    if st.button("🧹 Clear this chat", key="clear_chat", disabled=len(messages) < 2):
        forget(chat)
        chat.update(title=DEFAULT_TITLE, messages=[dict(GREETING_MSG)], bot=ChatBot())
        st.rerun()

    with st.popover("🗑 Delete all chats"):
        st.markdown("This permanently deletes **every** chat"
                    + (" in your account." if user else " in this session."))
        if st.button("Yes, delete everything", key="confirm_delete_all"):
            if store and user:
                try:
                    store.delete_all_chats(user["id"])
                except db.StoreError:
                    st.toast("Couldn't delete your saved chats.", icon="⚠️")
            reset_chats()
            st.rerun()

    st.markdown('<div class="side-sub chats-label">Preferences</div>', unsafe_allow_html=True)
    with st.popover("⚙️ Settings"):
        st.selectbox("Reply style", list(STYLES), key="style")
        st.select_slider("Typing speed", options=list(SPEEDS), key="speed")

    with st.popover("ℹ️ About"):
        st.markdown(
            f"**Nova AI**: a chatbot powered by Google's `{MODEL}` model"
            + ("." if client else " (currently in offline mode with a simple rule-based bot).")
            + "\n\n- Type `12 * (3 + 4)` for instant math\n"
            "- Log in to save chats and open them again later\n"
            "- Use **Settings** to change reply length and typing speed"
        )

USER_MARK = '<span class="user-msg"></span>'  # lets CSS style user bubbles


def show(role, content):
    with st.chat_message(role, avatar=AVATARS[role]):
        if role == "user":
            st.markdown(USER_MARK, unsafe_allow_html=True)
        st.markdown(content)  # message text itself is never rendered as raw HTML


for msg in messages:
    show(msg["role"], msg["content"])

# Starter prompts, shown only before the conversation begins.
if len(messages) == 1 and not prompt:
    cols = st.columns(2)
    for i, text in enumerate(SUGGESTIONS):
        if cols[i % 2].button(text, key=f"sugg{i}"):
            st.session_state.queued = text
            st.rerun()


def gemini_reply_stream():
    """Yield the reply text piece by piece."""
    history = [m for m in messages if m["content"]]
    history = history[-HISTORY_LIMIT:]
    # The conversation must start with a user message.
    while history and history[0]["role"] != "user":
        history = history[1:]
    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]

    def open_stream(fast):
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_BASE + STYLES[st.session_state.style],
            max_output_tokens=MAX_TOKENS,
            # Minimal "thinking" gives much quicker first words for a chat app.
            thinking_config=(
                types.ThinkingConfig(thinking_level="MINIMAL") if fast else None
            ),
        )
        return client.models.generate_content_stream(
            model=MODEL, contents=contents, config=config
        )

    try:
        stream = open_stream(fast=True)
        first = next(iter(stream), None)  # surfaces unsupported-setting errors early
        chunks = [first] if first is not None else []
        chunks_iter = iter(stream)
    except Exception:
        # This model may not accept the thinking setting; retry with defaults.
        stream = open_stream(fast=False)
        chunks, chunks_iter = [], iter(stream)

    finish = None
    for chunk in chunks:
        if chunk.text:
            yield chunk.text
        finish = _finish_reason(chunk) or finish
    for chunk in chunks_iter:
        if chunk.text:
            yield chunk.text
        finish = _finish_reason(chunk) or finish

    # If the model hit the length cap, say so instead of silently stopping.
    if finish and "MAX_TOKENS" in str(finish):
        yield "\n\n*(Reply was cut off at the length limit. Ask me to continue.)*"


def smooth(pieces):
    """Re-slice text into small pieces with a short pause, so it types out
    evenly even when the API sends big chunks at once."""
    base_step, delay = SPEEDS[st.session_state.speed]
    for piece in pieces:
        n = len(piece)
        step = max(base_step, n // 60)  # very long chunks speed up so we never lag behind
        for i in range(0, n, step):
            yield piece[i:i + step]
            if delay:
                time.sleep(delay)


def type_out(pieces, thinking=True):
    """Show text appearing letter by letter with a blinking cursor.
    Returns the full text. If it fails midway, the exception propagates."""
    box = st.empty()
    if thinking:
        box.markdown('<span class="thinking">Thinking<span>.</span><span>.</span><span>.</span></span>',
                     unsafe_allow_html=True)
    full = ""
    try:
        for piece in smooth(pieces):
            full += piece
            box.markdown(full + " ▌")
    except Exception:
        box.markdown(full) if full else box.empty()
        raise
    box.markdown(full)  # final text without the cursor
    return full


def _finish_reason(chunk):
    try:
        return chunk.candidates[0].finish_reason
    except Exception:
        return None


if prompt:
    messages.append({"role": "user", "content": prompt})
    show("user", prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        math_answer = try_math(prompt)  # instant and exact, no API call
        try:
            if math_answer is not None:
                answer = type_out([math_answer], thinking=False)
            elif client is None:
                answer = type_out([chat["bot"].reply(prompt)], thinking=False)
            else:
                answer = type_out(gemini_reply_stream())
            if not answer:
                answer = "Sorry, I got an empty reply. Please try rephrasing."
                st.markdown(answer)
        except Exception as exc:  # bad key, rate limit, network, etc.
            answer = (
                "Sorry, I couldn't reach the AI right now "
                f"({type(exc).__name__}: {str(exc)[:200]})"
            )
            st.error(answer)

    messages.append({"role": "assistant", "content": answer})
    persist(chat)  # saved to the account when signed in
