"""Streamlit chat app powered by the Gemini API, with a futuristic UI.

Falls back to the rule-based bot in Chatbot.py when no API key is configured.
Set GEMINI_API_KEY in Streamlit Cloud: Settings -> Secrets.
"""

import os
import time

import streamlit as st

try:
    from Chatbot import ChatBot, try_math
except ImportError:
    from chatbot import ChatBot, try_math

MODEL = "gemini-3.8-flash"   # change here if Google renames or retires the model
MAX_TOKENS = 2048            # max length of a reply; too low cuts answers off mid-sentence
HISTORY_LIMIT = 12           # fewer past messages sent = faster replies
SYSTEM_PROMPT = (
    "You are a friendly, helpful AI assistant in a small web chat app. "
    "Answer directly and briefly (a few sentences) unless the user asks for detail."
)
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
# Multiple chats (kept in this browser session; cleared when the page is refreshed)
# --------------------------------------------------------------------------

MAX_CHATS = 30       # oldest chats are dropped beyond this, so memory stays bounded
DEFAULT_TITLE = "New chat"


def short(text, n=26):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def new_chat():
    chats = st.session_state.chats
    st.session_state.next_id += 1
    cid = st.session_state.next_id
    chats[cid] = {
        "title": DEFAULT_TITLE,
        "messages": [{"role": "assistant", "content": GREETING}],
        "bot": ChatBot(),  # each chat has its own memory for the offline bot
    }
    st.session_state.current = cid
    while len(chats) > MAX_CHATS:
        oldest = next(iter(chats))
        if oldest == cid:
            break
        del chats[oldest]


if "chats" not in st.session_state:
    st.session_state.chats = {}
    st.session_state.next_id = 0
    new_chat()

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

    st.markdown('<div class="side-sub chats-label">Your chats</div>', unsafe_allow_html=True)
    for cid in reversed(list(st.session_state.chats)):  # newest first
        c = st.session_state.chats[cid]
        row = st.columns([5, 1], gap="small")
        is_current = cid == st.session_state.current
        if row[0].button(
            f"💬 {c['title']}", key=f"chat_{cid}",
            type="primary" if is_current else "secondary",
        ):
            st.session_state.current = cid
            st.rerun()
        if row[1].button("🗑", key=f"del_{cid}"):
            del st.session_state.chats[cid]
            if not st.session_state.chats:
                new_chat()
            elif st.session_state.current == cid:
                st.session_state.current = next(reversed(st.session_state.chats))
            st.rerun()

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
            system_instruction=SYSTEM_PROMPT,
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


TYPE_STEP = 4        # characters shown per update
TYPE_DELAY = 0.015   # seconds between updates (~250 characters per second)


def smooth(pieces):
    """Re-slice text into small pieces with a short pause, so it types out
    evenly even when the API sends big chunks at once."""
    for piece in pieces:
        n = len(piece)
        step = max(TYPE_STEP, n // 60)  # very long chunks speed up so we never lag behind
        for i in range(0, n, step):
            yield piece[i:i + step]
            time.sleep(TYPE_DELAY)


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
