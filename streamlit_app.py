"""Nova AI: a Streamlit chat app powered by the Gemini API.

Streamlit Cloud -> Settings -> Secrets:
    GEMINI_API_KEY = "..."      (AI replies; without it the offline bot answers)

Chats live in your browser session only (nothing is saved on the server), so
use "Export chat" to keep a conversation.
"""

import base64
import html
import itertools
import json
import os
import random
import re
import secrets
import tempfile
import threading
import time
import zlib

import streamlit as st
import streamlit.components.v1 as components

try:
    from Chatbot import ChatBot, try_math
except ImportError:
    from chatbot import ChatBot, try_math

# Model names come from https://ai.google.dev/gemini-api/docs/models.
# If Google renames or retires one, edit it here. If the chosen model is busy or
# rate-limited, the app automatically tries the others in this order.
MODELS = {
    "Gemini 3.8 Flash": "gemini-3.8-flash",
    "Gemini 3.6 Flash": "gemini-3.6-flash",
    "Gemini 3.5 Flash-Lite (lightest)": "gemini-3.5-flash-lite",
    "Gemini 3.1 Flash-Lite": "gemini-3.1-flash-lite",
}
DEFAULT_MODEL = "Gemini 3.8 Flash"
MODEL_ORDER = list(MODELS.values())
MODEL_LABEL = {v: k for k, v in MODELS.items()}

MAX_TOKENS = 2048            # max length of a reply; too low cuts answers off mid-sentence
HISTORY_LIMIT = 12           # fewer past messages sent = faster replies
RETRIES = 3                  # tries per model before moving to the next one (waits 1s, 2s)

PERSONAS = {  # per chat: the icon becomes the assistant's avatar
    "Helpful Assistant": {"icon": "🛰️", "prompt": "You are a helpful, friendly, and concise assistant."},
    "Creative Writer": {"icon": "🖋️", "prompt": "You are an imaginative creative writing assistant. Favor vivid, original language."},
    "Code Helper": {"icon": "👩‍💻", "prompt": "You are a precise coding assistant. Give clear, correct code with brief explanations."},
    "Study Buddy": {"icon": "📖", "prompt": "You are a patient tutor. Explain concepts step by step with simple examples."},
}
DEFAULT_PERSONA = "Helpful Assistant"


def personas():
    """Built-in personalities plus the ones you created in this session."""
    return {**PERSONAS, **st.session_state.get("custom_personas", {})}

NO_CURRENT_EVENTS_NOTE = (
    " You do not have access to live web search or real-time data. "
    "If asked about current events, today's news, live prices, sports scores, "
    "or anything requiring up-to-date information beyond your training, "
    "politely explain that you can't look up current information and offer "
    "to help in another way instead of guessing."
)
STYLES = {  # Settings -> Reply style
    "Brief": "Keep answers very short: one to three sentences.",
    "Balanced": "Answer directly and briefly (a few sentences) unless the user asks for detail.",
    "Detailed": "Give thorough, well-organized answers with examples where helpful.",
}
SPEEDS = {  # Settings -> Typing speed: (characters per update, seconds between updates)
    "Instant": (10**9, 0.0), "Fast": (8, 0.008), "Normal": (4, 0.015), "Slow": (2, 0.03),
}
THEMES = {  # name: (primary, secondary, accent, look)
    "Claude Light": ("#c6613f", "#d97757", "#d97757", "light"),
    "Claude Dark": ("#d97757", "#e58e6e", "#d97757", "dark"),
    "Nova Neon": ("#8b5cff", "#ff4fd8", "#38e8ff", "neon"),
    "Nebula Purple": ("#a78bfa", "#f472b6", "#818cf8", "neon"),
    "Aurora Green": ("#34d399", "#a3e635", "#22d3ee", "neon"),
    "Solar Flare": ("#fb923c", "#f87171", "#fbbf24", "neon"),
    "Deep Space": ("#60a5fa", "#818cf8", "#38bdf8", "neon"),
    "Rose Comet": ("#fb7185", "#f472b6", "#e879f9", "neon"),
}
DEFAULT_THEME = "Claude Light"
_SIDEBAR_DARK = dict(side="#1f1e1d", sborder="rgba(222,220,209,.10)", s_text="#e8e6dc", s_strong="#faf9f5",
                     s_muted="#a8a59b", s_dim="#8d8a80", s_hover="rgba(255,255,255,.07)", s_active="rgba(255,255,255,.10)")
PALETTES = {  # page colours for each look
    "neon": dict(bg="#060914", panel="rgba(255,255,255,0.045)", border="rgba(140,160,255,0.18)", text="#e8ecff",
                 muted="#8f9bc7", surface="rgba(255,255,255,.06)", strong="rgba(255,255,255,.12)",
                 pop="#0e1430", inbox="rgba(12,17,40,.92)", shadow="rgba(0,0,0,.28)", warn="#ffd9a0",
                 warnbg="rgba(255,179,71,.07)", warnborder="rgba(255,179,71,.3)", err="#ffb4c2", **_SIDEBAR_DARK),
    "light": dict(bg="#faf9f5", panel="#ffffff", border="rgba(31,30,29,0.15)", text="#2b2a25",
                  muted="#73726c", surface="#f0eee6", strong="#e8e5d9",
                  pop="#ffffff", inbox="#ffffff", shadow="rgba(31,30,29,.10)", warn="#6b3d12",
                  warnbg="rgba(217,119,87,.10)", warnborder="rgba(217,119,87,.35)", err="#9b1c31",
                  side="#f5f4ed", sborder="rgba(31,30,29,.10)", s_text="#3d3929", s_strong="#141413",
                  s_muted="#73726c", s_dim="#8a887f", s_hover="rgba(31,30,29,.06)", s_active="rgba(31,30,29,.09)"),
    "dark": dict(bg="#262624", panel="#30302e", border="rgba(222,220,209,0.15)", text="#faf9f5",
                 muted="#a8a59b", surface="#30302e", strong="#3b3a37",
                 pop="#30302e", inbox="#30302e", shadow="rgba(0,0,0,.35)", warn="#ffd9a0",
                 warnbg="rgba(217,119,87,.12)", warnborder="rgba(217,119,87,.4)", err="#ffb4c2", **_SIDEBAR_DARK),
}
GREETING = "Hi! How can I help you today?"
USER_AVATAR = "🧑‍🚀"
SUGGESTION_POOL = [  # each new chat shows 4 random ones
    "Explain black holes like I'm 10",
    "Give me 3 dinner ideas using chicken",
    "Help me write a polite follow-up email",
    "What's a fun fact about space?",
    "Quiz me on world capitals",
    "Help me plan a 3-day trip to Tokyo",
    "Explain how the internet works",
    "Write a short bedtime story about a robot",
    "Teach me 5 useful Spanish phrases",
    "How do I start learning to code?",
    "Give me a 20-minute home workout",
    "Suggest a name for my new puppy",
]
SUGGESTIONS = SUGGESTION_POOL[:4]
MAX_ABOUT = 500          # "About you" length
MAX_CUSTOM_PERSONAS = 8
FILE_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "txt", "md", "csv"]
MIME_BY_EXT = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
    "pdf": "application/pdf", "txt": "text/plain", "md": "text/plain", "csv": "text/plain",
}
MAX_FILE_BYTES = 10 * 1024 * 1024

# Logo: drawn as SVG for the page, and a small PNG for the browser tab.
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" style="stop-color:var(--violet,#8b5cff)"/><stop offset="1" style="stop-color:var(--cyan,#38e8ff)"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="url(#g)"/><path d="M32 10 L36.5 27.5 L54 32 L36.5 36.5 L32 54 L27.5 36.5 L10 32 L27.5 27.5 Z" fill="#fff"/><circle cx="48" cy="16" r="3.2" fill="#fff" opacity=".85"/></svg>'
)
LOGO_PNG = (
    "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"
)


def tab_icon():
    path = os.path.join(tempfile.gettempdir(), "nova_ai_icon.png")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(base64.b64decode(LOGO_PNG))
    return path


def logo_html(size):
    return LOGO_SVG.replace("<svg ", f'<svg width="{size}" height="{size}" style="vertical-align:middle" ', 1)

st.set_page_config(page_title="Nova AI", page_icon=tab_icon(), layout="centered")

st.session_state.setdefault("style", "Balanced")
st.session_state.setdefault("speed", "Normal")
st.session_state.setdefault("theme", DEFAULT_THEME)
st.session_state.setdefault("about_me", "")
st.session_state.setdefault("use_search", False)
if st.session_state.theme not in THEMES:
    st.session_state.theme = DEFAULT_THEME

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&family=Source+Serif+4:wght@400;500&display=swap');

:root {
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
  background: var(--surface) !important; border: 1px solid var(--panel-border); border-radius: 14px !important;
}
/* Keep Streamlit's icon font so icons don't turn into words */
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }

/* Animated aurora background */
.stApp {
  background:
    radial-gradient(900px 500px at 12% -10%, rgba(var(--violet-rgb), 0.28), transparent 60%),
    radial-gradient(800px 500px at 95% 5%, rgba(var(--cyan-rgb), 0.18), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(var(--pink-rgb), 0.14), transparent 60%),
    var(--bg);
  background-attachment: fixed;
  color: var(--text);
}

/* Hide default Streamlit chrome */
#MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }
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
  box-shadow: 0 8px 32px var(--shadow);
  animation: fadeUp .45s cubic-bezier(.2,.8,.2,1) both;
  transition: border-color .25s ease, transform .25s ease;
}
[data-testid="stChatMessage"]:hover { border-color: rgba(var(--cyan-rgb), 0.4); }
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatMessage"] code { color: var(--cyan); background: rgba(var(--cyan-rgb),.08); border-radius: 6px; }

/* User messages get a violet-to-cyan accent */
[data-testid="stChatMessage"]:has(.user-msg) {
  background: linear-gradient(135deg, rgba(var(--violet-rgb),.22), rgba(var(--cyan-rgb),.08));
  border-color: rgba(var(--violet-rgb), 0.4);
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
  border-color: var(--cyan); color: var(--text); transform: translateY(-2px);
  box-shadow: 0 0 0 1px rgba(var(--cyan-rgb),.35), 0 8px 28px rgba(var(--cyan-rgb),.18);
}
.stButton > button:active { transform: translateY(0); }

/* Chat input: glowing pill */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stChatInput"] {
  background: var(--inbox); border: 1px solid var(--panel-border);
  border-radius: 20px; backdrop-filter: blur(16px);
  box-shadow: 0 10px 40px var(--shadow); transition: box-shadow .3s ease, border-color .3s ease;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--violet);
  box-shadow: 0 0 0 1px var(--violet), 0 0 36px rgba(var(--violet-rgb), 0.45);
}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: var(--inbox) !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; background: transparent !important; caret-color: var(--cyan); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInput"] button { background: linear-gradient(135deg, var(--violet), var(--cyan)); border: 0; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--side); border-right: 1px solid var(--sborder);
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
  box-shadow: 0 0 0 1px rgba(var(--cyan-rgb),.35), 0 8px 28px rgba(var(--cyan-rgb),.18);
}
.stDownloadButton > button:disabled, .stButton > button:disabled { opacity: .4; transform: none; box-shadow: none; }
.stDownloadButton > button p, [data-testid="stPopover"] button p { color: inherit !important; }

/* Popovers, the log-in dialog and form fields stay dark in any theme */
[data-testid="stPopoverBody"], [data-testid="stDialog"] > div {
  background: var(--pop) !important; border: 1px solid var(--panel-border) !important;
  border-radius: 18px !important; backdrop-filter: blur(18px);
}
[data-testid="stDialog"] > div { box-shadow: 0 24px 80px var(--shadow); }
[data-testid="stDialog"] [role="dialog"] { background: transparent !important; }
:is([data-testid="stPopoverBody"], [data-testid="stDialog"]) :is(h1, h2, h3, p, label, li, span) { color: var(--text) !important; }
[data-testid="stDialog"] button[aria-label="Close"], [data-testid="stDialog"] button[aria-label="Close"] svg { color: var(--muted) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }

/* Text boxes, dropdowns and their menus */
[data-testid="stTextInputRootElement"], [data-testid="stSelectbox"] [role="group"],
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background: var(--surface) !important; border: 1px solid var(--panel-border) !important;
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
  background: var(--pop) !important; border-radius: 12px;
}
[role="option"], [data-baseweb="popover"] li { color: var(--text) !important; background: transparent !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: rgba(var(--violet-rgb), .28) !important; }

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
  background: rgba(255, 90, 120, .09) !important; border: 1px solid rgba(255, 90, 120, .35) !important; color: var(--err) !important;
}

/* Chat list in the sidebar */
.chats-label { text-transform: uppercase; letter-spacing: .08em; font-size: .7rem; margin-top: 1.3rem; }
[class*="st-key-chat_"] button { justify-content: flex-start; text-align: left; padding: .55rem .8rem; }
[class*="st-key-chat_"] button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
[class*="st-key-del_"] button { padding: .55rem 0; opacity: .55; min-width: 0; }
[class*="st-key-del_"] button:hover { opacity: 1; border-color: #ff6b8b; box-shadow: 0 0 0 1px rgba(255,107,139,.35), 0 8px 28px rgba(255,107,139,.18); }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, rgba(var(--violet-rgb),.38), rgba(var(--cyan-rgb),.14)) !important;
  border-color: var(--violet) !important; color: var(--text) !important;
}


/* Pin button, attachments, fallback note, message toolbars */
[class*="st-key-pin_"] button { padding: .55rem 0; opacity: .6; min-width: 0; }
[class*="st-key-pin_"] button:hover { opacity: 1; }
.pinned-label { color: var(--muted); font-size: .72rem; margin: .5rem 0 .2rem .1rem; }
.attach-tag, .fallback-note {
  display: inline-flex; align-items: center; gap: .35rem; margin-top: .45rem; padding: .15rem .7rem;
  border-radius: 999px; font-size: .75rem;
}
.attach-tag { background: rgba(var(--pink-rgb), .14); border: 1px solid rgba(var(--pink-rgb), .45); color: var(--text); }
.fallback-note { background: rgba(var(--cyan-rgb), .10); border: 1px solid rgba(var(--cyan-rgb), .35); color: var(--text); }
[class*="st-key-regen_"] button, [class*="st-key-editbtn_"] button, [class*="st-key-save_edit_"] button,
[class*="st-key-cancel_edit_"] button, [data-testid="stChatMessage"] [data-testid="stPopover"] button {
  padding: .3rem .7rem; font-size: .82rem; border-radius: 12px; min-height: 0;
}
[data-testid="stChatMessage"] [data-testid="stPopover"] button { opacity: .85; }

/* Code blocks and the edit box stay dark in any theme */
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code { background: var(--surface) !important; color: var(--text) !important; }
[data-testid="stTextArea"] textarea, [data-testid="stTextAreaRootElement"] {
  background: var(--surface) !important; color: var(--text) !important; -webkit-text-fill-color: var(--text) !important;
  border-radius: 12px !important;
}
[data-testid="stTextAreaRootElement"] { border: 1px solid var(--panel-border) !important; }

/* Alerts */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {
  border-radius: 14px; border: 1px solid var(--warnborder);
  background: var(--warnbg) !important; color: var(--warn) !important;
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

/* Sidebar only: flat, warm and quiet, like Claude's */
[data-testid="stSidebar"] { background: var(--side) !important; border-right: 1px solid var(--sborder); backdrop-filter: none; }
[data-testid="stSidebar"] .side-title { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; font-size: 1.3rem; color: var(--s-strong); margin-bottom: .6rem; }
[data-testid="stSidebar"] .chats-label { text-transform: none; letter-spacing: 0; font-size: .78rem; color: var(--s-muted); margin: 1.1rem 0 .3rem .2rem; }
[data-testid="stSidebar"] .pinned-label { color: var(--s-muted); }
[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stDownloadButton > button,
[data-testid="stSidebar"] [data-testid="stPopover"] button {
  width: 100% !important; background: transparent !important; border: 0 !important; box-shadow: none !important; backdrop-filter: none;
  color: var(--s-text) !important; border-radius: 8px; padding: .5rem .7rem; font-weight: 400;
  justify-content: flex-start; text-align: left; transform: none !important;
}
[data-testid="stSidebar"] .stButton > button:hover, [data-testid="stSidebar"] .stDownloadButton > button:hover,
[data-testid="stSidebar"] [data-testid="stPopover"] button:hover {
  background: var(--s-hover) !important; color: var(--s-strong) !important; box-shadow: none !important; transform: none !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] { background: var(--s-active) !important; color: var(--s-strong) !important; border: 0 !important; }
[data-testid="stSidebar"] button > div, [data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] { justify-content: flex-start !important; text-align: left !important; width: 100%; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button > div, [data-testid="stSidebar"] [class*="st-key-del_"] button > div { justify-content: center !important; text-align: center !important; }
[data-testid="stSidebar"] [data-testid="stPopover"] button { border: 0 !important; }
[data-testid="stSidebar"] [data-testid="stPopover"] button > div { flex-wrap: nowrap !important; justify-content: space-between !important; gap: .4rem; }
[data-testid="stSidebar"] [data-testid="stPopover"] button p { white-space: nowrap; }
[data-testid="stSidebar"] .st-key-new_chat button { color: #d97757 !important; font-weight: 500; }
[data-testid="stSidebar"] .st-key-new_chat button:hover { background: rgba(217, 119, 87, .14) !important; color: #e58e6e !important; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button, [data-testid="stSidebar"] [class*="st-key-del_"] button { opacity: .35; padding: .5rem 0; justify-content: center; }
[data-testid="stSidebar"] [class*="st-key-pin_"] button:hover, [data-testid="stSidebar"] [class*="st-key-del_"] button:hover { opacity: 1; }
[data-testid="stSidebar"] [class*="st-key-del_"] button:hover { background: rgba(255, 107, 139, .14) !important; }
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] { background: var(--s-hover) !important; border: 1px solid transparent !important; border-radius: 10px !important; }
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"]:focus-within { border-color: rgba(217, 119, 87, .6) !important; box-shadow: none; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: var(--s-dim) !important; }

/* Phone layout: bigger tap targets, buttons stay on one row */
@media (max-width: 640px) {
  .block-container { padding: 1.2rem 1rem 7rem 1rem; }
  [data-testid="stChatMessage"] { padding: .75rem .8rem; }
  .stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button { min-height: 44px; }
  [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"], [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    flex-direction: row !important; flex-wrap: wrap !important; gap: .4rem !important;
  }
  [data-testid="stChatMessage"] [data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
  [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"]:first-child { flex: 1 1 0 !important; }
  [data-testid="stSidebar"] [data-testid="stColumn"]:not(:first-child) { flex: 0 0 auto !important; width: 2.6rem !important; }
}

.st-key-prefs_writer { position: absolute; width: 0; height: 0; overflow: hidden; opacity: 0; pointer-events: none; }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


CLAUDE_CSS = """
<style>
/* Claude-style look: flat, warm, serif headings, no glow */
.stApp { background: var(--bg) !important; }
.hero { margin-bottom: 1.4rem; }
.hero-logo { display: none; }
.hero h1 {
  font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif; font-weight: 400;
  font-size: clamp(2rem, 5vw, 2.7rem); letter-spacing: -0.01em;
  background: none; -webkit-text-fill-color: var(--text); color: var(--text); animation: none;
}
.hero h1::before { content: "✻ "; color: var(--violet); -webkit-text-fill-color: var(--violet); font-size: .8em; }
.hero p { display: none; }
.pill { background: transparent; border: 0; backdrop-filter: none; padding: 0; margin-top: .6rem; }

/* Replies are plain text on the page; your messages sit in a soft bubble */
[data-testid="stChatMessage"] { background: transparent; border: 0; box-shadow: none; backdrop-filter: none; padding: .5rem .25rem; animation: none; }
[data-testid="stChatMessage"]:hover { border-color: transparent; }
[data-testid="stChatMessage"]:has(.user-msg) { background: var(--surface); border: 0; border-radius: 18px; padding: .7rem 1rem; }
[data-testid="stChatMessage"] > div:first-child { background: transparent !important; border: 0 !important; }
[data-testid="stChatMessage"]:has(.user-msg) > div:first-child { display: none; }
[data-testid="stChatMessage"] code { color: var(--violet); background: var(--surface); }
.stApp a { color: var(--violet); }

/* Calm hover states instead of glow */
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] button:hover {
  transform: none; box-shadow: none; border-color: var(--violet); background: var(--strong) !important;
}
[class*="st-key-del_"] button:hover { box-shadow: none; }

/* Rounded message box with a soft shadow and an orange send button */
[data-testid="stChatInput"] { border-radius: 24px; box-shadow: 0 2px 18px var(--shadow); backdrop-filter: none; }
[data-testid="stChatInput"]:focus-within { border-color: rgba(var(--violet-rgb), .6); box-shadow: 0 2px 18px var(--shadow), 0 0 0 1px rgba(var(--violet-rgb), .35); }
[data-testid="stChatInput"] button { background: var(--violet); }
[data-baseweb="tab-highlight"], .react-aria-SelectionIndicator { background: var(--violet) !important; }
[data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-secondaryFormSubmit"] { background: var(--violet) !important; }
::-webkit-scrollbar-thumb { background: var(--strong); }
</style>
"""


def theme_css(name):
    primary, secondary, accent, look = THEMES[name]

    def rgb(h):
        return ", ".join(str(int(h[i:i + 2], 16)) for i in (1, 3, 5))

    pal = PALETTES[look]
    colors = (f"--violet:{primary};--pink:{secondary};--cyan:{accent};"
              f"--violet-rgb:{rgb(primary)};--pink-rgb:{rgb(secondary)};--cyan-rgb:{rgb(accent)};"
              + "".join(f"--{k.replace('_', '-')}:{v};" for k, v in pal.items()))
    return f"<style>:root{{{colors}}}</style>"


def full_css(name):
    # the Claude overrides come last so they win
    return theme_css(name) + CSS + (CLAUDE_CSS if THEMES[name][3] != "neon" else "")


# --------------------------------------------------------------------------
# AI client
# --------------------------------------------------------------------------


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
else:
    client = None

# --------------------------------------------------------------------------
# Chats: kept in memory for this browser session only
# --------------------------------------------------------------------------

MAX_CHATS = 30       # most recent chats kept in the sidebar, so memory stays bounded
DEFAULT_TITLE = "New chat"
GREETING_MSG = {"role": "assistant", "content": GREETING}


def short(text, n=26):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def cancel_pending(c):
    """Stop any reply still being written in chat c (used when it is deleted or cleared)."""
    for m in c["messages"]:
        if m.get("pending"):
            m["cancel"] = True


def new_chat():
    chats = st.session_state.chats
    cur = chats.get(st.session_state.get("current"))  # new chats inherit the current persona + model
    st.session_state.next_id += 1
    cid = st.session_state.next_id
    chats[cid] = {
        "title": DEFAULT_TITLE,
        "auto_title": True,   # False once the user renames it
        "messages": [dict(GREETING_MSG)],
        "bot": ChatBot(),     # each chat has its own memory for the offline bot
        "pinned": False,
        "persona": cur["persona"] if cur else st.session_state.get("pref_persona", DEFAULT_PERSONA),
        "model": cur["model"] if cur else st.session_state.get("pref_model", DEFAULT_MODEL),
        "editing": False,
        "tips": random.sample(SUGGESTION_POOL, 4),
        "uid": secrets.token_hex(6),   # stable id used when chats are saved
        "created": time.time(),
    }
    st.session_state.current = cid
    while len(chats) > MAX_CHATS:  # drop the oldest chat that isn't pinned
        victims = [k for k, v in chats.items() if k != cid and not v["pinned"]]
        if not victims:
            break
        cancel_pending(chats[victims[0]])
        del chats[victims[0]]


def reset_chats():
    for c in st.session_state.get("chats", {}).values():
        cancel_pending(c)
    st.session_state.chats = {}
    st.session_state.next_id = 0
    new_chat()


def chat_markdown(c):
    lines = [f"# {c['title']}", ""]
    for m in c["messages"]:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Nova'}:** {m['content']}")
        if m.get("file"):
            lines.append(f"*(attached: {m['file']['name']})*")
        if m.get("rating"):
            lines.append("*(rated 👍)*" if m["rating"] == "up" else "*(rated 👎)*")
        lines.append("")
    return "\n".join(lines)


def read_upload(f):
    data = f.getvalue()
    if len(data) > MAX_FILE_BYTES:
        st.toast("That file is over 10 MB, so it wasn't attached.", icon="⚠️")
        return None
    ext = f.name.rsplit(".", 1)[-1].lower()
    return {"name": f.name, "mime": MIME_BY_EXT.get(ext) or f.type or "application/octet-stream", "data": data}


def estimate_tokens(msgs):
    return sum(len(m["content"]) // 4 for m in msgs[1:])  # rough: ~4 characters per token


def add_custom_persona(name, icon, prompt):
    """Add your own personality. Returns its name, or None if it isn't valid."""
    name, icon, prompt = " ".join((name or "").split())[:24], (icon or "").strip()[:4] or "✨", (prompt or "").strip()[:600]
    custom = st.session_state.setdefault("custom_personas", {})
    if not name or not prompt or name in personas() or len(custom) >= MAX_CUSTOM_PERSONAS:
        return None
    custom[name] = {"icon": icon, "prompt": prompt}
    return name


def backup_json():
    """Everything worth keeping, as text (attached files are not included)."""
    chats = []
    for c in st.session_state.chats.values():
        msgs = []
        for m in c["messages"]:
            item = {"role": m["role"], "content": m["content"]}
            for key in ("note", "rating"):
                if m.get(key):
                    item[key] = m[key]
            if m.get("file"):
                item["file_name"] = m["file"]["name"]
            msgs.append(item)
        chats.append({"title": c["title"], "pinned": c["pinned"], "persona": c["persona"],
                      "model": c["model"], "messages": msgs})
    return json.dumps({"app": "nova-ai", "version": 1, "about_me": st.session_state.get("about_me", ""),
                       "custom_personas": st.session_state.get("custom_personas", {}), "chats": chats},
                      ensure_ascii=False, indent=1)


def restore_backup(raw):
    """Add the chats from a backup file. Returns how many were added."""
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("app") != "nova-ai" or not isinstance(data.get("chats"), list):
        raise ValueError("That doesn't look like a Nova AI backup file.")
    return import_data(data)


def import_data(data):
    """Add the chats in `data` (already checked to be a dict with a chats list)."""
    if isinstance(data.get("custom_personas"), dict):
        for name, p in list(data["custom_personas"].items())[:MAX_CUSTOM_PERSONAS]:
            if isinstance(name, str) and isinstance(p, dict):
                add_custom_persona(name, str(p.get("icon", "")), str(p.get("prompt", "")))
    added = 0
    for c in data["chats"][:MAX_CHATS]:
        if not isinstance(c, dict) or not isinstance(c.get("messages"), list):
            continue
        msgs = []
        for m in c["messages"][:500]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                item = {"role": m["role"], "content": m["content"][:20000]}
                if isinstance(m.get("note"), str):
                    item["note"] = m["note"][:300]
                if m.get("rating") in ("up", "down"):
                    item["rating"] = m["rating"]
                if isinstance(m.get("file_name"), str):
                    item["file"] = {"name": m["file_name"][:100], "mime": "text/plain"}  # name only
                msgs.append(item)
        if not msgs:
            continue
        if msgs[0]["role"] != "assistant":
            msgs.insert(0, dict(GREETING_MSG))
        new_chat()
        ch = st.session_state.chats[st.session_state.current]
        persona_name, model_name = c.get("persona"), c.get("model")
        ch.update(
            title=short(str(c.get("title") or DEFAULT_TITLE), 40), auto_title=False, pinned=bool(c.get("pinned")),
            messages=msgs,
            persona=persona_name if persona_name in personas() else DEFAULT_PERSONA,
            model=model_name if model_name in MODELS else DEFAULT_MODEL,
        )
        uid = c.get("uid")
        taken = {x["uid"] for x in st.session_state.chats.values() if x is not ch}
        if isinstance(uid, str) and re.fullmatch(r"[0-9a-f]{12}", uid) and uid not in taken:
            ch["uid"] = uid
        if isinstance(c.get("created"), (int, float)):
            ch["created"] = float(c["created"])
        added += 1
    return added


# --------------------------------------------------------------------------
# Remembered settings: kept in this browser (cookies), so they come back next visit
# --------------------------------------------------------------------------

PREF_COOKIE = "nova_p"   # nova_p0, nova_p1, ... (a cookie holds ~4 KB, so long settings are split)
PREF_CHUNK, PREF_MAX = 1800, 5400


def read_pref_cookies():
    """Returns the saved text, "" if there is none yet, or None if cookies can't be read."""
    try:
        cookies = st.context.cookies
    except Exception:
        return None
    parts = []
    while f"{PREF_COOKIE}{len(parts)}" in cookies and len(parts) < 6:
        parts.append(cookies[f"{PREF_COOKIE}{len(parts)}"])
    return "".join(parts)


def decode_prefs(text):
    try:
        data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        data = zlib.decompressobj().decompress(data, 100000)  # size-capped
        out = json.loads(data.decode("utf-8"))
        return out if isinstance(out, dict) and out.get("v") == 1 else {}
    except Exception:
        return {}


def encode_prefs(prefs):
    raw = json.dumps(prefs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")


def apply_prefs(d):
    """Put saved settings into the session, checking every value."""
    ss = st.session_state
    if d.get("theme") in THEMES:
        ss.theme = d["theme"]
    if d.get("style") in STYLES:
        ss.style = d["style"]
    if d.get("speed") in SPEEDS:
        ss.speed = d["speed"]
    if isinstance(d.get("search"), bool):
        ss.use_search = d["search"]
    if isinstance(d.get("about"), str):
        ss.about_me = d["about"][:MAX_ABOUT]
    if isinstance(d.get("personas"), dict):
        for name, p in list(d["personas"].items())[:MAX_CUSTOM_PERSONAS]:
            if isinstance(name, str) and isinstance(p, dict):
                add_custom_persona(name, str(p.get("icon", "")), str(p.get("prompt", "")))
    if d.get("persona") in personas():
        ss.pref_persona = d["persona"]
    if d.get("model") in MODELS:
        ss.pref_model = d["model"]


def reset_prefs():
    ss = st.session_state
    ss.update(theme=DEFAULT_THEME, style="Balanced", speed="Normal", use_search=False, about_me="")
    ss.pop("custom_personas", None)
    ss.pop("pref_persona", None)
    ss.pop("pref_model", None)


if "prefs_loaded" not in st.session_state:  # once per visit, before any widget exists
    st.session_state.prefs_loaded = True
    _saved = read_pref_cookies()
    st.session_state.prefs_ok = _saved is not None
    if _saved:
        apply_prefs(decode_prefs(_saved))
if st.session_state.pop("_reset_prefs", False):
    reset_prefs()
    for _c in st.session_state.get("chats", {}).values():
        _c["persona"], _c["model"] = DEFAULT_PERSONA, DEFAULT_MODEL

if "chats" not in st.session_state:
    reset_chats()

chat = st.session_state.chats[st.session_state.current]
messages = chat["messages"]
cid = st.session_state.current
if chat["persona"] not in personas():  # e.g. a personality you removed
    chat["persona"] = DEFAULT_PERSONA
chat_busy = any(m.get("pending") for m in messages)  # a reply is being written in THIS chat

# Read the input first: the starter chips hide as soon as a message is sent,
# and the chat gets its title from the first message before the sidebar is drawn.
typed = st.chat_input("Message Nova...", accept_file=bool(client), file_type=FILE_TYPES, disabled=chat_busy)
prompt, upload = None, None
if typed:
    text = (getattr(typed, "text", typed) or "").strip()
    files = getattr(typed, "files", None) or []
    upload = read_upload(files[0]) if files else None
    prompt = text or ("Please look at the attached file." if upload else None)
elif "queued" in st.session_state:
    queued = st.session_state.pop("queued")
    prompt, upload = queued["text"], queued.get("file")
if prompt and chat_busy:  # one reply at a time per chat (other chats are free)
    st.toast("Hold on, this chat is still answering. Press Stop or wait.", icon="⏳")
    prompt, upload = None, None
if prompt and chat["title"] == DEFAULT_TITLE:
    chat["title"] = short(prompt)

# --------------------------------------------------------------------------
# Sidebar (drawn before the reply is typed out, so it doesn't look faded meanwhile)
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f'<div class="side-title">{logo_html(26)} Nova AI</div>', unsafe_allow_html=True)
    if st.button("✨ New chat", key="new_chat"):
        if len(messages) > 1:  # don't pile up empty chats
            new_chat()
        st.rerun()

    st.markdown('<div class="side-sub chats-label">Recents</div>', unsafe_allow_html=True)
    query = st.text_input("Search chats", key="chat_search", placeholder="🔍 Search chats, then press Enter",
                          label_visibility="collapsed").strip().lower()

    def chat_row(row_id):
        c = st.session_state.chats[row_id]
        row = st.columns([5, 1, 1], gap="small")
        icon = "⏳" if any(m.get("pending") for m in c["messages"]) else "💬"
        if row[0].button(f"{icon} {c['title']}", key=f"chat_{row_id}",
                         type="primary" if row_id == st.session_state.current else "secondary"):
            st.session_state.current = row_id
            st.rerun()
        if row[1].button("⭐" if c["pinned"] else "📌", key=f"pin_{row_id}"):
            c["pinned"] = not c["pinned"]
            st.rerun()
        if row[2].button("🗑", key=f"del_{row_id}"):
            cancel_pending(c)
            del st.session_state.chats[row_id]
            if not st.session_state.chats:
                new_chat()
            elif st.session_state.current == row_id:
                st.session_state.current = next(reversed(st.session_state.chats))
            st.rerun()

    matches = [i for i in reversed(list(st.session_state.chats))  # newest first
               if not query or query in st.session_state.chats[i]["title"].lower()
               or any(query in m["content"].lower() for m in st.session_state.chats[i]["messages"])]
    pinned_ids = [i for i in matches if st.session_state.chats[i]["pinned"]]
    other_ids = [i for i in matches if not st.session_state.chats[i]["pinned"]]
    if pinned_ids:
        st.markdown('<div class="pinned-label">Pinned</div>', unsafe_allow_html=True)
        for i in pinned_ids:
            chat_row(i)
        if other_ids:
            st.markdown('<div class="pinned-label">All chats</div>', unsafe_allow_html=True)
    for i in other_ids:
        chat_row(i)
    if query and not matches:
        st.caption("No chats match your search.")

    # -- tools for the current chat ---------------------------------------
    st.markdown('<div class="side-sub chats-label">Tools</div>', unsafe_allow_html=True)
    with st.popover("🎭 Personality & model"):
        st.caption("These apply to this chat only.")
        allp = personas()
        pending = st.session_state.pop("_set_persona", None)  # just created one
        if pending in allp:
            chat["persona"] = pending
            st.session_state[f"persona_{cid}"] = pending
        if st.session_state.get(f"persona_{cid}") not in allp:
            st.session_state.pop(f"persona_{cid}", None)
        chat["persona"] = st.selectbox(
            "Personality", list(allp), key=f"persona_{cid}",
            index=list(allp).index(chat["persona"]),
            format_func=lambda p: f"{allp[p]['icon']}  {p}")
        chat["model"] = st.selectbox("Gemini model", list(MODELS), key=f"model_{cid}",
                                     index=list(MODELS).index(chat["model"]))
        with st.expander("➕ Create your own personality"):
            n = st.session_state.get("persona_form", 0)
            p_name = st.text_input("Name", max_chars=24, key=f"pf_name_{n}")
            p_icon = st.text_input("Icon (one emoji)", value="✨", max_chars=4, key=f"pf_icon_{n}")
            p_text = st.text_area("How should it behave?", max_chars=600, key=f"pf_text_{n}",
                                  placeholder="e.g. You are a cheerful pirate who explains things simply.")
            if st.button("Add personality", key="pf_add"):
                added_name = add_custom_persona(p_name, p_icon, p_text)
                if added_name:
                    st.session_state._set_persona = added_name
                    st.session_state.persona_form = n + 1
                    st.rerun()
                else:
                    st.warning("Give it a new name and some instructions (up to 8 custom ones).")
        if chat["persona"] in st.session_state.get("custom_personas", {}):
            if st.button("🗑 Remove this personality", key="pf_remove"):
                del st.session_state.custom_personas[chat["persona"]]
                st.session_state.pop(f"persona_{cid}", None)
                chat["persona"] = DEFAULT_PERSONA
                st.rerun()

    with st.popover("🎤 Voice message"):
        if client is None:
            st.caption("Voice messages need the Gemini API key.")
        else:
            mic_n = st.session_state.get("mic_n", 0)
            audio = st.audio_input("Record a message, then send it", key=f"mic_{mic_n}")
            if audio is not None and st.button("Send voice message", key="send_voice"):
                data = audio.getvalue()
                if len(data) > MAX_FILE_BYTES:
                    st.toast("That recording is too long.", icon="⚠️")
                else:
                    st.session_state.queued = {"text": "🎤 Voice message", "file": {
                        "name": "voice-message.wav", "mime": "audio/wav", "data": data}}
                    st.session_state.mic_n = mic_n + 1
                    st.rerun()

    with st.popover("✏️ Rename chat"):
        new_name = st.text_input("Chat name", value=chat["title"], max_chars=40, key=f"rename_{cid}")
        if st.button("Save name", key="save_name"):
            chat["title"] = short(new_name, 40) or DEFAULT_TITLE
            chat["auto_title"] = False
            st.rerun()

    slug = re.sub(r"[^a-z0-9]+", "-", chat["title"].lower()).strip("-") or "chat"
    st.download_button("📥 Export chat", data=chat_markdown(chat), file_name=f"nova-{slug}.md",
                       mime="text/markdown", key="export", disabled=len(messages) < 2)

    with st.popover("💾 Backup & restore"):
        st.caption("Chats aren't stored online. Download a backup to keep them all, "
                   "and load it here later. (Attached files aren't included.)")
        st.download_button("⬇️ Download all chats", data=backup_json(), file_name="nova-backup.json",
                           mime="application/json", key="backup_dl")
        restore_n = st.session_state.get("restore_n", 0)
        backup_file = st.file_uploader("Restore from a backup", type=["json"], key=f"restore_{restore_n}")
        if backup_file is not None and st.button("Load these chats", key="restore_go"):
            try:
                if backup_file.size > 5 * 1024 * 1024:
                    raise ValueError("That file is too big to be a Nova AI backup.")
                count = restore_backup(backup_file.getvalue().decode("utf-8", "replace"))
                st.session_state.restore_n = restore_n + 1
                st.toast(f"Loaded {count} chat{'s' if count != 1 else ''}.", icon="✅")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if st.button("🧹 Clear this chat", key="clear_chat", disabled=len(messages) < 2):
        cancel_pending(chat)
        chat.update(title=DEFAULT_TITLE, auto_title=True, messages=[dict(GREETING_MSG)],
                    bot=ChatBot(), editing=False)
        st.rerun()

    with st.popover("🗑 Delete all chats"):
        st.markdown("This permanently deletes **every** chat in this session.")
        if st.button("Yes, delete everything", key="confirm_delete_all"):
            reset_chats()
            st.rerun()

    st.caption(f"{len(messages) - 1} messages · ~{estimate_tokens(messages)} tokens in this chat")

    st.markdown('<div class="side-sub chats-label">Preferences</div>', unsafe_allow_html=True)
    with st.popover("⚙️ Settings"):
        st.selectbox("Color theme", list(THEMES), key="theme")
        st.selectbox("Reply style", list(STYLES), key="style")
        st.select_slider("Typing speed", options=list(SPEEDS), key="speed")
        st.text_area("About you (Nova remembers this in every chat)", key="about_me", max_chars=MAX_ABOUT, height=100,
                     placeholder="e.g. My name is Sam, I'm in 9th grade and I love space.")
        st.toggle("🌐 Search the web", key="use_search", disabled=client is None,
                  help="Lets Gemini use Google Search for current information and show its sources.")
        if st.session_state.get("prefs_ok"):
            st.caption("Your settings, personalities and 'About you' are remembered in this browser.")
            if st.session_state.get("prefs_too_big"):
                st.warning("That's more than this browser can remember. Shorten your personalities or 'About you'.")
            if st.button("↺ Reset all settings", key="reset_prefs"):
                st.session_state._reset_prefs = True
                st.rerun()

    with st.popover("ℹ️ About"):
        st.markdown(
            "**Nova AI**: a chatbot powered by Google's Gemini models"
            + ("." if client else " (currently in offline mode with a simple rule-based bot).")
            + "\n\n- Type `12 * (3 + 4)` for instant math\n"
            "- Attach an image, PDF or text file with the **+** in the message box\n"
            "- 🎤 sends a voice message; 🔊 reads the latest reply aloud\n"
            "- 📌 pins a chat to the top; 🔁 regenerates and ✏️ edits your last message\n"
            "- Chats aren't stored online: use **Backup & restore** to keep them all\n"
            "- Turn on **Search the web** in Settings for current news and prices"
        )

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

persona = personas()[chat["persona"]]
AVATARS = {"user": USER_AVATAR, "assistant": persona["icon"]}

st.markdown(full_css(st.session_state.theme), unsafe_allow_html=True)

if client:
    status_html = f'<span class="dot"></span>{persona["icon"]} {chat["persona"]} · {chat["model"]}'

else:
    status_html = '<span class="dot off"></span>Offline mode · rule-based bot'

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-logo" style="margin-bottom:.6rem">{logo_html(64)}</div>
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
# Conversation
# --------------------------------------------------------------------------

USER_MARK = '<span class="user-msg"></span>'  # lets CSS style user bubbles


def render_body(msg):
    if msg["role"] == "user":
        st.markdown(USER_MARK, unsafe_allow_html=True)
    st.markdown(msg["content"])  # message text itself is never rendered as raw HTML
    f = msg.get("file")
    if f:
        if f.get("data") and f["mime"].startswith("image/"):
            st.image(f["data"], width=220)
        if f.get("data") and f["mime"].startswith("audio/"):
            st.audio(f["data"], format=f["mime"])
        st.markdown(f'<span class="attach-tag">📎 {html.escape(f["name"])}</span>', unsafe_allow_html=True)
    if msg.get("note"):
        st.markdown(f'<span class="fallback-note">⚡ {html.escape(msg["note"])}</span>', unsafe_allow_html=True)


def truncate_to(i):
    """Drop message i and everything after it."""
    del messages[i:]
    if len(messages) == 1 and chat["auto_title"]:
        chat["title"] = DEFAULT_TITLE


def speak_widget(text):
    """Read-aloud buttons using the browser's own voice (no API needed)."""
    clean = re.sub(r"\*\*Sources:\*\*.*", "", text, flags=re.S)
    clean = re.sub(r"[*_`#>\[\]]+", "", clean)[:4000]
    payload = json.dumps(clean).replace("<", "\\u003c")  # keeps reply text from ever closing the script
    page = (
        """<div style="font-family:sans-serif;display:flex;gap:8px">
        <button id="p" style="padding:6px 12px;border-radius:10px;border:1px solid #556;background:#14183a;color:#eef;cursor:pointer">▶ Read aloud</button>
        <button id="s" style="padding:6px 12px;border-radius:10px;border:1px solid #556;background:#14183a;color:#eef;cursor:pointer">⏹ Stop</button>
        </div><script>
        const t = %s;
        document.getElementById('p').onclick = () => { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(t)); };
        document.getElementById('s').onclick = () => speechSynthesis.cancel();
        </script>""" % payload)
    if hasattr(st, "iframe"):
        st.iframe(page, height=48)
    else:  # older Streamlit
        components.html(page, height=48)


def toolbar(i):
    """Copy / Listen / Regenerate / 👍 👎 under replies, Edit under your last message."""
    msg = messages[i]
    last_user = max((j for j, m in enumerate(messages) if m["role"] == "user"), default=None)
    if msg["role"] == "assistant" and i > 0:
        is_last = i == len(messages) - 1
        bar = st.columns([1.4] + ([1.5, 1.9] if is_last else []) + [.8, .8, 1.2 if is_last else 4], gap="small")
        with bar[0].popover("📋 Copy"):
            st.code(msg["content"], language=None, wrap_lines=True)
        if is_last:
            with bar[1].popover("🔊 Listen"):
                speak_widget(msg["content"])
            if bar[2].button("🔁 Regenerate", key=f"regen_{cid}_{i}"):
                user_msg = messages[i - 1]
                truncate_to(i - 1)
                st.session_state.queued = {"text": user_msg["content"], "file": user_msg.get("file")}
                st.rerun()
        for kind, label, col in (("up", "👍", bar[-3]), ("down", "👎", bar[-2])):
            if col.button(label + (" ✓" if msg.get("rating") == kind else ""), key=f"rate_{kind}_{cid}_{i}"):
                msg["rating"] = None if msg.get("rating") == kind else kind
                st.rerun()
    elif msg["role"] == "user" and i == last_user:
        bar = st.columns([1.5, 4.5], gap="small")
        if bar[0].button("✏️ Edit", key=f"editbtn_{cid}_{i}"):
            chat["editing"] = True
            st.rerun()


def edit_box(i):
    msg = messages[i]
    new_text = st.text_area("Edit your message", value=msg["content"], key=f"edit_{cid}_{i}",
                            label_visibility="collapsed")
    cols = st.columns([1.6, 1.3, 3], gap="small")
    if cols[0].button("✅ Send edit", key=f"save_edit_{cid}_{i}") and new_text.strip():
        truncate_to(i)
        chat["editing"] = False
        st.session_state.queued = {"text": new_text.strip(), "file": msg.get("file")}
        st.rerun()
    if cols[1].button("✖ Cancel", key=f"cancel_edit_{cid}_{i}"):
        chat["editing"] = False
        st.rerun()


@st.fragment(run_every=0.1)
def live_message(msg, key):
    """Shows a reply while it is being written (by a background thread). Only this
    little part of the page refreshes, so you can use the rest of the app meanwhile."""
    if not msg.get("pending"):
        st.rerun()  # finished: redraw the whole page (buttons, sidebar, saving)
        return
    if msg["content"]:
        st.markdown(msg["content"] + " ▌")
    else:
        st.markdown('<span class="thinking">Thinking<span>.</span><span>.</span><span>.</span></span>',
                    unsafe_allow_html=True)
    if st.button("⏹ Stop", key=f"stop_{key}"):
        msg["cancel"] = True


for i, msg in enumerate(messages):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        last_user_i = max((j for j, m in enumerate(messages) if m["role"] == "user"), default=None)
        if msg.get("pending"):
            live_message(msg, f"{cid}_{i}")
        elif chat["editing"] and msg["role"] == "user" and i == last_user_i and not prompt:
            st.markdown(USER_MARK, unsafe_allow_html=True)
            edit_box(i)
        else:
            render_body(msg)
            if not prompt and not chat_busy:  # no buttons while a reply is being written
                toolbar(i)

# Starter prompts, shown only before the conversation begins.
if len(messages) == 1 and not prompt:
    cols = st.columns(2)
    for i, text in enumerate(chat.get("tips") or SUGGESTIONS):
        if cols[i % 2].button(text, key=f"sugg{i}"):
            st.session_state.queued = {"text": text, "file": None}
            st.rerun()


def is_busy(exc):
    s = str(exc)
    return any(code in s for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


def finish_reason(chunk):
    try:
        return chunk.candidates[0].finish_reason
    except Exception:
        return None


def build_request():
    """Collect everything the AI call needs. Runs in the page; the background thread
    only gets this plain copy (it can't touch the page)."""
    history = [m for m in messages if m["content"]][-HISTORY_LIMIT:]
    while history and history[0]["role"] != "user":  # must start with a user message
        history = history[1:]
    f = messages[-1].get("file")  # the file goes with your newest message
    search = bool(st.session_state.use_search)
    system = personas()[chat["persona"]]["prompt"] + " " + STYLES[st.session_state.style]
    about = st.session_state.about_me.strip()[:MAX_ABOUT]
    if about:
        system += " Here is what the user told you about themselves: " + about
    if search:
        system += " You can search the web. Use it for anything current, and answer from what you find."
    else:
        system += NO_CURRENT_EVENTS_NOTE
    if f and f.get("mime", "").startswith("audio/"):
        system += " The user's newest message includes an audio recording. Listen to it and reply to what they say."
    return {"history": [(m["role"], m["content"]) for m in history], "file": f, "system": system,
            "search": search, "chosen": MODELS[chat["model"]]}


def gemini_reply_stream(req, info):
    """Yield the reply text piece by piece. Retries with a short wait when a model
    is rate-limited, then falls back to the other models. info["used"] gets the
    model that answered. Runs in a background thread, so no st.* calls in here."""
    contents = [
        types.Content(role="user" if role == "user" else "model", parts=[types.Part(text=text)])
        for role, text in req["history"]
    ]
    f = req["file"]
    if f and f.get("data") and contents and contents[-1].role == "user":
        contents[-1].parts.append(types.Part.from_bytes(data=f["data"], mime_type=f["mime"]))

    search, system, chosen = req["search"], req["system"], req["chosen"]
    order = [chosen] + [m for m in MODEL_ORDER if m != chosen]
    sources = {}

    def collect_sources(chunk):
        try:
            for g in chunk.candidates[0].grounding_metadata.grounding_chunks or []:
                uri = g.web.uri or ""
                if uri.startswith(("http://", "https://")):
                    sources.setdefault(uri, re.sub(r"[\[\]()]", "", g.web.title or uri)[:60])
        except Exception:
            pass

    def open_stream(model, fast, use_search):
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=MAX_TOKENS,
            tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            # Minimal "thinking" gives much quicker first words for a chat app.
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL") if fast else None,
        )
        return client.models.generate_content_stream(model=model, contents=contents, config=config)

    last_error = None
    for model in order:
        fast, attempt = True, 0
        while attempt < RETRIES:
            try:
                stream = iter(open_stream(model, fast, search))
                first = next(stream, None)  # surfaces errors before any text is shown
            except Exception as exc:
                if is_busy(exc):
                    last_error = exc
                    attempt += 1
                    if attempt < RETRIES:
                        time.sleep(2 ** (attempt - 1))  # 1s, 2s
                    continue
                if fast:  # this model may not accept the thinking setting
                    fast = False
                    continue
                if search:  # web search may not be available on this key or model
                    search = False
                    info["no_search"] = True
                    continue
                raise
            info["used"] = model
            finish = None
            for chunk in itertools.chain([] if first is None else [first], stream):
                if chunk.text:
                    yield chunk.text
                collect_sources(chunk)
                finish = finish_reason(chunk) or finish
            if sources:
                yield "\n\n**Sources:** " + ", ".join(f"[{t}]({u})" for u, t in list(sources.items())[:5])
            if finish and "MAX_TOKENS" in str(finish):  # say so instead of silently stopping
                yield "\n\n*(Reply was cut off at the length limit. Ask me to continue.)*"
            return
    raise last_error or RuntimeError("No model is available right now.")


def smooth(pieces, speed):
    """Re-slice text into small pieces with a short pause, so it types out
    evenly even when the API sends big chunks at once."""
    base_step, delay = speed
    for piece in pieces:
        n = len(piece)
        step = max(base_step, n // 60)  # very long chunks speed up so we never lag behind
        for i in range(0, n, step):
            yield piece[i:i + step]
            if delay:
                time.sleep(delay)


def name_chat(c, first_message, temp_title):
    """Background thread: ask a small, fast model for a short title, like Claude does.
    Until it answers (or if it can't), the chat keeps the start of your message as its name."""
    ask = ("Write a short title for a chat that starts with the message below. Use 2 to 5 words, "
           "sentence case, no quotes, no ending punctuation. Reply with the title only.\n\nMessage:\n"
           + first_message[:500])
    for thinking in (types.ThinkingConfig(thinking_level="MINIMAL"), None):
        try:
            result = client.models.generate_content(
                model=MODEL_ORDER[-1],  # the lightest model
                contents=ask,
                config=types.GenerateContentConfig(max_output_tokens=30, thinking_config=thinking),
            )
            title = (result.text or "").strip().split("\n")[0]
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)  # [text](link) -> text
            title = re.sub(r"[\[\]()*_`~<>#]", "", title).strip(" .\"'")[:40]
            if title and c["auto_title"] and c["title"] == temp_title:  # not renamed or replaced meanwhile
                c["title"] = title
            return
        except Exception:
            continue


def write_reply(msg, pieces, speed, info, model_label):
    """Background thread: types the reply into `msg` bit by bit. Because it lives on
    its own, you can switch to another chat and this one keeps going."""
    text = ""
    try:
        for piece in smooth(pieces, speed):
            if msg.get("cancel"):
                break
            text += piece
            msg["content"] = text
        if msg.get("cancel"):
            if hasattr(pieces, "close"):
                pieces.close()
            msg["content"] = text or "*(Stopped.)*"
        elif not text:
            msg["content"] = "Sorry, I got an empty reply. Please try rephrasing."
    except Exception as exc:  # bad key, rate limit, network, etc.
        error = f"Sorry, I couldn't reach the AI right now ({type(exc).__name__}: {str(exc)[:200]})"
        msg["content"] = (text + "\n\n" if text else "") + error
    notes = []
    used = info.get("used")
    if used and used != MODELS[model_label]:
        notes.append(f"{model_label} was busy or rate-limited, so {MODEL_LABEL.get(used, used)} answered instead.")
    if info.get("no_search"):
        notes.append("Web search wasn't available, so I answered without it.")
    if notes:
        msg["note"] = " ".join(notes)
    msg["pending"] = False  # last: tells the page the reply is complete


if prompt:
    chat["editing"] = False
    user_msg = {"role": "user", "content": prompt}
    if upload:
        for m in messages:  # keep file bytes only for the newest attachment
            if m.get("file"):
                m["file"] = {"name": m["file"]["name"], "mime": m["file"]["mime"]}
        user_msg["file"] = upload
    messages.append(user_msg)

    info = {}
    math_answer = try_math(prompt)  # instant and exact, no API call
    if math_answer is not None:
        pieces = [math_answer]
    elif client is None:
        pieces = [chat["bot"].reply(prompt)]
    else:
        pieces = gemini_reply_stream(build_request(), info)
    reply = {"role": "assistant", "content": "", "pending": True}
    messages.append(reply)
    threading.Thread(target=write_reply, daemon=True,
                     args=(reply, pieces, SPEEDS[st.session_state.speed], info, chat["model"])).start()
    if client and math_answer is None and chat["auto_title"] and sum(m["role"] == "user" for m in messages) == 1:
        threading.Thread(target=name_chat, daemon=True, args=(chat, prompt, chat["title"])).start()
    st.rerun()  # redraw: the reply now shows up and keeps filling in


@st.fragment(run_every=0.5)
def watch_background_replies(seen):
    """Replies keep being written in chats you've switched away from. When one
    finishes (or is stopped), redraw the page so its ⏳ disappears and it gets saved."""
    now = {id(m) for c in st.session_state.chats.values() for m in c["messages"] if m.get("pending")}
    if now != seen:
        st.rerun()


_pending_now = {id(m) for c in st.session_state.chats.values() for m in c["messages"] if m.get("pending")}
if _pending_now:
    watch_background_replies(_pending_now)


def save_prefs_in_browser():
    """Writes the settings into cookies using a tiny hidden page. It is drawn on every run
    with the same content, so the browser only runs it when something actually changed."""
    if not st.session_state.get("prefs_ok"):
        return
    ss = st.session_state
    encoded = encode_prefs({"v": 1, "theme": ss.theme, "style": ss.style, "speed": ss.speed,
                            "search": bool(ss.use_search), "about": ss.about_me,
                            "personas": ss.get("custom_personas", {}),
                            "persona": chat["persona"], "model": chat["model"]})
    ss.prefs_too_big = len(encoded) > PREF_MAX
    if ss.prefs_too_big:
        return
    chunks = [encoded[i:i + PREF_CHUNK] for i in range(0, len(encoded), PREF_CHUNK)]
    page = """<script>
    const chunks = %s;
    try {
      const doc = window.parent.document;
      const secure = window.parent.location.protocol === "https:" ? "; Secure" : "";
      for (let i = 0; i < 6; i++) {
        const base = "nova_p" + i + "=";
        doc.cookie = i < chunks.length
          ? base + chunks[i] + "; max-age=31536000; path=/; SameSite=Lax" + secure
          : base + "; max-age=0; path=/";
      }
    } catch (e) {}
    </script>""" % json.dumps(chunks)
    with st.container(key="prefs_writer"):
        if hasattr(st, "iframe"):
            st.iframe(page, height=1)
        else:
            components.html(page, height=1)


save_prefs_in_browser()
