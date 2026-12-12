"""Streamlit chat app powered by the Gemini API.

Falls back to the rule-based bot in Chatbot.py when no API key is configured.
Set GEMINI_API_KEY in Streamlit Cloud: Settings -> Secrets.
"""

import os

import streamlit as st

try:
    from Chatbot import ChatBot, try_math
except ImportError:
    from chatbot import ChatBot, try_math

MODEL = "gemini-3.8-flash"   # change here if Google renames or retires the model
MAX_TOKENS = 1000            # caps the length of each reply
HISTORY_LIMIT = 20           # only the last N messages are sent each turn
SYSTEM_PROMPT = (
    "You are a friendly, helpful AI assistant in a small web chat app. "
    "Keep answers clear and reasonably concise."
)

st.set_page_config(page_title="AI Chatbot", page_icon="💬")
st.title("💬 AI Chatbot")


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

    client = genai.Client(api_key=api_key)
    st.caption(f"Powered by Gemini ({MODEL}).")
else:
    client = None
    st.warning(
        "No API key found, so this is running the simple rule-based bot. "
        "Add GEMINI_API_KEY under Settings -> Secrets to enable the AI."
    )

if "bot" not in st.session_state:
    st.session_state.bot = ChatBot()
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def gemini_reply_stream():
    """Yield the reply text piece by piece."""
    history = [m for m in st.session_state.messages if m["content"]]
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
    stream = client.models.generate_content_stream(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=MAX_TOKENS,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


if prompt := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        math_answer = try_math(prompt)  # instant and exact, no API call
        if math_answer is not None:
            answer = math_answer
            st.markdown(answer)
        elif client is None:
            answer = st.session_state.bot.reply(prompt)
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(gemini_reply_stream())
                if not answer:
                    answer = "Sorry, I got an empty reply. Please try rephrasing."
                    st.markdown(answer)
            except Exception as exc:  # bad key, rate limit, network, etc.
                answer = (
                    "Sorry, I couldn't reach the AI right now "
                    f"({type(exc).__name__}: {str(exc)[:200]})"
                )
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Hi! Ask me anything."}
        ]
        st.session_state.bot = ChatBot()
        st.rerun()
