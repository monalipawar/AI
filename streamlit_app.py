"""Streamlit web interface for the from-scratch chatbot in Chatbot.py."""

import streamlit as st

# The repo file is named Chatbot.py; fall back to chatbot.py if it gets renamed.
try:
    from Chatbot import ChatBot
except ImportError:
    from chatbot import ChatBot

st.set_page_config(page_title="Chatbot", page_icon="💬")
st.title("💬 Chatbot")
st.caption(
    "Built from scratch, no API key and no ML libraries. "
    "Try: 'hello', 'what is 12 * (3 + 4)', 'my name is Sam', "
    "or teach it with 'teach: question => answer'."
)

# Keep one bot (so it remembers your name and what you teach it) and the chat history.
if "bot" not in st.session_state:
    st.session_state.bot = ChatBot()
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me something, or try a math question."}
    ]

# Show the conversation so far.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle a new message.
if prompt := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    answer = st.session_state.bot.reply(prompt)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.bot = ChatBot()
        st.rerun()
