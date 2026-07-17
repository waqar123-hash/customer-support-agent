"""
streamlit_app.py
-----------------
A simple, professional web-based chat UI for the Customer Support Agent.

Run with:
    streamlit run streamlit_app.py

This gives you a real chat window in your browser instead of a plain
terminal — much better for demos and for actual customers to use.
"""

import uuid
import streamlit as st

from agent import run_agent

st.set_page_config(page_title="Nova - Customer Support", page_icon="💬", layout="centered")

# ---------------------------------------------------------------------------
# Session setup: each browser tab gets its own conversation memory
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm Nova, your customer support assistant. Ask me about an order, our return policy, warranty, or anything else!"}
    ]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("💬 Nova — Customer Support Agent")
st.caption("Powered by a LangChain AI agent with order lookup, FAQ search, and calculator tools.")

with st.sidebar:
    st.header("About Nova")
    st.write(
        "Nova is an AI agent that can:\n"
        "- 🔍 Look up your order status\n"
        "- 📖 Answer policy/FAQ questions\n"
        "- 🧮 Calculate refunds/discounts\n"
        "- 🌐 Search the web for anything else\n"
    )
    st.divider()
    st.write("**Try asking:**")
    st.code("What's the status of order ORD1001?", language=None)
    st.code("What is your return policy?", language=None)
    st.code("My order ORD1002 costs how much, and what's a 15% refund?", language=None)
    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Conversation cleared. How can I help you?"}
        ]
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            meta = msg["meta"]
            badge = "🔴 Escalated to human" if meta["escalate_to_human"] else "🟢 Resolved" if meta["resolved"] else "🟡 In progress"
            st.caption(f"{badge} · intent: `{meta['intent']}` · confidence: {meta['confidence']:.0%}")

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run the agent and show a spinner while it thinks
    with st.chat_message("assistant"):
        with st.spinner("Nova is thinking..."):
            response = run_agent(user_input, session_id=st.session_state.session_id)
        st.markdown(response.answer)
        badge = (
            "🔴 Escalated to human" if response.escalate_to_human
            else "🟢 Resolved" if response.resolved
            else "🟡 In progress"
        )
        st.caption(f"{badge} · intent: `{response.intent}` · confidence: {response.confidence:.0%}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": response.answer,
        "meta": response.model_dump(),
    })
