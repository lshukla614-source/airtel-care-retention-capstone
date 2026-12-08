import streamlit as st
from guards import RateLimiter, check_input
from mock_llm import REFUSAL
from rag import KnowledgeBaseRAG

st.set_page_config(page_title="Airtel Care & Retention Assistant", layout="centered")
st.title("Airtel Care & Retention Assistant")
st.caption("Grounded on internal policy articles with input guardrails and rate limiting.")

if "rag" not in st.session_state:
    st.session_state.rag = KnowledgeBaseRAG()
if "limiter" not in st.session_state:
    st.session_state.limiter = RateLimiter(max_calls=10, window_seconds=60.0)
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Session Controls")
    if st.button("Clear Conversation"):
        st.session_state.history = []
    st.write(f"Messages in session: {len(st.session_state.history)}")

user_query = st.text_input("Ask a customer care question:", key="query_input")

if st.button("Submit", key="submit_btn"):
    decision = check_input(user_query)
    if decision == "empty":
        st.warning("Please enter a non-empty question.")
    elif decision == "too_long":
        st.error("Blocked by guard: input exceeds 300 characters.")
    elif decision == "repeated_chars":
        st.error("Blocked by guard: repeated character spam detected.")
    elif decision == "blocked_keyword":
        st.error(f"Blocked by guard: {REFUSAL}")
    else:
        if not st.session_state.limiter.allow():
            st.error("Rate limit exceeded: please wait before sending more requests.")
        else:
            ans, citations = st.session_state.rag.answer(user_query)
            st.session_state.history.append(
                {
                    "question": user_query,
                    "answer": ans,
                    "citations": [c["article_id"] for c in citations],
                }
            )
            st.success(ans)
            if citations:
                st.info("Citations: " + ", ".join(f"{c['article_id']} ({c['title']})" for c in citations))

if st.session_state.history:
    st.subheader("Conversation History")
    for item in reversed(st.session_state.history):
        st.markdown(f"**Customer:** {item['question']}")
        st.markdown(f"**Assistant:** {item['answer']}")
        if item["citations"]:
            st.caption("Sources: " + ", ".join(item["citations"]))