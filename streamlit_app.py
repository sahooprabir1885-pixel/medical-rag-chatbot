import os
import requests
import streamlit as st

st.set_page_config(
    page_title="Medical RAG Chatbot",
    page_icon="🩺",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("🩺 Medical RAG Chatbot")
st.caption("Ask questions against the supplied medical reference.")

with st.sidebar:
    st.header("About")
    st.write(
        "This application retrieves relevant passages from the supplied PDF "
        "and uses an LLM to generate a grounded response."
    )
    st.warning(
        "Educational use only. This is not a diagnostic or treatment tool. "
        "The reference is an older edition and may not reflect current guidance."
    )
    top_k = st.slider("Retrieved passages", 1, 10, 5)

question = st.chat_input("Ask a medical-information question...")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the medical reference..."):
            try:
                response = requests.post(
                    f"{API_URL}/api/chat",
                    json={"question": question, "top_k": top_k},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                st.markdown(data["answer"])

                with st.expander("Retrieved sources"):
                    for source in data["sources"]:
                        st.markdown(
                            f"**Page {source['page']}** · similarity {source['score']}"
                        )
                        st.caption(source["text"])

                st.caption(data["disclaimer"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": data["answer"]}
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
