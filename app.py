"""
app.py
------
Streamlit chat interface for the RAG-based CV chatbot.

The retriever and chain are initialized once per session using
st.session_state to avoid reloading the embedding model on every query.

Run:
    streamlit run app.py
"""

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.rag_chain import build_chain, invoke

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CV Chatbot",
    page_icon=None,
    layout="centered",
)

st.title("CV Chatbot")
st.caption("Consulta informacion del CV usando inteligencia artificial (RAG + Groq).")

# ---------------------------------------------------------------------------
# Initialize chain and retriever once per session
# ---------------------------------------------------------------------------

if "chain" not in st.session_state:
    with st.spinner("Cargando modelo y conectando a la base de conocimiento..."):
        try:
            chain, retriever = build_chain()
            st.session_state.chain = chain
            st.session_state.retriever = retriever
        except Exception as exc:
            st.error(f"Error al inicializar el sistema: {exc}")
            st.stop()

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Contexto recuperado del CV"):
                for i, doc in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Fragmento {i}**")
                    st.text(doc.page_content)
                    st.divider()

# ---------------------------------------------------------------------------
# Handle new user input
# ---------------------------------------------------------------------------

question = st.chat_input("Escribe tu pregunta sobre el CV...")

if question:
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Buscando informacion relevante y generando respuesta..."):
            try:
                # Build LangChain message history from stored messages
                chat_history = []
                for msg in st.session_state.messages:
                    if msg["role"] == "user":
                        chat_history.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        chat_history.append(AIMessage(content=msg["content"]))

                result = invoke(
                    question=question,
                    chain=st.session_state.chain,
                    retriever=st.session_state.retriever,
                    chat_history=chat_history,
                )
                st.markdown(result.answer)

                if result.source_documents:
                    with st.expander("Contexto recuperado del CV"):
                        for i, doc in enumerate(result.source_documents, start=1):
                            st.markdown(f"**Fragmento {i}**")
                            st.text(doc.page_content)
                            st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.answer,
                    "sources": result.source_documents,
                })

            except Exception as exc:
                error_msg = f"Error al generar la respuesta: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sources": [],
                })
