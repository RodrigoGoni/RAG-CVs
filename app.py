"""
app.py
------
Streamlit multi-agent CV chatbot interface.

Features:
- Auto-detects which team member(s) are mentioned in the query
- Uses a dedicated RAG agent per person (separate Qdrant collection)
- Responds with one answer per person when multiple are queried
- Defaults to the configured DEFAULT_AGENT when no person is mentioned

Stack: vLLM (local GPU) + Qdrant (local) + HuggingFace embeddings

Run:
    streamlit run app.py
"""

import time

import requests
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.orchestrator import preload_agents, run
from src import config


def _vllm_ready() -> bool:
    """Return True if the vLLM health endpoint responds OK."""
    try:
        r = requests.get(f"{config.VLLM_BASE_URL.rstrip('/v1')}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _wait_vllm(placeholder, timeout: int = 1200) -> bool:
    """
    Poll vLLM health endpoint up to `timeout` seconds.
    Updates a Streamlit placeholder with a spinner message.
    Returns True when ready, False on timeout.
    """
    start = time.time()
    while time.time() - start < timeout:
        if _vllm_ready():
            return True
        elapsed = int(time.time() - start)
        msg = (
            f"⏳ Esperando que vLLM termine de compilar el modelo… "
            f"({elapsed}s / ~600s en primera ejecución)\n\n"
            "_Los pesos están en GPU. torch.inductor está compilando CUDA kernels._"
        )
        placeholder.info(msg)
        time.sleep(5)
    return False

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CV Chatbot",
    page_icon=None,
    layout="centered",
)

st.title("CV Chatbot")
st.caption(
    "Consulta información de los CVs del equipo · "
    "RAG + vLLM local (Qwen2.5-32B) + Qdrant"
)

# ---------------------------------------------------------------------------
# One-time agent initialization (cached in session state)
# ---------------------------------------------------------------------------

if "agents_ready" not in st.session_state:
    vllm_placeholder = st.empty()
    if not _vllm_ready():
        ready = _wait_vllm(vllm_placeholder)
        if not ready:
            st.error("vLLM no respondió en 20 minutos. Verificá `docker logs rag_vllm`.")
            st.stop()
    vllm_placeholder.empty()
    with st.spinner("Cargando agentes y conectando a la base de conocimiento…"):
        try:
            preload_agents()
            st.session_state.agents_ready = True
        except Exception as exc:
            st.error(f"Error al inicializar los agentes: {exc}")
            st.stop()

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            # Each assistant turn may contain multiple agent responses
            for agent_resp in msg["agent_responses"]:
                agents_count = len(msg["agent_responses"])
                is_synthesis = agent_resp.get("agent_slug") == "synthesis"
                if agents_count > 1 or is_synthesis:
                    st.markdown(f"### {agent_resp['display_name']}")
                st.markdown(agent_resp["answer"])
                if agent_resp.get("sources"):
                    with st.expander(f"Contexto — {agent_resp['display_name']}"):
                        for i, doc in enumerate(agent_resp["sources"], 1):
                            author = doc.metadata.get("author") or doc.metadata.get("agent", "")
                            label = f"**Fragmento {i}**" + (f" *(de {author})*" if author else "")
                            st.markdown(label)
                            st.text(doc.page_content)
                            st.divider()
        else:
            st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Handle new user input
# ---------------------------------------------------------------------------

question = st.chat_input("Pregunta sobre el CV…  (ej: '¿qué experiencia tiene Tomás?')")

if question:
    # Show user message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Build LangChain history for context.
    # Use messages[:-1] to exclude the current question (just appended above)
    # so it doesn't appear twice in the prompt (once in history, once as {question}).
    chat_history = []
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            # Flatten multi-agent answers into a single AI turn for history
            combined = "\n\n".join(
                f"[{r['display_name']}]: {r['answer']}"
                for r in msg["agent_responses"]
            )
            chat_history.append(AIMessage(content=combined))

    # Invoke orchestrator
    with st.chat_message("assistant"):
        with st.spinner("Buscando información relevante y generando respuesta…"):
            try:
                results = run(question=question, chat_history=chat_history)

                agent_responses = []
                for result in results:
                    is_synthesis = result.agent_slug == "synthesis"
                    if len(results) > 1 or is_synthesis:
                        st.markdown(f"### {result.display_name}")
                    st.markdown(result.answer)
                    if result.source_documents:
                        with st.expander(f"Contexto — {result.display_name}"):
                            for i, doc in enumerate(result.source_documents, 1):
                                author = doc.metadata.get("author") or doc.metadata.get("agent", "")
                                label = f"**Fragmento {i}**" + (f" *(de {author})*" if author else "")
                                st.markdown(label)
                                st.text(doc.page_content)
                                st.divider()
                    agent_responses.append({
                        "agent_slug": result.agent_slug,
                        "display_name": result.display_name,
                        "answer": result.answer,
                        "sources": result.source_documents,
                    })

                st.session_state.messages.append({
                    "role": "assistant",
                    "agent_responses": agent_responses,
                })

            except Exception as exc:
                err_str = str(exc)
                if "Connection error" in err_str or "connect" in err_str.lower():
                    error_msg = (
                        "⏳ vLLM aún no está listo (compilando CUDA kernels). "
                        "Esperá unos minutos y volvé a preguntar.\n\n"
                        f"_Detalle: {err_str}_"
                    )
                else:
                    error_msg = f"Error al generar la respuesta: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "agent_responses": [{
                        "display_name": "Sistema",
                        "answer": error_msg,
                        "sources": [],
                    }],
                })
