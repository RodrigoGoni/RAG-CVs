# RAG CV Chatbot — Multi-Agente (rama `feature/multi-agent`)

> **Nota:** La versión RAG simple original (Pinecone + Groq) vive en la rama `main`.  
> Esta rama implementa un sistema **multi-agente local** con Qdrant + vLLM + LangGraph.

Chatbot que responde preguntas sobre múltiples CVs usando **Retrieval-Augmented Generation (RAG)** con un sistema de **agentes por persona** orquestado mediante **LangGraph**.  
Cada persona tiene su propio agente RAG, colección Qdrant y prompt especializado.  
El LLM se ejecuta **completamente local** en GPU mediante **vLLM** (`Qwen2.5-32B-Instruct-AWQ`).

---

## Demo

[![Demo del sistema](docs/demo-thumbnail.png)](https://github.com/RodrigoGoni/RAG-CVs/blob/main/docs/demo.mp4)

---

## Sistema multi-agente — Diagrama de flujo

El flujo está implementado como un **StateGraph de LangGraph** compilado.  
Las líneas punteadas representan el **conditional edge** (decisión tomada con `re.match`).

![Diagrama de flujo del sistema multi-agente](docs/agent_flow.png)

| Nodo | Función |
|---|---|
| `route_node` | `re.search()` sobre la query detecta qué personas se mencionan |
| conditional edge | `re.match(r'^single$', route_type)` elige la rama |
| `rag_single_node` | Invoca 1 `PersonAgent` con su colección Qdrant propia |
| `rag_multi_node` | `ThreadPoolExecutor` — N agentes en paralelo, cada uno solo habla de sí mismo |
| `synthesize_node` | LLM combina las respuestas individuales en una comparación unificada |

---

## Arquitectura general

```
Pregunta del usuario
        │
        ▼
  route_node  ──  re.search() detecta slugs (rodrigo / tomas / ambos)
        │
        │  conditional_edge  re.match(r'^single$', route_type)
        ├─── single ──► PersonAgent(slug)  ──► Qdrant cv_{slug}       ──► Respuesta
        │
        └─── multi  ──► PersonAgent × N  (paralelo)  ──► Qdrant cv_*
                              │
                        synthesize_node  ──► LLM combina sin alucinar ──► Comparación
```

---

## Estructura del proyecto

```
RAG-CVs/
├── .env                      # Credenciales reales (NO subir al repo)
├── .env.example              # Plantilla de variables de entorno
├── .gitignore
├── README.md
├── requirements.txt
├── docker-compose.yml        # Qdrant + vLLM + app
├── Dockerfile.app
├── data/
│   └── cvs/                  # CVs en PDF por persona (NO subir al repo)
│       ├── rodrigo.pdf
│       └── tomas.pdf
├── docs/
│   └── agent_flow.png        # Diagrama del grafo LangGraph
└── src/
    ├── config.py             # Configuración: Qdrant, vLLM, agentes
    ├── ingestion.py          # Indexación por persona: --agent rodrigo|tomas|all
    ├── retriever.py          # QdrantVectorStore retriever (por colección)
    ├── rag_chain.py          # Shim: re-exporta run() y preload_agents()
    └── agents/
        ├── registry.py       # Catálogo de agentes (slug → nombre, colección)
        ├── person_agent.py   # PersonAgent: retriever + prompt + chain por persona
        ├── router.py         # Detección: keywords + fallback LLM
        ├── graph.py          # LangGraph StateGraph compilado (flujo principal)
        └── orchestrator.py   # API pública: run() delega en rag_graph.invoke()
```

---

## Requisitos previos

- Python 3.10 o superior
- Docker + Docker Compose
- GPU NVIDIA con ≥ 24 GB VRAM (probado en RTX A5000 24 GB)
- `nvidia-container-toolkit` instalado y configurado

---

## Setup

### 1. Clonar el repositorio y moverse a la rama

```bash
git clone <url-del-repo>
cd RAG-CVs
git checkout feature/multi-agent
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configurar variables de entorno

```bash
cp .env.example .env
```

Para desarrollo local (sin Docker):

```env
QDRANT_URL=http://localhost:6333
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ
VLLM_API_KEY=no-key
DEFAULT_AGENT=rodrigo
```

### 4. Agregar los CVs

```
data/cvs/rodrigo.pdf
data/cvs/tomas.pdf
```

### 5. Levantar Qdrant y vLLM con Docker

```bash
# Solo Qdrant (para desarrollo local con Streamlit fuera de Docker)
docker compose up qdrant -d

# Stack completo
docker compose up -d
```

> vLLM descarga el modelo (~18 GB) en el primer arranque. Puede tardar varios minutos.

### 6. Indexar los CVs

```bash
python -m src.ingestion --agent all

# O uno por uno
python -m src.ingestion --agent rodrigo
python -m src.ingestion --agent tomas
```

### 7. Iniciar la aplicación

```bash
streamlit run app.py
```

Abrir: [http://localhost:8501](http://localhost:8501)

---

## Uso

| Pregunta | Comportamiento |
|---|---|
| `¿Qué experiencia tiene Rodrigo?` | Invoca solo el agente Rodrigo |
| `¿Qué lenguajes maneja Tomás?` | Invoca solo el agente Tomás |
| `Compará la experiencia de Rodrigo y Tomás` | Ambos agentes en paralelo → síntesis unificada |
| `¿Qué experiencia tiene?` (sin nombre) | Usa `DEFAULT_AGENT` (rodrigo) |

---

## Variables de entorno

| Variable | Descripción | Default |
|---|---|---|
| `QDRANT_URL` | URL de Qdrant | `http://localhost:6333` |
| `VLLM_BASE_URL` | URL base de la API OpenAI-compatible de vLLM | `http://localhost:8000/v1` |
| `VLLM_MODEL` | Modelo a usar | `Qwen/Qwen2.5-32B-Instruct-AWQ` |
| `VLLM_API_KEY` | API key (cualquier valor para local) | `no-key` |
| `DEFAULT_AGENT` | Agente por defecto cuando no se detecta nombre | `rodrigo` |
| `EMBED_MODEL` | Modelo de embeddings (HuggingFace local) | `all-MiniLM-L6-v2` |
| `TOP_K` | Chunks a recuperar por agente | `4` |
| `CHUNK_SIZE` | Tamaño de cada chunk (tokens aprox) | `500` |
| `CHUNK_OVERLAP` | Solapamiento entre chunks | `50` |

---

## Stack tecnológico

| Componente | Librería / Servicio |
|---|---|
| LLM | [vLLM](https://vllm.ai) — `Qwen2.5-32B-Instruct-AWQ` (local, GPU) |
| Vector DB | [Qdrant](https://qdrant.tech) (local, Docker) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, CPU) |
| Orquestación | [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph` |
| Framework RAG | [LangChain](https://python.langchain.com) (LCEL) |
| UI | [Streamlit](https://streamlit.io) |
| Deploy | Docker Compose (3 servicios: qdrant, vllm, app) |
