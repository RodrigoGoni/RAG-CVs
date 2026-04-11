# RAG CV Chatbot

Chatbot que responde preguntas sobre un CV usando **Retrieval-Augmented Generation (RAG)**.  
El documento es vectorizado y almacenado en **Pinecone**; las respuestas son generadas por **Groq** (`llama-3.1-8b-instant`) a través de un pipeline **LangChain**.

---

## Demo

[![Demo del sistema](docs/demo-thumbnail.png)](https://github.com/RodrigoGoni/RAG-CVs/blob/main/docs/demo.mp4)

---

## Arquitectura

```
Pregunta del usuario
        |
        v
  [HuggingFace Embeddings]     (all-MiniLM-L6-v2, local)
        |
        v
  [Pinecone Vector Store]  <-- busqueda por similitud coseno (top-4 chunks)
        |
        v
   [ChatPrompt]             contexto del CV + pregunta
        |
        v
   [Groq LLM]               llama-3.1-8b-instant
        |
        v
   Respuesta + fuentes
```

---

## Estructura del proyecto

```
RAG-cvs/
├── .env                  # Credenciales reales (NO subir al repo)
├── .env.example          # Plantilla de variables de entorno
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── cv.pdf            # Tu CV en PDF (agregar localmente, NO subir al repo)
├── src/
│   ├── __init__.py
│   ├── config.py         # Variables de entorno y constantes del pipeline
│   ├── ingestion.py      # Script de indexacion: PDF -> Pinecone
│   ├── retriever.py      # Construccion del VectorStoreRetriever de LangChain
│   └── rag_chain.py      # Pipeline RAG completo (LCEL)
└── app.py                # Interfaz de chat con Streamlit
```

---

## Requisitos previos

- Python 3.10 o superior
- Cuenta en [Groq](https://console.groq.com) (API key gratuita)
- Cuenta en [Pinecone](https://app.pinecone.io) (tier gratuito)

---

## Setup

### 1. Clonar el repositorio

```bash
git clone <url-del-repo>
cd RAG-cvs
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Configurar variables de entorno

```bash
cp .env.example .env
```

Editar `.env` con tus API keys:

```
GROQ_API_KEY=gsk_...
PINECONE_API_KEY=pcsk_...
```

### 4. Agregar el CV

Colocar el archivo PDF del CV en:

```
data/cv.pdf
```

### 5. Indexar el CV en Pinecone (ejecutar una sola vez)

```bash
python -m src.ingestion
```

Salida esperada:

```
10:00:00 [INFO] Loading PDF: data/cv.pdf
10:00:01 [INFO] Loaded 3 page(s).
10:00:01 [INFO] Split into 18 chunk(s).
10:00:01 [INFO] Loading embedding model: all-MiniLM-L6-v2
10:00:04 [INFO] Index 'cv-rag' already exists.
10:00:06 [INFO] Ingestion complete. 18 chunk(s) indexed.
```

Para indexar un CV en otra ruta:

```bash
python -m src.ingestion --cv-path /ruta/a/mi_cv.pdf
```

### 6. Iniciar la aplicacion

```bash
streamlit run app.py
```

Abrir en el navegador: [http://localhost:8501](http://localhost:8501)

---

## Uso

1. Escribir una pregunta en castellano o ingles sobre el CV.
2. La respuesta se genera en segundos usando los fragmentos mas relevantes del documento.
3. Expandir **"Contexto recuperado del CV"** para ver los fragmentos exactos usados.

Ejemplos de preguntas:
- ¿Cuál es la experiencia laboral?
  de dichas experiencias cual es el mas importantes para un trabajo de robotica?
- ¿Qué tecnologías domina?
- ¿Cuál es el nivel de educacion?
- What programming languages does the candidate know?

---

## Variables de entorno

| Variable | Descripcion | Default |
|---|---|---|
| `GROQ_API_KEY` | API key de Groq | — (requerida) |
| `PINECONE_API_KEY` | API key de Pinecone | — (requerida) |
| `PINECONE_INDEX_NAME` | Nombre del indice Pinecone | `cv-rag` |
| `PINECONE_CLOUD` | Proveedor cloud del indice | `aws` |
| `PINECONE_REGION` | Region del indice | `us-east-1` |
| `EMBED_MODEL` | Modelo de embeddings (HuggingFace) | `all-MiniLM-L6-v2` |
| `GROQ_MODEL` | Modelo LLM de Groq | `llama-3.1-8b-instant` |
| `TOP_K` | Numero de chunks a recuperar | `4` |
| `CHUNK_SIZE` | Tamaño de cada chunk (tokens aprox) | `500` |
| `CHUNK_OVERLAP` | Solapamiento entre chunks | `50` |

---

## Stack tecnologico

| Componente | Libreria / Servicio |
|---|---|
| LLM | [Groq](https://groq.com) — `llama-3.1-8b-instant` |
| Vector DB | [Pinecone](https://pinecone.io) (Serverless) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Framework RAG | [LangChain](https://python.langchain.com) (LCEL) |
| UI | [Streamlit](https://streamlit.io) |
| Carga de PDF | `pypdf` via `langchain-community` |
