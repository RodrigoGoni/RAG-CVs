# RAG CV Chatbot — Flujo del sistema

## Pipeline completo

```mermaid
flowchart TD
    subgraph INGESTION["Indexacion (ejecutar una vez)"]
        A([CV en PDF]) --> B[PyPDFLoader\nextrae paginas]
        B --> C[clean_spaced_text\nlimpia artefactos PDF]
        C --> D[RecursiveCharacterTextSplitter\nCHUNK_SIZE=800 / OVERLAP=100]
        D --> E[HuggingFaceEmbeddings\nall-MiniLM-L6-v2\n384 dimensiones]
        E --> F[(Pinecone\nindice cv-rag\nmetrica coseno)]
    end

    subgraph QUERY["Consulta en tiempo real"]
        G([Usuario escribe\npregunta]) --> H[Streamlit UI\napp.py]
        H --> I[HuggingFaceEmbeddings\nvectoriza la pregunta]
        I --> J{Pinecone\nsimilarity_search\ntop-K coseno}
        F -.->|vectores almacenados| J
        J --> K[Top-K chunks\nmas relevantes]
        K --> L[ChatPromptTemplate\nsystem + contexto + pregunta]
        L --> M[ChatGroq\nllama-3.1-8b-instant]
        M --> N[StrOutputParser\ntexto plano]
        N --> O([Respuesta + fuentes\nStreamlit UI])
    end

    INGESTION -.->|indice listo| QUERY
```

---

## Detalle del modulo `src/`

```mermaid
flowchart LR
    ENV[.env\nAPI keys + parametros] --> CFG[config.py\nfuente de verdad]

    CFG --> ING[ingestion.py\none-time script]
    CFG --> RET[retriever.py\nVectorStoreRetriever]
    CFG --> RAG[rag_chain.py\nLCEL pipeline]

    ING -->|PDF path| LOAD[PyPDFLoader]
    LOAD --> CLEAN[clean_spaced_text]
    CLEAN --> SPLIT[TextSplitter]
    SPLIT --> EMB1[HuggingFaceEmbeddings]
    EMB1 --> PC[(Pinecone index)]

    RET --> EMB2[HuggingFaceEmbeddings]
    EMB2 --> PC
    PC --> RET

    RAG --> RET
    RAG --> LLM[ChatGroq]
    RAG --> PRO[PromptTemplate]

    APP[app.py\nStreamlit] --> RAG
```

---

## Flujo de datos por componente

```mermaid
sequenceDiagram
    actor U as Usuario
    participant ST as Streamlit
    participant RC as rag_chain
    participant RV as retriever
    participant PC as Pinecone
    participant GR as Groq LLM

    U->>ST: pregunta (str)
    ST->>RC: invoke(question)
    RC->>RV: embed(question) + similarity_search(k=6)
    RV->>PC: query vector [384 dims] coseno
    PC-->>RV: top-6 Documents + scores
    RV-->>RC: List[Document]
    RC->>RC: format_docs (concatenar page_content)
    RC->>GR: ChatPrompt = system + contexto + pregunta
    GR-->>RC: AIMessage con respuesta
    RC-->>ST: RAGResult(answer, source_documents)
    ST-->>U: respuesta + expander con chunks fuente
```
