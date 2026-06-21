# 🧠 Self-Healing RAG Pipeline

> A production-grade, stateful, cyclical **Self-Healing Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **FastAPI**, and a **React** dashboard — featuring real-time streaming, hallucination detection, semantic knowledge graphs, and generative UI artifacts.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18+-61DAFB?style=flat-square&logo=react&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-ff6b6b?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange?style=flat-square)

---

## ✨ Features

### 🔁 Self-Healing RAG Core
- **Cyclical Retrieval Loop** — The agent critiques its own answers and retries if hallucination is detected
- **Hallucination Grader** — Evaluates generation groundedness against retrieved context
- **Answer Relevance Grader** — Checks if the response actually resolves the user's query
- **Human-in-the-Loop** — User can steer the agent mid-execution or auto-correct with AI assistance

### 🔍 Advanced Retrieval
- **Hybrid Search (BM25 + Dense Vector)** — Lexical and semantic search fused with Reciprocal Rank Fusion (RRF)
- **Neural Reranking** — Cross-encoder (`ms-marco-MiniLM-L-6-v2`) filters candidates to the top-4 most relevant chunks
- **Parallel Query Expansion** — LLM rewrites the query into 3 variations for broader retrieval coverage
- **Live Web Scraping** — Paste a URL in chat and the agent scrapes + reads the page in real-time

### 🧠 AI Intelligence Features
- **Semantic Knowledge Graph** — Auto-extracts entities and relationships from uploaded documents and renders an interactive 2D force-directed graph
- **Auto-Intelligence** — Background task generates a 3-sentence document summary and 3 suggested queries after every upload
- **Generative UI Charts** — LLM emits `chart` blocks that render as interactive `Recharts` bar/line/pie charts inside chat bubbles
- **Intent-Based Routing** — Classifies queries as `general_chat`, `retrieve`, `web_search`, or `toxic` before execution

### 🛡️ Safety & Security
- **Prompt Injection Defense** — Heuristic guardrail node blocks prompt injection attempts
- **Toxic Query Blocking** — Flagged queries are intercepted before reaching the LLM

### 📊 Dashboard & Telemetry
- **Real-Time SSE Streaming** — Live updates on node execution, grader verdicts, and token usage
- **Side-by-Side Compare Arena** — Toggle split-screen mode to compare Naive RAG vs. Self-Healing RAG outputs
- **LangGraph Execution Visualizer** — Interactive SVG flowchart showing active nodes, execution path, and grader results
- **Telemetry HUD** — Per-message tokens, estimated cost, and latency display
- **Export Execution Traces** — Download full conversation + telemetry + audit log as Markdown
- **Time-Travel State Rewinding** — Click any past execution node to fork and re-run from that checkpoint
- **Document Heatmaps** — Cited and hallucinated passages highlighted in the document viewer

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   React Frontend                     │
│  ChatInterface │ KnowledgeGraph │ VisualGraph        │
│  DocumentManager │ Telemetry HUD │ Compare Arena     │
└──────────────────────┬──────────────────────────────┘
                       │ SSE Stream + REST API
┌──────────────────────▼──────────────────────────────┐
│               FastAPI Backend                        │
│                                                      │
│  ┌─────────────────────────────────────────────┐    │
│  │           LangGraph State Machine            │    │
│  │                                              │    │
│  │  route_query → retrieve → rerank →           │    │
│  │  grade_documents → [transform_query →        │    │
│  │  web_search]* → generate → grade_generation  │    │
│  │  → [retry loop | resolved]                   │    │
│  └─────────────────────────────────────────────┘    │
│                                                      │
│  ChromaDB (Vector Store)  │  BM25 (Lexical Index)   │
│  HuggingFace Embeddings   │  Groq LLM (via API)     │
│  Cross-Encoder Reranker   │  BeautifulSoup Scraper  │
└─────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- A free [Groq API key](https://console.groq.com/)

### 1. Clone the repo
```bash
git clone https://github.com/SagnikBhowmik77/Self-Healing-RAG.git
cd Self-Healing-RAG
```

### 2. Setup the Backend
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 3. Start the Backend
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 4. Setup the Frontend
```bash
cd ../frontend
npm install
npm run dev
```

### 5. Open the App
Navigate to **http://localhost:5173** in your browser.

---

## 📁 Project Structure

```
self-healing-rag/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI routes, SSE streaming
│   │   ├── graph.py         # LangGraph state machine
│   │   ├── rag.py           # Hybrid retrieval (BM25 + Dense + RRF)
│   │   ├── reranker.py      # Cross-encoder neural reranker
│   │   ├── grader.py        # Hallucination & relevance graders
│   │   ├── intelligence.py  # Knowledge graph & auto-intelligence
│   │   └── config.py        # Settings & environment variables
│   ├── requirements.txt
│   └── .env.example
│
└── frontend/
    └── src/
        ├── App.tsx                      # Root app, SSE state management
        ├── components/
        │   ├── ChatInterface.tsx         # Chat UI, compare mode, charts
        │   ├── DocumentManager.tsx       # Upload, viewer, intelligence cards
        │   ├── VisualGraph.tsx           # LangGraph execution SVG
        │   └── KnowledgeGraph.tsx        # Force-directed knowledge graph
        └── App.css                      # Design system & dark theme
```

---

## 🛠️ Backend Dependencies

| Package | Purpose |
|---------|---------|
| `fastapi` | REST API + SSE streaming server |
| `langgraph` | Stateful, cyclical agent graph |
| `langchain-groq` | Groq LLM integration |
| `langchain-community` | ChromaDB vectorstore, embeddings |
| `chromadb` | Persistent vector database |
| `sentence-transformers` | Local HuggingFace embeddings + cross-encoder reranker |
| `duckduckgo-search` | Web search fallback |
| `beautifulsoup4` | Live URL scraping |
| `pypdf` | PDF text extraction |
| `networkx` | Knowledge graph data structures |

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ Yes | Your Groq API key (free at [console.groq.com](https://console.groq.com/)) |
| `GROQ_MODEL` | Optional | Model name (default: `llama-3.1-8b-instant`) |
| `CHROMA_PERSIST_DIR` | Optional | ChromaDB storage path (default: `./chroma_db`) |
| `CORS_ORIGINS` | Optional | Frontend URL (default: `http://localhost:5173`) |

---

## 📸 Screenshots

> Upload a document → Ask questions → Watch the agent heal itself in real-time!

The dashboard features:
- Dark glassmorphism UI with neon telemetry
- Live LangGraph execution flowchart
- Interactive Semantic Knowledge Graph
- Side-by-side Naive vs. Self-Healing comparison arena
- Per-message cost and token telemetry

---

## 🧑‍💻 How It Works

1. **Upload** a PDF/TXT/MD document → chunked, embedded, and indexed in ChromaDB
2. **Ask a question** → the agent classifies intent and routes accordingly
3. **Retrieval** → hybrid BM25 + dense search → neural reranking to top-4 chunks
4. **Generation** → LLM synthesizes an answer with source citations
5. **Critique** → graders check for hallucination and answer relevance
6. **Healing** → if graders fail, the agent reformulates the query, searches again, or regenerates
7. **Resolution** → only a grounded, relevant answer is returned to the user

---

## 📄 License

MIT License — feel free to use, modify, and build on this project.

---

## 🙏 Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph) — stateful agent framework
- [Groq](https://groq.com/) — ultra-fast LLM inference
- [ChromaDB](https://www.trychroma.com/) — open-source vector database
- [react-force-graph](https://github.com/vasturiano/react-force-graph) — knowledge graph visualization
- [Recharts](https://recharts.org/) — generative UI data charts
