# 🔬 Clinical Trials RAG Pipeline

> A production-grade Retrieval Augmented Generation (RAG) system for querying clinical trials data using natural language — built with LangChain, ChromaDB, and OpenAI.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.1.20-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4.24-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🧠 Why RAG for Clinical Trials?

Clinical trials data is dense, domain-specific, and constantly growing. Traditional search finds keywords — RAG finds **meaning**.

Instead of asking an LLM to memorize thousands of trial documents (expensive, unreliable), RAG gives it a **search engine first**:

```
Your Question
     ↓
Embed query → Search ChromaDB → Retrieve top-K relevant chunks
                                          ↓
                              Feed to LLM as context
                                          ↓
                              Grounded, cited answer
```

**Key insight from building this:**
> Retrieval quality is the bottleneck — not the LLM. A better chunking strategy or embedding model matters more than switching from GPT-3.5 to GPT-4.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                  INGESTION PIPELINE                  │
│                                                      │
│  Documents (PDF/TXT)                                 │
│       ↓                                              │
│  RecursiveCharacterTextSplitter                      │
│  (chunk_size=1000, overlap=200)                      │
│       ↓                                              │
│  HuggingFace Embeddings                              │
│  (sentence-transformers/all-MiniLM-L6-v2)           │
│       ↓                                              │
│  ChromaDB Vector Store (persisted to disk)           │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                   QUERY PIPELINE                     │
│                                                      │
│  User Question                                       │
│       ↓                                              │
│  Embed with same HuggingFace model                   │
│       ↓                                              │
│  Similarity Search (top-k=4 chunks)                  │
│       ↓                                              │
│  Stuff into domain-specific prompt template          │
│       ↓                                              │
│  OpenAI GPT-3.5-turbo / GPT-4                        │
│       ↓                                              │
│  Grounded answer + source citations                  │
└─────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/utsavsharma1990/clinical-trials-rag.git
cd clinical-trials-rag
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
export OPENAI_API_KEY="your-key-here"
```

### 4. Run the demo (no documents needed)
```bash
python demo.py
```

This loads **3 built-in sample documents**:
- Diabetes Phase III trial (NCT001234)
- NSCLC Immunotherapy Phase II trial (NCT005678)
- Cardiovascular endpoints systematic review

### 5. Try these questions
```
What was the primary endpoint of the diabetes trial?
What were the eligibility criteria for NCT001234?
How did Drug X compare to placebo in HbA1c reduction?
What were the adverse events in the lung cancer study?
What is a MACE endpoint and when is it used?
What was the overall response rate in Arm A?
```

---

## 🌐 REST API

```bash
uvicorn src.api:app --reload
```

**POST /query**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the primary endpoint of the diabetes trial?"}'
```

Response:
```json
{
  "answer": "The primary endpoint of the diabetes trial (NCT001234) was change from baseline in HbA1c at Week 24. Drug X demonstrated a statistically significant reduction of -1.8% compared to -0.3% for placebo (p<0.001).",
  "sources": ["NCT001234_Protocol.txt"],
  "latency_ms": 842.3,
  "top_k_used": 4
}
```

**GET /health** — Check pipeline status  
**GET /sample-questions** — Get example questions  
**POST /ingest?force_reload=true** — Re-ingest documents  

**Swagger docs:** http://localhost:8000/docs

---

## 📁 Project Structure

```
clinical-trials-rag/
│
├── src/
│   ├── rag_pipeline.py      # Core RAG implementation
│   │   ├── ClinicalTrialsLoader     # Document loading
│   │   ├── ClinicalTrialsSplitter   # Chunking strategy
│   │   ├── VectorStoreManager       # ChromaDB management
│   │   └── ClinicalTrialsRAG        # Main pipeline class
│   │
│   └── api.py               # FastAPI REST endpoints
│
├── tests/
│   └── test_pipeline.py     # Unit + integration tests
│
├── data/                    # Add your documents here
│   └── README.md
│
├── demo.py                  # Interactive CLI demo
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

Tests cover:
- Document loading and sample data integrity
- Chunking with metadata preservation
- Integration: loader → splitter pipeline
- Edge cases: empty documents, size constraints

---

## ⚙️ Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 1000 | Characters per chunk |
| `chunk_overlap` | 200 | Overlap between chunks |
| `embedding_model` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `model_name` | `gpt-3.5-turbo` | OpenAI model |
| `k_retrievals` | 4 | Number of chunks to retrieve |
| `temperature` | 0 | LLM temperature (0 = deterministic) |

### Using Your Own Documents

Drop PDF or TXT files in the `data/` directory:
```bash
cp my_trial.pdf data/
python demo.py  # Will auto-ingest new files
```

---

## 🔑 Key Design Decisions

### Why RecursiveCharacterTextSplitter?
Clinical trial documents have natural section breaks (paragraphs, endpoints, eligibility criteria). This splitter respects those boundaries instead of splitting mid-sentence.

### Why local HuggingFace embeddings?
- No API cost for embedding (only pay for LLM calls)
- `all-MiniLM-L6-v2` is fast and surprisingly accurate for medical text
- Swap for `BAAI/bge-large-en-v1.5` for higher accuracy at modest speed cost

### Why ChromaDB?
- Runs locally — no external service needed for development
- Persists to disk — no re-ingestion on restart
- Simple to swap for Pinecone/Weaviate in production

### Why temperature=0?
Clinical data requires factual accuracy. Temperature 0 makes the LLM deterministic and reduces hallucination risk.

---

## 🗺️ Roadmap

- [ ] Add support for JSON and CSV clinical data formats
- [ ] Implement hybrid search (semantic + keyword BM25)
- [ ] Add evaluation metrics (faithfulness, relevance, context recall)
- [ ] Streamlit UI for non-technical users
- [ ] Docker containerization
- [ ] Swap ChromaDB for Pinecone for cloud deployment
- [ ] Add re-ranking step (Cohere Rerank or cross-encoder)

---

## 📚 What I Learned Building This

1. **Chunking strategy matters more than the LLM** — spent 3x more time optimizing chunk size and overlap than prompt engineering
2. **Domain-specific prompts are critical** — generic prompts hallucinate clinical terminology; a domain-aware prompt reduced errors significantly  
3. **Metadata is your friend** — storing trial_id, phase, and source in ChromaDB metadata makes filtering and citations much cleaner
4. **Evaluation is the hardest part** — knowing if your RAG is actually good requires building ground truth Q&A pairs first

---

## 👤 Author

**Utsav Sharma** — Data Engineering Manager → AI Engineer  
[LinkedIn](https://www.linkedin.com/in/utsav001) | [GitHub](https://github.com/utsavsharma1990)

Building at the intersection of data engineering and AI systems.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
