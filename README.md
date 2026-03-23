# 🤖 Advanced RAG Q&A Bot

A **production-ready RAG chatbot** that compares three retrieval strategies — **Baseline**, **Sentence-Window**, and **Auto-Merging** — evaluates them with the **RAG Triad** (Context Relevance, Groundedness, Answer Relevance), and deploys the winner.

Built with **LlamaIndex**, **LangChain**, **HuggingFace**, and **Streamlit**. **100% free — no API keys required.**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Advanced_RAG-green)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Free_LLM-yellow?logo=huggingface)
![LangChain](https://img.shields.io/badge/LangChain-RAG-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat_UI-red?logo=streamlit)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-purple)

---

## 🎯 What Makes This Project Different

This isn't just another RAG chatbot. It implements the full **evaluation-driven RAG optimization** workflow from [DeepLearning.AI's Advanced RAG course](https://learn.deeplearning.ai/courses/building-evaluating-advanced-rag/):

| What | How |
|------|-----|
| **3 retrieval strategies** compared side-by-side | Baseline, Sentence-Window, Auto-Merging |
| **RAG Triad evaluation** | Context Relevance, Groundedness, Answer Relevance |
| **Data-driven decision** | Auto-Merging won → deployed to production |
| **No API keys** | GPT-2 + all-MiniLM-L6-v2, runs entirely local |

### 📊 Evaluation Results

| Pipeline | Ctx Relevance | Groundedness | Ans Relevance |
|----------|:---:|:---:|:---:|
| Baseline (800-char chunks) | 0.27 | 0.05 | 0.06 |
| Sentence-Window | 0.46 | 0.43 | 0.64 |
| **Auto-Merging** ✅ | **0.41** | **0.56** | **0.66** |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────┐     ┌────────────────────┐     ┌──────────────┐
│   Streamlit  │────▶│  Auto-Merging      │────▶│  LlamaIndex  │
│   Chat UI    │     │  Retriever         │     │  Vector Index │
└─────────────┘     │  (512→256→128)     │     └──────────────┘
      │             │  Merges siblings    │            │
      │             └────────────────────┘            │
      │                                               │
      │              ┌──────────────┐                 │
      └─────────────▶│  GPT-2 (Local)│◀───────────────┘
                     │  + Custom     │   Merged Context
                     │    Prompt     │
                     └──────────────┘
                           │
                           ▼
                     Generated Answer
```

**How Auto-Merging works:** Documents are split into a hierarchy (512→256→128 chars). The smallest chunks are embedded. At retrieval time, if >50% of a parent's children match, they automatically merge into the parent — giving the LLM more coherent, complete context instead of fragmented snippets.

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM** | GPT-2 (HuggingFace) | Answer generation (local, free) |
| **Embeddings** | all-MiniLM-L6-v2 | Semantic text representation |
| **Retrieval** | LlamaIndex AutoMergingRetriever | Hierarchical chunk merging |
| **Evaluation** | Embedding-based RAG Triad | Context Relevance, Groundedness, Answer Relevance |
| **Vector Store** | FAISS | Sub-millisecond similarity search |
| **Frameworks** | LlamaIndex + LangChain | RAG orchestration |
| **Frontend** | Streamlit | Interactive chat UI |
| **Cost** | 🆓 100% Free | No API keys needed |

## 📁 Project Structure

```
advanced-rag-qa-bot/
├── app.py                  # Streamlit chatbot (Auto-Merging + custom prompt)
├── main.ipynb              # Full pipeline: build, evaluate, compare
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   └── knowledge_base.txt  # AI/ML knowledge base (10 sections)
├── faiss_index/            # Baseline FAISS index
└── am_index/               # Auto-Merging index (production)
```

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/advanced-rag-qa-bot.git
cd advanced-rag-qa-bot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Build & evaluate the pipelines
Run all cells in `main.ipynb` to:
- Build 3 retrieval strategies (Baseline, Sentence-Window, Auto-Merging)
- Evaluate each with the RAG Triad
- Save the winning Auto-Merging index to `am_index/`

### 4. Launch the chatbot
```bash
streamlit run app.py
```

## 🔬 What's Inside the Notebook

| Section | What It Does |
|---------|-------------|
| §1–§9 | Baseline RAG pipeline (LangChain + FAISS + RecursiveCharacterTextSplitter) |
| §4b | Semantic chunking comparison |
| §10 | **Sentence-Window Retrieval** — embed sentences, retrieve surrounding windows |
| §11 | **Auto-Merging Retrieval** — hierarchical chunks that merge when siblings co-match |
| §12 | **RAG Triad Evaluator** — Context Relevance, Groundedness, Answer Relevance |
| §13 | **Side-by-side comparison** of all 3 pipelines across 4 test questions |
| §14 | Persist winning index for production |

## 💬 Sample Questions

| Question | What It Tests |
|----------|---------------|
| "What is RAG and how does it work?" | Core RAG understanding |
| "Compare supervised vs unsupervised learning" | ML fundamentals |
| "What are the different types of neural networks?" | Deep learning |
| "How do vector databases work?" | Infrastructure knowledge |
| "What is GPT-4?" | LLM knowledge |
| "How is AI used in healthcare?" | Industry applications |

## 📊 Knowledge Base

The knowledge base covers 10 comprehensive sections:

1. **Introduction to AI** — History, types, and subfields
2. **Machine Learning Fundamentals** — Supervised, unsupervised, semi-supervised, reinforcement learning
3. **Deep Learning & Neural Networks** — CNNs, RNNs, Transformers, GANs
4. **Natural Language Processing** — Key tasks and breakthroughs
5. **Large Language Models** — GPT, BERT, LLaMA, Claude, Gemini
6. **RAG (Retrieval-Augmented Generation)** — Pipeline, components, use cases
7. **Vector Databases & Embeddings** — FAISS, Pinecone, ChromaDB, similarity metrics
8. **AI Frameworks & Tools** — LangChain, Streamlit, TensorFlow, PyTorch
9. **AI Ethics** — Bias, privacy, safety, explainability
10. **AI in Industry** — Healthcare, finance, retail, manufacturing, and more

## 🔑 Key Skills Demonstrated

- **Advanced RAG** — Sentence-Window and Auto-Merging retrieval strategies
- **RAG Evaluation** — RAG Triad metrics (not just building, but measuring quality)
- **Experiment-Driven Development** — Compare, evaluate, deploy the winner
- **Vector Embeddings & FAISS** — Semantic search at scale
- **Prompt Engineering** — Custom prompts tailored for small LLMs
- **Full-Stack ML** — From notebook experimentation to Streamlit production deployment
- **Local-First AI** — No API dependencies, runs offline

## 📚 Based On

[Building and Evaluating Advanced RAG Applications](https://learn.deeplearning.ai/courses/building-evaluating-advanced-rag/) — DeepLearning.AI (Jerry Liu, Anupam Datta)

## 📝 License

MIT License — feel free to use, modify, and share.
