# SkyLens AI – Multimodal Retrieval & Reasoning Platform



![SkyLens AI Banner](https://raw.githubusercontent.com/gudapatirajkumar6-hue/Multimodal-Clinical-RAG-Assistant/main/assets/Project%20Thumbnail.png)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LLM](https://img.shields.io/badge/LLM-IDEFICS2--8B-purple)
![VectorDB](https://img.shields.io/badge/Database-ChromaDB-green)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20L4-orange)
![Framework](https://img.shields.io/badge/UI-Streamlit-red)

A production-oriented multimodal AI platform that combines visual understanding, semantic retrieval, and large language models to deliver context-aware responses from enterprise knowledge sources.

The system supports both text and image-based queries by leveraging hybrid embeddings, vector search, and multimodal reasoning pipelines.

---

# 🚀 Features

- Multimodal Retrieval-Augmented Generation (RAG)
- Image + Text Semantic Search
- Shared Vector Embedding Space
- Hybrid Retrieval Pipeline
- Quantized Vision Language Models
- GPU Optimized Inference
- ChromaDB Vector Storage
- Streamlit Interactive Dashboard
- Enterprise-Style Retrieval Workflow
- Metadata-Based Context Filtering

---

# 🖼️ Platform Overview

![System Architecture](assets/Thumbnail.png)

---

# 📌 Problem Statement

Traditional RAG systems primarily operate on text and fail to interpret visual information effectively. Enterprise systems often contain diagrams, screenshots, PDFs, workflows, and visual documentation that standard text-based pipelines cannot reason over.

SkyLens AI addresses this limitation by combining:

- Text Embeddings
- Image Embeddings
- Hybrid Retrieval
- Multimodal LLM Reasoning

This enables the system to retrieve visually relevant content alongside semantic textual context for more grounded and accurate responses.

---

# ⚡ Core Capabilities

## 🔹 Multimodal Understanding

The platform processes:

- Enterprise documents
- Structured JSONL datasets
- Technical diagrams
- Screenshots
- Knowledge-base images
- Visual workflows

---

## 🔹 Hybrid Semantic Retrieval

The retrieval engine combines:

- Text similarity search
- Visual similarity search
- Metadata filtering
- Context-aware ranking

---

## 🔹 Retrieval-Grounded Responses

The system minimizes hallucinations by grounding responses using:

- Retrieved documents
- Visual evidence
- Metadata references
- Vector similarity matching

---

# 🏗️ System Architecture

The platform consists of four primary layers.

---

## 1. Embedding Layer

### Text Embeddings
Uses:

- `sentence-transformers/all-MiniLM-L6-v2`

Generates semantic embeddings for:

- documents
- metadata
- structured records
- JSONL content

---

### Image Embeddings
Uses:

- `OpenCLIP ViT-B/32`

Generates embeddings for:

- diagrams
- screenshots
- visual assets
- enterprise images

---

## 2. Vector Database Layer

### ChromaDB

All embeddings are stored in ChromaDB along with metadata including:

- source path
- image references
- coordinates
- chunk identifiers
- page references

---

## 3. Retrieval Layer

The retrieval engine performs:

- top-k semantic search
- multimodal retrieval
- metadata filtering
- context ranking
- similarity matching

---

## 4. Reasoning Layer

### IDEFICS2-8B

The retrieved context is passed into the multimodal reasoning engine.

Capabilities include:

- image understanding
- contextual reasoning
- visual grounding
- response generation

The model runs using:

- 4-bit quantization
- BitsAndBytes optimization
- NVIDIA GPU acceleration

---

# 🧠 Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Vector Database | ChromaDB |
| Text Embeddings | MiniLM-L6-v2 |
| Image Embeddings | OpenCLIP ViT-B/32 |
| Multimodal LLM | IDEFICS2-8B |
| UI Framework | Streamlit |
| Quantization | BitsAndBytes |
| GPU Runtime | CUDA |
| ML Framework | PyTorch |
| Embedding Pipeline | SentenceTransformers |

---

# 📂 Project Structure

```bash
SkyLens-AI/
│
├── assets/
│   └── Thumbnail.png
│
├── input_data/
│   ├── dataset_01/
│   ├── dataset_02/
│   └── structured_output.jsonl
│
├── model_cache/
│
├── output_db/
│   └── chroma.sqlite3
│
├── scripts/
│   ├── app.py
│   ├── embed_data.py
│   ├── retrieval_engine.py
│   ├── multimodal_pipeline.py
│   ├── inference_service.py
│   ├── validate_db.py
│   ├── streamlit_app.py
│   ├── vector_validator.py
│   └── check_versions.py
│
├── requirements.txt
├── README.md
└── exact_version.txt
```

---

# ⚙️ Environment Setup

## 1. Clone Repository

```bash
git clone https://github.com/gudapatirajkumar6/SkyLens-AI.git

cd SkyLens-AI
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv

.\venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📥 Model Setup

The application automatically downloads required model weights during the first execution.

Models used:

| Purpose | Model |
|---|---|
| Text Embeddings | all-MiniLM-L6-v2 |
| Image Embeddings | OpenCLIP ViT-B/32 |
| Multimodal Inference | IDEFICS2-8B |

---

# 🔍 Data Ingestion Workflow

## Step 1: Add Input Data

Place enterprise documents and images inside:

```bash
input_data/
```

---

## Step 2: Generate Embeddings

```bash
python scripts/embed_data.py
```

This process:

- extracts text
- processes images
- generates embeddings
- stores vectors in ChromaDB

---

## Step 3: Validate Vector Database

```bash
python scripts/validate_db.py
```

---

# ▶️ Launch Application

## Streamlit UI

```bash
streamlit run scripts/streamlit_app.py
```

---

# 🖥️ Usage Workflow

1. Upload an image or enter a text query
2. The retrieval engine searches related vectors
3. Relevant documents and images are retrieved
4. The multimodal model analyzes the combined context
5. The system generates a grounded AI response

---

# 📊 Performance Optimization

| Optimization | Benefit |
|---|---|
| 4-bit Quantization | Reduced VRAM usage |
| GPU Acceleration | Faster inference |
| ChromaDB Indexing | Low-latency retrieval |
| Shared Embedding Space | Better image-text alignment |
| Metadata Filtering | Improved relevance |

---

# 📈 System Capabilities

- Semantic document retrieval
- Visual similarity search
- Context-aware AI responses
- Enterprise knowledge search
- Hybrid vector retrieval
- Multimodal inference
- GPU optimized pipelines

---

# 🔐 Future Enhancements

- FastAPI backend deployment
- Docker containerization
- Kubernetes deployment
- LangChain integration
- Agentic workflow orchestration
- Redis caching layer
- Authentication & RBAC
- Real-time streaming responses
- Multi-user session support

---

# 👨‍💻 Author

## Raj Kumar Gudapati

Senior AI/ML & GenAI Engineer

Specializations:

- Generative AI
- Multimodal RAG Systems
- Enterprise AI Platforms
- Vector Databases
- Agentic AI Workflows
- Cloud AI Infrastructure

---

# ⭐ Key Highlights

- Multimodal enterprise AI platform
- Production-oriented RAG architecture
- Quantized GPU inference
- Hybrid semantic retrieval pipeline
- Enterprise-scale vector search system

---

# 📜 License

This project is intended for educational, research, and enterprise AI experimentation purposes.

---
