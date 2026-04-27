# Qwen 2.5 RAG Chatbot API

A powerful Retrieval-Augmented Generation (RAG) chatbot backend built with FastAPI, LangChain, ChromaDB, and the Qwen 2.5 language model. Query your datasets with intelligent contextual responses powered by local LLM inference.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation & Setup](#installation--setup)
- [Quick Start](#quick-start)
- [API Endpoints](#api-endpoints)
- [Data Ingestion](#data-ingestion)
- [Configuration](#configuration)
- [Tips & Tricks](#tips--tricks)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)

---

## 🎯 Overview

This project implements a **RAG (Retrieval-Augmented Generation)** chatbot that combines:
- **Vector Database**: ChromaDB stores document embeddings for semantic search
- **LLM**: Qwen 2.5 model (running locally via Ollama) generates contextual responses
- **Embeddings**: HuggingFace's `all-MiniLM-L6-v2` model creates semantic representations
- **API**: FastAPI provides HTTP endpoints for chat and file management

### What is RAG?
RAG augments LLM responses by:
1. **Retrieving** relevant documents from your dataset based on the query
2. **Augmenting** the LLM prompt with retrieved context
3. **Generating** responses grounded in your data, reducing hallucinations

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────┐
│         FastAPI Server (main.py)        │
│  ┌──────────┬──────────┬──────────┐    │
│  │   /chat  │ /upload  │ /status  │    │
│  └──────────┴──────────┴──────────┘    │
└────────────────┬────────────────────────┘
                 │
        ┌────────┴────────┐
        │                 │
   ┌────▼─────┐    ┌─────▼──────┐
   │  ChromaDB │    │Ollama (LLM)│
   │ Vector DB │    │ Qwen 2.5   │
   └───────────┘    └────────────┘
        ▲
        │
   ┌────┴─────────────────────────────────┐
   │   Data Ingestion (data_ingestion.py)  │
   │  ┌────────────────────────────────┐  │
   │  │ Load TXT/CSV/PDF → Split Text  │  │
   │  │ → Embed & Store in ChromaDB    │  │
   │  └────────────────────────────────┘  │
   └─────────────────────────────────────┘
```

**Flow:**
1. User uploads documents → stored in `/data`
2. Data ingestion script processes documents → ChromaDB stores embeddings
3. User sends chat query → API retrieves similar docs → Qwen 2.5 generates response

---

## ✨ Features

✅ **Multi-Format Document Support**: TXT, CSV, PDF files  
✅ **Semantic Search**: Powered by HuggingFace embeddings  
✅ **Local LLM Inference**: Privacy-first with Qwen 2.5 via Ollama  
✅ **Streaming Responses**: Fast, real-time chat responses  
✅ **Automatic Text Chunking**: Smart document splitting with overlap  
✅ **RESTful API**: Clean, documented FastAPI endpoints  
✅ **File Upload Management**: Easy dataset management  
✅ **Database Caching**: Optimized connection pooling  

---

## 📦 Installation & Setup

### Prerequisites
- **Python 3.8+**
- **Ollama** installed and running locally (for Qwen 2.5 model)
- **Virtual Environment** (recommended)

### Step 1: Install Ollama
Download and install Ollama from [ollama.ai](https://ollama.ai)

Pull the Qwen 2.5 model:
```bash
ollama pull qwen2.5
```

Verify Ollama is running on `http://localhost:11434` (default port)

### Step 2: Clone & Setup Environment
```bash
# Navigate to project directory
cd path/to/cinear_model

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Dependencies:**
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `langchain` - LLM orchestration
- `langchain-community` - Document loaders & vector stores
- `chromadb` - Vector database
- `sentence-transformers` - Embeddings
- `pypdf` - PDF parsing
- `python-multipart` - File upload handling

---

## 🚀 Quick Start

### 1. Start the API Server
```bash
python main.py
```
Server runs at `http://localhost:8000`

Access API docs: `http://localhost:8000/docs` (Swagger UI)

### 2. Prepare Your Data
Place documents in the `/data` folder:
```
data/
├── document1.txt
├── document2.csv
├── document3.pdf
└── ...
```

### 3. Ingest Data into ChromaDB
```bash
python data_ingestion.py
```

This will:
- Load all documents from `/data`
- Split text into chunks (1000 tokens with 200-token overlap)
- Generate embeddings using HuggingFace model
- Store in ChromaDB at `chroma_db/`

### 4. Start Chatting!
Use any HTTP client or the Swagger UI at `/docs`:

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?"}'
```

---

## 🔌 API Endpoints

### 1. **POST `/chat` - Chat with RAG**
Query the knowledge base and get AI-powered answers.

**Request:**
```json
{
  "question": "What are the key features?"
}
```

**Response:**
```
Streaming text response from Qwen 2.5 based on retrieved documents
```

**Details:**
- Retrieves top-3 semantically similar documents
- Sends context + question to Qwen 2.5
- Returns streaming response for real-time updates
- Timeout: 30+ seconds depending on model speed

**Example:**
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the main content"}' \
  -N  # Keep alive for streaming
```

---

### 2. **POST `/upload` - Upload Document**
Upload files to the `/data` directory for later ingestion.

**Request:**
```
Content-Type: multipart/form-data
file: <binary_file>
```

**Response:**
```json
{
  "filename": "document.pdf",
  "message": "File uploaded successfully."
}
```

**Supported Formats:**
- `.txt` - Plain text
- `.csv` - Comma-separated values
- `.pdf` - PDF documents

**Example:**
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@path/to/document.pdf"
```

**Note:** After upload, run `python data_ingestion.py` to index the new file.

---

### 3. **GET `/status` - Check API Status**
Health check endpoint to verify API and database status.

**Response:**
```json
{
  "status": "running",
  "database_initialized": true
}
```

**Returns:**
- `status`: "running" or service error
- `database_initialized`: True if ChromaDB has been initialized

**Example:**
```bash
curl "http://localhost:8000/status"
```

---

## 📥 Data Ingestion

### How It Works

**File: `data_ingestion.py`**

#### Step 1: Load Documents
```python
load_documents()  # Scans /data directory
```
- Supports: TXT, CSV, PDF
- Skips unsupported formats
- Reports errors for failed files

#### Step 2: Text Splitting
```python
split_text(documents)  # Recursive character splitting
```
- **Chunk Size**: 1000 tokens
- **Overlap**: 200 tokens (provides context continuity)
- Prevents losing context at chunk boundaries

#### Step 3: Embed & Store
```python
save_to_chroma(chunks)  # Generate embeddings and store
```
- Uses `all-MiniLM-L6-v2` for embeddings (384-dim vectors)
- Creates vector database in `chroma_db/`
- Persists to disk for reuse

### Running Ingestion

```bash
python data_ingestion.py
```

**Output example:**
```
Loading embedding model...
Creating vector store...
Split 5 documents into 45 chunks.
Saved 45 chunks to chroma_db/.
```

### Clearing & Rebuilding Database
The script automatically clears old data on each run:
```python
if os.path.exists(CHROMA_PATH):
    shutil.rmtree(CHROMA_PATH)  # Fresh start
```

To preserve old data, modify the script or use manual ChromaDB operations.

---

## ⚙️ Configuration

### Paths & Directories

| Variable | Default | Purpose |
|----------|---------|---------|
| `CHROMA_PATH` | `chroma_db/` | ChromaDB vector store location |
| `DATA_PATH` | `data/` | Input dataset directory |
| `MODEL_NAME` | `qwen2.5` | Ollama model identifier |

**Change in code:**
```python
# main.py & data_ingestion.py
CHROMA_PATH = "custom_db_path"
DATA_PATH = "custom_data_path"
MODEL_NAME = "qwen2.5"  # or other Ollama model
```

### Server Configuration

**main.py:**
```python
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, 
                host="0.0.0.0",      # Listen on all interfaces
                port=8000,           # Change port if needed
                workers=1)           # Number of workers
```

### Embedding Model

**data_ingestion.py:**
```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

**Alternative models:**
- `all-mpnet-base-v2` - Higher quality (slower)
- `sentence-transformers/all-distilroberta-v1` - Faster, lighter
- `intfloat/e5-small` - Specialized for retrieval

### Retrieval Settings

**main.py - /chat endpoint:**
```python
docs = db.similarity_search(request.question, k=3)  # Retrieve top-3 docs
```

Adjust `k` parameter:
- `k=1`: Fastest, single most relevant doc
- `k=3`: Balanced (default)
- `k=5+`: More context, slower

### Text Chunking

**data_ingestion.py:**
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # Tokens per chunk
    chunk_overlap=200,      # Overlap between chunks
    length_function=len,
    add_start_index=True,
)
```

Effects on performance:
- **Smaller chunks** (500): Better precision, but may lose context
- **Larger chunks** (2000+): More context, but slower searching

---

## 💡 Tips & Tricks

### 1. **Optimize Retrieval Quality**
```python
# In main.py - retrieve more docs for better context
docs = db.similarity_search(request.question, k=5)  # Default is 3
```
More docs = more context but slower response. Start with k=3.

### 2. **Cache Embeddings Model**
The HuggingFace model downloads automatically on first run (~100MB).
```bash
# Pre-download to avoid delays:
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

### 3. **Use Different LLM Models**
Ollama supports multiple models. Try these alternatives:
```bash
ollama pull mistral      # Smaller, faster
ollama pull neural-chat  # Specialized for chat
ollama pull dolphin-mixtral  # More creative
```

Then update `MODEL_NAME` in code:
```python
MODEL_NAME = "mistral"  # Use Mistral instead
```

### 4. **Stream Long Responses**
The API already streams responses. For better UX in frontend:
```javascript
// JavaScript example
const response = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ question: 'Your question' })
});

const reader = response.body.getReader();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(new TextDecoder().decode(value));  // Print streaming chunks
}
```

### 5. **Batch Upload Multiple Files**
Create a utility script:
```bash
#!/bin/bash
for file in /path/to/files/*; do
  curl -X POST "http://localhost:8000/upload" -F "file=@$file"
done
```

### 6. **Monitor ChromaDB Size**
```bash
# Check database directory size
du -sh chroma_db/
```

### 7. **Improve Response Accuracy**
- Add more relevant data to `/data`
- Use higher quality documents (avoid noise/formatting issues)
- Adjust chunk_size based on document complexity
- Test with multiple k values (1, 3, 5) to find optimal retrieval

### 8. **Load Testing with Script**
```python
import requests
import time

questions = [
    "What is the main topic?",
    "Summarize the content",
    "Key points?"
]

for q in questions:
    start = time.time()
    response = requests.post(
        "http://localhost:8000/chat",
        json={"question": q}
    )
    print(f"Q: {q} | Time: {time.time()-start:.2f}s")
```

### 9. **Custom System Prompt**
Modify the prompt template in main.py for different behavior:
```python
prompt = f"""You are a helpful assistant. Be concise and professional.
Context:
{context}

Question: {request.question}

Answer:"""
```

### 10. **Persist Across Restarts**
ChromaDB automatically persists to `chroma_db/`. To backup:
```bash
cp -r chroma_db/ chroma_db_backup/
```

---

## 🐛 Troubleshooting

### **Error: "Database not initialized"**
**Solution:** Run data ingestion first:
```bash
python data_ingestion.py
```

### **Error: "Connection refused" (Ollama)**
**Check:**
```bash
# Ollama not running
ollama serve  # Start Ollama in new terminal

# Verify it's accessible
curl http://localhost:11434/api/tags
```

### **Error: "Model not found" (qwen2.5)**
**Solution:**
```bash
ollama pull qwen2.5
# Or use alternative:
ollama pull mistral
# Update MODEL_NAME in code
```

### **Slow Response Time**
**Causes & Solutions:**
1. **Large context**: Reduce `k` from 3 to 1
2. **Slow LLM**: Use faster model → `ollama pull mistral`
3. **Slow embedding**: Pre-calculate embeddings, use faster model
4. **Network**: Ensure Ollama and API are on same host

### **Memory Issues**
**Symptoms:** Crashes or freezing
**Solutions:**
1. Use smaller embedding model (`sentence-transformers/all-distilroberta-v1`)
2. Reduce chunk_size to 500
3. Use smaller LLM: `ollama pull phi` (2.7B parameters)

### **ChromaDB Corrupted**
**Solution:** Clear and rebuild:
```bash
rm -rf chroma_db/
python data_ingestion.py
```

### **CORS Issues (Frontend)**
Add CORS middleware to main.py:
```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify: ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### **PDF Parsing Issues**
If PDFs fail to load, ensure they're not encrypted:
```python
# In data_ingestion.py - handle PDF errors gracefully
except Exception as e:
    print(f"Error loading {filename}: {e}")
    # Document will be skipped
```

---

## 📂 Project Structure

```
cinear_model/
├── main.py                    # FastAPI application (chat, upload, status endpoints)
├── data_ingestion.py          # Document loading, chunking, embedding pipeline
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── data/                      # Input documents (TXT, CSV, PDF)
│   ├── document1.txt
│   ├── document2.csv
│   └── document3.pdf
├── chroma_db/                 # ChromaDB vector store (auto-generated)
│   ├── chroma.sqlite3
│   └── bd8eba05-4c0f-4024-b4b8-aca3339e8225/
└── venv/                      # Virtual environment (auto-generated)
```

### File Descriptions

| File | Purpose |
|------|---------|
| `main.py` | FastAPI server with REST endpoints |
| `data_ingestion.py` | ETL pipeline for document processing |
| `requirements.txt` | pip dependencies |
| `data/` | Input dataset directory |
| `chroma_db/` | Vector database (created after running ingestion) |

---

## 🚀 Deployment Considerations

### Production Ready?
- ✅ Streaming responses
- ✅ Error handling
- ⚠️ No authentication (add before production)
- ⚠️ Single worker (scale with multiple workers)
- ⚠️ No rate limiting (add before public deployment)

### Docker Deployment
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

### Load Balancing
For higher throughput:
```bash
uvicorn main:app --workers 4 --host 0.0.0.0 --port 8000
```

---

## 📚 References

- **FastAPI**: https://fastapi.tiangolo.com
- **LangChain**: https://python.langchain.com
- **ChromaDB**: https://www.trychroma.com
- **Ollama**: https://ollama.ai
- **Qwen**: https://huggingface.co/Qwen/Qwen2.5-7B
- **HuggingFace Embeddings**: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2


---

## 💬 Support & Contributions

For issues, questions, or contributions, please [specify contact/repository details].

---

**Last Updated:** April 2026  
**Version:** 1.0.0
