import os
import shutil
import smtplib
from email.mime.text import MIMEText
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

app = FastAPI(title="Qwen 2.5 RAG API", description="A chatbot backend for querying datasets using Qwen 2.5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# Configuration
CHROMA_PATH = "chroma_db"
DATA_PATH = "data"
MODEL_NAME = "qwen2.5"
OLLAMA_URL = os.getenv("OLLAMA_URL", "https://x3czfl32-11434.asse.devtunnels.ms")
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")

os.makedirs(DATA_PATH, exist_ok=True)

# Global variables to cache DB connection
_embeddings = None
_db = None

def get_db():
    global _embeddings, _db
    if _db is not None:
        return _db
    if not os.path.exists(CHROMA_PATH):
        return None
    _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    _db = Chroma(persist_directory=CHROMA_PATH, embedding_function=_embeddings)
    return _db


class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

class ContactRequest(BaseModel):
    name: str
    email: str
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    db = get_db()
    if not db:
        raise HTTPException(status_code=500, detail="Database not initialized.")
    
    # Retrieve docs
    docs = db.similarity_search(request.question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Keep the answer concise and strictly related to the context.

Context:
{context}

Question: {request.question}

Helpful Answer:"""

    try:
        llm = Ollama(model=MODEL_NAME, base_url=OLLAMA_URL)
        
        # Generator function for streaming response
        def generate():
            for chunk in llm.stream(prompt):
                yield chunk
                
        return StreamingResponse(generate(), media_type="text/plain")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM Error: {str(e)}")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(DATA_PATH, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {"filename": file.filename, "message": "File uploaded successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def status():
    return {"status": "running", "database_initialized": os.path.exists(CHROMA_PATH)}

@app.post("/api/contact")
async def contact(request: ContactRequest):
    try:
        msg = MIMEText(f"Name: {request.name}\nEmail: {request.email}\nMessage: {request.message}")
        msg['Subject'] = 'Contact Us Message'
        msg['From'] = EMAIL_USER
        msg['To'] = EMAIL_USER

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_USER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_USER, EMAIL_USER, msg.as_string())
        server.quit()

        return {"message": "Email sent successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to send email: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
