import os
import shutil
from langchain_community.document_loaders import TextLoader, CSVLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
CHROMA_PATH = "chroma_db"
DATA_PATH = "data"

def load_documents():
    """Loads documents from the data directory."""
    documents = []
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created '{DATA_PATH}' directory. Please place your datasets there.")
        return documents

    for filename in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, filename)
        try:
            if filename.endswith(".txt"):
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            elif filename.endswith(".csv"):
                loader = CSVLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            elif filename.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            # Add more loaders as needed (JSON, etc.)
            else:
                print(f"Skipping unsupported file type: {filename}")
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            
    return documents

def split_text(documents):
    """Splits documents into smaller chunks for embeddings."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

def save_to_chroma(chunks):
    """Saves chunks into ChromaDB."""
    # Clear out the database first if you want to start fresh
    if os.path.exists(CHROMA_PATH):
        print("Clearing existing Chroma database...")
        shutil.rmtree(CHROMA_PATH)

    # Initialize the embedding model (downloads automatically)
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Creating vector store...")
    db = Chroma.from_documents(
        chunks, embeddings, persist_directory=CHROMA_PATH
    )
    db.persist()
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")

def generate_data_store():
    documents = load_documents()
    if not documents:
        print("No documents found. Exiting.")
        return
    chunks = split_text(documents)
    save_to_chroma(chunks)

if __name__ == "__main__":
    generate_data_store()
