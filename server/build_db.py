import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Define paths ---
KNOWLEDGE_BASE_DIR = "./knowledge_base"
PERSIST_DIR = "./chroma_store"

# --- Load all documents from the knowledge base ---
docs = []
print("Loading documents from knowledge base...")
for filename in os.listdir(KNOWLEDGE_BASE_DIR):
    if filename.endswith(".pdf"):
        path = os.path.join(KNOWLEDGE_BASE_DIR, filename)
        try:
            loader = PyPDFLoader(path)
            docs.extend(loader.load())
            print(f"  - Loaded {filename}")
        except Exception as e:
            print(f"  - Failed to load {filename}: {e}")

if not docs:
    print("No documents loaded. Exiting.")
    exit()

# --- Split documents into chunks ---
print("Splitting documents into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = splitter.split_documents(docs)

# --- Create embeddings and build the vector store ---
print("Creating embeddings and building Chroma database...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L12-v2")

# Create a new Chroma database from the documents and persist it
vectorstore = Chroma.from_documents(
    documents=texts, 
    embedding=embeddings, 
    persist_directory=PERSIST_DIR
)
vectorstore.persist()

print(f"\n✅ Chroma database with {len(texts)} chunks has been created successfully in '{PERSIST_DIR}'")