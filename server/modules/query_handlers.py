import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq # Or whichever LLM you are using
from logger import logger

# --- 1. Load Database and Create Chain (This runs only ONCE on server startup) ---
PERSIST_DIR = "./chroma_store"

logger.info("Loading vector database...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L12-v2")
vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

logger.info("Initializing LLM and QA chain...")
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.2) # Example LLM

# The actual, ready-to-use chain object
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)
logger.info("✅ QA Chain is ready.")
# ------------------------------------------------------------------------------------


# --- 2. Define a function to RUN the pre-loaded chain ---
def run_query(user_input: str):
    """
    Runs the pre-loaded QA chain with the user's input.
    """
    try:
        logger.debug(f"Running chain for input: {user_input}")
        
        # Use the qa_chain object we created above
        result = qa_chain({"query": user_input})
        
        # Format the response
        response = {
            "response": result['result'],
            "source_documents": [doc.metadata.get("source", "") for doc in result['source_documents']]
        }
        logger.debug(f"Chain response: {response}")
        return response
    except Exception as e:
        logger.exception("Error in run_query function")
        raise



# def query_chain(chain, user_input: str):
#     try:
#         logger.debug(f"Running chain for input: {user_input}")
#         result=chain({"query": user_input})
#         response={
#             "response": result['result'],
#             "source_documents": [doc.metadata.get("source","") for doc in result['source_documents']]
#         }
#         logger.debug(f"Chain response: {response}")
#         return response
#     except Exception as e:
#         logger.exception("Error in query_chain")
#         raise

