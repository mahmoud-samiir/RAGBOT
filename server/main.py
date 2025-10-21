from logging import Logger
from fastapi import FastAPI,UploadFile,File,Form,Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from modules.load_vectorstore import load_vectorstore
from modules.llm import get_llm_chain
from modules.query_handlers import run_query
from logger import logger
from pydantic import BaseModel





app=FastAPI(title="RAGBOT API",description="API for RAGBOT application",version="1.0.0")

# allow frontend to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def catch_exception_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        logger.exception("Error in request processing")
        return JSONResponse(status_code=500, content={"error": "Internal Server Error"})




# @app.post("/upload_pdfs/")
# async def upload_pdfs(files: List[UploadFile] = File(...)):
#     try:
#         logger.info(f"Received {len(files)} files for upload")
#         load_vectorstore(files)
#         logger.info("Documents added to chroma store and chain initialized")
#         return {"message": f"Successfully processed {len(files)} files."}
#     except Exception as e:
#         logger.exception("Error in upload_pdfs endpoint")
#         return JSONResponse(status_code=500, content={"error": "Failed to process uploaded files"})


class Query(BaseModel):
    query: str
@app.post("/ask/")
async def ask_question(query: Query):
    try:
        logger.info(f"Received query: {query.query}")
        # --- Call the new function correctly ---
        result = run_query(query.query)
        logger.info(f"Generated response for query: {query.query}")
        return {"answer": result}
    except Exception as e:
        logger.exception("Error in ask_question endpoint")
        # Consider returning a proper error response
        return {"error": str(e)}

# @app.post("/ask/")
# async def ask_question(question: str = Form(...)):
#     try:
#         logger.info(f"User query: {question}")
#         from langchain.vectorstores import Chroma
#         from langchain.embeddings import HuggingFaceEmbeddings
#         from modules.load_vectorstore import PERSIST_DIR

#         vectorstore= Chroma(persist_directory=PERSIST_DIR, embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L12-v2"))
#         chain = get_llm_chain(vectorstore)
#         result = query_chain(chain, question)
#         logger.info("query successful")
#         return {"answer": result}
#     except Exception as e:
#         logger.exception("Error in /ask endpoint")
#         return JSONResponse(status_code=500, content={"error": "Failed to process question"})



@app.get("/test")
async def test_endpoint():
    return {"message": "This is a test endpoint"}

