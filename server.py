# server.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from flow import load_resources, generate_answer
from baseline_search import search_baseline
from reranker_search import search_reranker

app = FastAPI()

# Load resources at startup
model, index, bm25, chunk_ids, conn, sources = load_resources()

# Pydantic model for request body
class SearchRequest(BaseModel):
    q: str
    k: int = 5
    mode: str

@app.post("/ask")
async def ask(data: SearchRequest):
    q = data.q
    k = data.k
    mode = data.mode

    # Validate inputs
    if not q:
        raise HTTPException(status_code=400, detail="Missing query")
    if mode not in ["baseline", "reranker"]:
        raise HTTPException(status_code=400, detail="Invalid mode")

    # Perform search based on mode
    if mode == "baseline":
        contexts = search_baseline(q, k, model, index, chunk_ids, conn, sources)
        reranker_used = False
    elif mode == "reranker":
        contexts = search_reranker(q, k, model, index, bm25, chunk_ids, conn, sources)
        reranker_used = True
    else:
        raise HTTPException(status_code=500, detail="Internal Server Error")
    # Generate answer
    answer = generate_answer(q, contexts, model)

    return {
        "answer": answer,
        "contexts": contexts,
        "reranker_used": reranker_used
    }