# RAG_ReRanker hybrid apporach

This project builds a small question-answering service using Retrieval-Augmented Generation (RAG) over a set of industrial safety PDFs, including Regulation (EU) 2023/1230. It features a baseline similarity search enhanced with a hybrid reranker for better accuracy. The system is powered by a FastAPI server and includes automated result generation for evaluation.
## Setup


1.  **Clone the repository**:
    ```bash
    git clone https://github.com/UB2002/RAG_ReRanker
    cd RAG_ReRanker
    ```

1.  **Install dependencies**:
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

## How to Run

Start the web server using `uvicorn`. It will be accessible at `http://127.0.0.1:8000`.

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
# or 
fastapi dev server.py
```

## Example `curl` Requests

Here are two examples to test the running service.

#### Easy Request

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"q": "What is the subject matter of Regulation (EU) 2023/1230?", "k": 3, "mode": "baseline"}'
```

#### Tricky Request


```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"q": "How can the list of high-risk machinery in Annex I be amended?", "k": 5, "mode": "reranker"}'
```


## What I Learned

I learned of implementing a hybrid reranker and wrapping it in a FastAPI endpoint, making the whole system practical and scalable and it showed me how APIs turn complex retrieval into easy-to-use tools.

Building this project taught me about rerankers in RAG pipelines; they refine initial search results by re-scoring for relevance, which dramatically improved retrieval quality for tricky queries that pure semantic search missed.

Rag application and its essintial for better result for an ai model it pulls in relevant document chunks to ground answers in real facts, cutting down on hallucinations and making responses more accurate, especially for specialized docs like legal regulations