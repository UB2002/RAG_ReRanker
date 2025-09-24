# Web Service Performance Analysis

This project contains a simple web service built to analyze and benchmark the performance of different kinds of API endpoints. It's a great way to explore how I/O-bound versus CPU-bound tasks behave in a web context.

## Setup

1.  **Prerequisites**: Ensure you have Python 3.8+ and `pip` installed.

2.  **Clone the repository**:
    ```bash
    git clone <your-repository-url>
    cd <repository-directory>
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

Start the web server using `uvicorn`. It will be accessible at `http://127.0.0.1:8000`.

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Example `curl` Requests

Here are two examples to test the running service.

#### Easy Request

This is a simple `GET` request to an asynchronous endpoint that simulates a quick, non-blocking I/O operation.

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"q": "What is the subject matter of Regulation (EU) 2023/1230?", "k": 3, "mode": "baseline"}'
```

#### Tricky Request

This `POST` request hits a synchronous, CPU-bound endpoint. It requires a JSON payload with a specific structure and triggers a computationally intensive task on the server, blocking the server's event loop.

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"q": "How can the list of high-risk machinery in Annex I be amended?", "k": 5, "mode": "reranker"}'
```


## What I Learned

I learned of implementing a hybrid reranker and wrapping it in a FastAPI endpoint, making the whole system practical and scalable and it showed me how APIs turn complex retrieval into easy-to-use tools.

Building this project taught me about rerankers in RAG pipelines; they refine initial search results by re-scoring for relevance, which dramatically improved retrieval quality for tricky queries that pure semantic search missed.

Rag application and its essintial for better result for an ai model it pulls in relevant document chunks to ground answers in real facts, cutting down on hallucinations and making responses more accurate, especially for specialized docs like legal regulations