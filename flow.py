import re
import json
import faiss
import pickle
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

DB_FILE = 'db.sqlite'
FAISS_INDEX = 'faiss_index.pkl'
BM25_FILE = 'bm25.pkl'
CHUNK_IDS_FILE = 'chunk_ids.pkl'
SOURCES_FILE = 'source.json'
THRESHOLD = 0.6
LAMBDA = 0.3
M = 50

def load_resources():
    with open(SOURCES_FILE) as f:
        sources = json.load(f)
    # Convert sources list to dict with title as key
    sources_dict = {
        s["title"]: {"title": s["title"], "url": s.get("url", "")}
        for s in sources
    }
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    index = faiss.read_index(FAISS_INDEX)
    with open(BM25_FILE, 'rb') as f:
        bm25 = pickle.load(f)
    with open(CHUNK_IDS_FILE, 'rb') as f:
        chunk_ids = pickle.load(f)
    return model, index, bm25, chunk_ids, conn, sources_dict

def get_chunks(chunk_id, conn, sources):
    c = conn.cursor()
    c.execute("SELECT filename, title, page, text FROM chunks WHERE id = ?", (chunk_id,))
    row = c.fetchone()
    if row:
        filename, title, page, text = row
        # Use title to look up source info, fallback to filename if title not found
        source_info = sources.get(title, {"title": title or filename, "url": ""})
        return {
            "text": text,
            "score": 0.0,
            "source": source_info["title"],
            "url": source_info["url"],
            "page": page,
        }
    return None

def split_sentences(text):
    return [s.strip() for s in re.split(
        r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text
    ) if s.strip()]

def generate_answer(q, contexts, model, threshold=THRESHOLD):
    q_emb = model.encode(q, normalize_embeddings=True)
    sentences = []
    for ctx in contexts:
        sents = split_sentences(ctx['text'])
        for sent in sents:
            sentences.append({'sent': sent, 'ctx': ctx})
    if not sentences:
        return None
    sent_embs = model.encode([s['sent'] for s in sentences], normalize_embeddings=True)
    sims = np.dot(sent_embs, q_emb)
    max_idx = np.argmax(sims)
    max_sim = sims[max_idx]
    if max_sim < threshold:
        return None
    best = sentences[max_idx]
    ans = best['sent']
    citation_parts = [
        f"{best['ctx']['source']} (page {best['ctx']['page']})",
    ]
    if best['ctx']['url']:
        citation_parts.append(best['ctx']['url'])
    citation = ", ".join(citation_parts)
    answer = f"{ans} [Citation: {citation}]"
    return answer

def tokenize(text):
    return text.lower().split()