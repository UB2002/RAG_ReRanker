import os
import json
import sqlite3
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
import pickle

from flow import tokenize

DATA_DIR = 'data'
SOURCES_FILE = 'source.json'
DB_FILE = 'db.sqlite'
FAISS_INDEX = 'faiss_index.pkl'
BM25_FILE = 'bm25.pkl'
CHUNK_IDS_FILE = 'chunk_ids.pkl'

def main():
    # Create SQLite DB with filename and title columns
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS chunks
                 (id INTEGER PRIMARY KEY, filename TEXT, title TEXT, page INTEGER, text TEXT)''')
    conn.commit()

    # Load sources
    with open(SOURCES_FILE) as f:
        sources = json.load(f)

    # Ingest PDFs and chunk
    for filename in os.listdir(DATA_DIR):
        if filename.endswith('.pdf'):
            path = os.path.join(DATA_DIR, filename)
            reader = PdfReader(path)
            # Find matching title from sources.json
            title = next(
                (s["title"] for s in sources if filename in s["url"] or filename in s["title"]),
                filename
            )
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    chunks = [ch.strip() for ch in text.split('\n\n') if len(ch.strip()) > 50]
                    for chunk in chunks:
                        c.execute(
                            "INSERT INTO chunks (filename, title, page, text) VALUES (?, ?, ?, ?)",
                            (filename, title, page_num + 1, chunk)
                        )
    conn.commit()

    # Fetch all chunks for embedding
    c.execute("SELECT id, text FROM chunks ORDER BY id")
    rows = c.fetchall()
    chunk_ids = [row[0] for row in rows]
    texts = [row[1] for row in rows]

    # Build embeddings + FAISS
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeds = model.encode(texts, normalize_embeddings=True)
    dim = embeds.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeds))
    faiss.write_index(index, FAISS_INDEX)

    # BM25 index
    tokenized_texts = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_texts)
    with open(BM25_FILE, 'wb') as f:
        pickle.dump(bm25, f)

    # Save chunk_ids
    with open(CHUNK_IDS_FILE, 'wb') as f:
        pickle.dump(chunk_ids, f)

    conn.close()
    print("Ingestion complete.")

if __name__ == '__main__':
    main()