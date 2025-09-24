import numpy as np
from flow import get_chunks

def search_baseline(q, k, model, index, chunk_ids, conn, sources):
    q_emb = model.encode(q, normalize_embeddings=True).reshape(1, -1)
    D, I = index.search(q_emb, k)
    contexts = []
    for idx in range(k):
        faiss_idx = I[0][idx]
        chunk_id = chunk_ids[faiss_idx]
        ctx = get_chunks(chunk_id, conn, sources)
        if ctx:
            ctx['score'] = float(D[0][idx])
            contexts.append(ctx)
    return contexts