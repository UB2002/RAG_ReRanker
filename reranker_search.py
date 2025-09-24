from flow import get_chunks, tokenize, LAMBDA, M

def search_reranker(q, k, model, index, bm25, chunk_ids, conn, sources, lambda_=LAMBDA, m=M):
    q_emb = model.encode(q, normalize_embeddings=True).reshape(1, -1)
    D, I = index.search(q_emb, m)
    q_tokens = tokenize(q)
    bm25_scores = bm25.get_scores(q_tokens)
    blended = []
    for idx in range(m):
        faiss_idx = I[0][idx]
        vec_score = D[0][idx]
        bm25_score = bm25_scores[faiss_idx]
        blend_score = vec_score + lambda_ * bm25_score
        blended.append((blend_score, faiss_idx))
    blended.sort(reverse=True)
    contexts = []
    for score, faiss_idx in blended[:k]:
        chunk_id = chunk_ids[faiss_idx]
        ctx = get_chunks(chunk_id, conn, sources)
        if ctx:
            ctx['score'] = score
            contexts.append(ctx)
    return contexts