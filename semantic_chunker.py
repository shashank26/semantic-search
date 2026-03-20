from typing import Generator, List
import faiss
import numpy as np
from tiktoken import get_encoding
from chunk import Chunk

from embedding_batcher import batch_chunks
from embedding_providers.bge_embedding_provider import BGEEmbeddingProvider
from lib import normalize_vector
from read import content
from prompt_llama3 import prompt_llama3

from rank_bm25 import BM25Okapi

from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-base")

CHUNK_SIZE = 400
OVERLAP_SIZE = 50


def get_tokenizer():
    return get_encoding("cl100k_base")


def get_paragraphs(text: str) -> List[str]:
    return [para.strip() for para in text.split("\n\n") if para.strip()]


def split_tokens(
    tokenizer, chunk_id: int, tokens: List[int], current_tokens: List[int]
):
    i = 0
    c_id = chunk_id
    chunks = []
    while i < len(tokens):
        current_tokens_len = len(current_tokens)
        current_tokens.extend(tokens[i : CHUNK_SIZE - current_tokens_len])
        i += CHUNK_SIZE - current_tokens_len
        if len(current_tokens) < CHUNK_SIZE:
            continue
        text = tokenizer.decode(current_tokens)
        chunk = Chunk(c_id, text, len(current_tokens))
        c_id += 1
        chunks.append(chunk)
        current_tokens = current_tokens[-OVERLAP_SIZE:]

    return (chunks, current_tokens, c_id)


chunk_store = []


def chunk_document(text: str) -> Generator[Chunk, None, None]:
    # def chunk_document(text: str):
    current_tokens = []
    chunk_id = 0
    paragraphs = get_paragraphs(text)
    tokenizer = get_tokenizer()

    for paragraph in paragraphs:
        paragraph_tokens = tokenizer.encode(paragraph)
        if len(paragraph_tokens) > CHUNK_SIZE:
            chunks, c_t, c_id = split_tokens(
                tokenizer, chunk_id, paragraph_tokens, current_tokens
            )
            for chunk in chunks:
                yield chunk
            current_tokens = c_t
            chunk_id = c_id
            continue
        elif len(current_tokens) + len(paragraph_tokens) > CHUNK_SIZE:
            text = tokenizer.decode(current_tokens)
            yield Chunk(chunk_id, text, len(current_tokens))
            chunk_id += 1
            current_tokens = current_tokens[-OVERLAP_SIZE:]

        current_tokens.extend(paragraph_tokens)

    if current_tokens:
        chunk_text = tokenizer.decode(current_tokens)
        yield Chunk(chunk_id, chunk_text, len(current_tokens))


chunk_stream = chunk_document(content)

provider = BGEEmbeddingProvider()

index = None


def build_bm25(chunks):
    tokenized_chunks = [chunk.text.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25, tokenized_chunks


for batch in batch_chunks(chunk_stream, batch_size=8):
    texts = []

    for chunk in batch:
        chunk_store.append(chunk)
        texts.append(chunk.text)

    embeddings = provider.embed(texts)

    if index is None:
        dimension = len(embeddings[0])
        index = faiss.IndexFlatIP(dimension)

    vectors = np.array([normalize_vector(e) for e in embeddings], dtype="float32")

    index.add(vectors)

print(index.ntotal)
bm25, _ = build_bm25(chunk_store)
query = "What are documentation bugs?"


def dense_search(top_k=5):
    query_embedding = provider.embed([query])[0]
    query_vector = np.array([query_embedding], dtype="float32")
    k = 5
    distances, indices = index.search(query_vector, top_k)
    results = [chunk_store[i] for i in indices[0]]
    return results


def bm25_search(top_k=5):
    scores = bm25.get_scores(query.lower().split())
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        :top_k
    ]
    return [chunk_store[i] for i in ranked_indices]


def get_answer(chunks):
    context = "\n\n".join([r.text for r in chunks])

    prompt = f"""
    Answer the question using ONLY the provided context.
    If the answer is not in the context, say you don't know.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    ans = prompt_llama3(prompt)
    return ans


def rerank_bge(query, chunks, top_k=3):
    pairs = [(query, chunk.text) for chunk in chunks]

    scores = reranker.predict(pairs)

    scored = list(zip(chunks, scores))

    ranked = sorted(scored, key=lambda x: x[1], reverse=True)

    return [c[0] for c in ranked[:top_k]]


sparse_results = bm25_search()
dense_results = dense_search(5)

seen = set()
final = []


for chunk in dense_results + sparse_results:
    if chunk._id not in seen:
        seen.add(chunk._id)
        final.append(chunk)


ans = get_answer(final)
print(ans)

rr_top_k = rerank_bge(query, final, 3)

ans = get_answer(rr_top_k)
print(ans)

# for testing
# def rerank_with_llm(query, chunks, top_k=3):
#     scored = []

#     for chunk in chunks:
#         prompt = f"""
# Query: {query}

# Passage:
# {chunk.text}

# On a scale of 1 to 10, how relevant is this passage to the query?
# Only return a number.
# """
#         try:
#             score = prompt_llama3(prompt)
#             score = int(score.strip())
#         except:
#             score = 0

#         scored.append((chunk, score))

#     ranked = sorted(scored, key=lambda x: x[1], reverse=True)

#     return [c[0] for c in ranked[:top_k]]


# total = dense_results + sparse_results

# rr_top_k = rerank_with_llm(
#     query,
#     total[:10],
# )


