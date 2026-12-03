# pinecone + bm25
from app.embeddings import co, index, chunks
import re
from rank_bm25 import BM25Okapi
from app.fusion import reciprocal_rank_fusion
from app.generator import generate_answer

def tokenize(text):
    return re.findall(r"\w+", text.lower())

bm25 = BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])

from pinecone import DenseVectorQuery

# --- loop: runs once per question ---
while True:
    question = input("\nAsk a question (or press Enter to quit): ")
    if question == "":
        break

    qvec = co.embed(
        model="embed-v5.0-pro",
        texts=[question],
        input_type="search_query",
        output_dimension=1024,
        embedding_types=["float"],
    ).embeddings.float_[0]

    response = index.documents.search(
        namespace="docs",
        top_k=10,
        score_by=[DenseVectorQuery(field="embedding", values=qvec)],
        include_fields=["text", "source_url", "title"]

    )
    dense_ids = [match.id for match in response.matches]

    #bm_25 and chunk_ids refer to the same chunk order.

    bm25_scores = bm25.get_scores(tokenize(question))
    ranked_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i], reverse=True,
    )[:10]
    lexical_ids = [str(i) for i in ranked_indices]

    fused_ids = reciprocal_rank_fusion([dense_ids, lexical_ids])

    print("dense:", dense_ids)
    print("bm25: ", lexical_ids)
    print("fused: ", fused_ids)
        top_chunks = [
        {"id": cid,
         "text": chunks[int(cid)].page_content,
         "title": chunks[int(cid)].metadata.get("title", "Untitled"),
         "source_url": chunks[int(cid)].metadata["source"]}
        for cid in fused_ids[:5]
    ]
    answer = generate_answer(question, top_chunks)
    for block in answer.content:
        if block.type == "text":
            print(block.text, end="")
            for c in block.citations or []:
                print(f" [source: {top_chunks[c.document_index]['source_url']}]", end="")
    print()