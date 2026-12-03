#cohere embeddings calls

from app.ingestion import chunks

import cohere

co = cohere.ClientV2(api_key="Cohere-api-key")

vectors = co.embed(
    model="embed-v5.0-pro",
    texts=[chunk.page_content for chunk in chunks],
    input_type="search_document",
    output_dimension=1024,
    embedding_types=["float"]
).embeddings.float_

from pinecone import Pinecone, SchemaBuilder

pc = Pinecone(api_key="pinecone-api-key")

schema = (
    SchemaBuilder()
    .add_dense_vector_field(
        "embedding", dimension=1024, metric="cosine"
    ).build()
)

#Create once; skip if it already exists
pc.indexes.create(name="hybrid-docs-rag", schema=schema)

index = pc.index("hybrid-docs-rag")

records = [
    {
        "_id":str[i],
        "embedding": vectors[i],
        "text": chunks[i].page_content,
        "source_url": chunks[i].metadata["source"],
        "title": chunks[i].metadata.get("title", "Untitled"),

        }
        for i in range(len(chunks))
]
index.documents.upsert(namespace="docs", documents=records)