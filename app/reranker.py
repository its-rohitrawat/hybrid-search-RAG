#cohere reranking

import cohere

co = cohere.ClientV2(api_key="Cohere-api-key")

vectors = co.embed(
    model="embed-v5.0-pro",
    texts=[chunk.page_content for chunk in chunks],
    input_type="search_document",
    output_dimension=1024,
    embedding_types=["float"]
).embeddings.float 