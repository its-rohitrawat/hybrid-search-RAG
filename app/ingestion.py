#load, clean, chunk pages

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

urls = [
    "https://fastapi.tiangolo.com/tutorial/body/",
    "https://fastapi.tiangolo.com/tutorial/first-steps",
]

loader = WebBaseLoader(web_path=urls, raise_for_status=True)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1200,
    chunk_overlap = 200,
)
chunks = splitter.split_documents(documents)

print("Total chunks: ", len(chunks))
print(chunks[0].page_content[:300])