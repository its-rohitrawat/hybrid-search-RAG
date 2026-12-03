#claude + citations

import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()


def generate_answer(question, top_chunks):
    content = [
        {
            "type": "document",
            "source": {
                "type": "text",
                "media_type" :"text/plain",
                "data": chunk["text"],
            },
            "title":chunk["title"],
            "context":f"chunk_id={chunk['id']}; url = {chunk['source_url']}",
            "citations" : {"enabled":True}
        }
        for chunk in top_chunks
    ]
    content.append({"type":"text", "text": question})

    answer = client.messages.create(
        model="claude-opus-5-5",
        max_tokens = 16000,
        system = "Answer only from sources; cite factual claims.",
        messages=[{"role":"user","content": content}],
    )
    return answer