from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

def generate_answer(query: str, relevant_chunks: list) -> str:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    context = "\n\n---\n\n".join([chunk.page_content for chunk in relevant_chunks])
    
    prompt = f"""You are a helpful company assistant.
Answer the question ONLY using the context below.
If the answer is not in the context, say "I don't have that information."
Always mention which part of the document your answer came from.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    
    return response.choices[0].message.content