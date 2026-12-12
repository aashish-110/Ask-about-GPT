import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import APIError, Groq
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).with_name(".env"))
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY is not set")

client = Groq(api_key=my_api_key)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
groq_model = "openai/gpt-oss-120b"

documents = [
    "ChatGPT is OpenAI's conversational AI assistant for writing, learning, coding, research, planning, and everyday questions.",
    "ChatGPT can offer different model families such as Sol, Terra, and Astra. Availability depends on the product, account, workspace, and current model rollout.",
    "Fast models handle everyday answers, summaries, brainstorming, translation, and drafting, while reasoning models spend more time on difficult problems; quality depends on model, prompt, context, and fact-checking.",
    "ChatGPT can work with text, images, files, voice, data analysis, and image generation when those tools are available on your account.",
    "People use ChatGPT to draft emails, create documents, rewrite text, prepare presentations, summarize information, translate languages, brainstorm ideas, tutor, analyze files, and organize plans.",
    "Developers use ChatGPT for debugging, explaining code, designing systems, writing tests, and automating repetitive technical work.",
    "ChatGPT can support tutoring, research, data exploration, and decision preparation, but important facts should still be checked with reliable sources.",
    "ChatGPT offers individual plans such as Free, Plus, and Pro, with different levels of model access, tools, limits, and availability.",
    "A ChatGPT subscription is for using the ChatGPT app; OpenAI API usage is a separate service with separate billing.",
    "There is no single best model for every task; choose based on whether you need speed, deeper reasoning, coding help, or broader tools.",
    "Current individual plan pricing is Free at $0, Plus at $20 per month, and Pro at $100 or $200 per month; prices, taxes, limits, and availability can vary by region and change over time.",
]
document_embeddings = embedding_model.encode(documents)

app = FastAPI()
app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).with_name("static")),
    name="static",
)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query_embedding, limit=3):
    scores = []
    for i, document in enumerate(document_embeddings):
        score = cosine_similarity(query_embedding, document)
        scores.append((score, documents[i]))
    scores.sort(reverse=True)
    return scores[:limit]


def ask_llm(question, context):
    sys_prompt = f"Answer the question in one or two short sentences. Answer only from these retrieved notes: {context}. Do not hallucinate. If the answer is not in the notes, say 'I don't know the answer to that question.'"
    sys_message = {
        "role": "system",
        "content": sys_prompt,
    }
    message = {
        "role": "user",
        "content": question,
    }
    messages = [sys_message, message]
    response = client.chat.completions.create(model=groq_model, messages=messages)
    answer = response.choices[0].message.content
    return answer

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("templates") / "index.html")

@app.post("/api/ask")
def answer_question(body: QuestionRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question to get started.")

    query_embedding = embedding_model.encode([question])[0]
    matches = retrieve(query_embedding)
    score = matches[0][0]
    context = "\n".join(f"- {match[1]}" for match in matches)
    try:
        answer = ask_llm(question, context)
    except APIError as error:
        raise HTTPException(
            status_code=502,
            detail="The answer service is temporarily unavailable. Please try again.",
        ) from error

    return {"answer": answer, "source": context, "score": float(score)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
