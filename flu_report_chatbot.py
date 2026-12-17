"""
Flu Report Chatbot - a small RAG (retrieval-augmented generation) app.

What it does:
  1. Reads your flu project report (PDF or .txt).
  2. Splits it into small chunks.
  3. Stores the chunks in a Chroma vector database (Chroma turns each
     chunk into an embedding automatically).
  4. When you ask a question, finds the most relevant chunks.
  5. Sends those chunks + your question to Gemini, which answers using
     only that text and says which chunks it used.

How to run (in a terminal):
  pip install chromadb pypdf google-genai
  set GEMINI_API_KEY=your-key-here           (Windows Command Prompt)
  $env:GEMINI_API_KEY="your-key-here"        (Windows PowerShell)
  python flu_report_chatbot.py "Data 275P Final Report.pdf"

Free key: https://aistudio.google.com/app/apikey (no credit card needed)
"""

import os
import sys

from google import genai
import chromadb
from pypdf import PdfReader

CHUNK_WORDS = 150      # how many words go in each chunk
OVERLAP_WORDS = 30     # words shared between neighboring chunks, so ideas aren't cut in half
TOP_K = 4              # how many chunks to retrieve for each question
MODEL = "gemini-3.5-flash-lite"   # Google retired gemini-2.5-flash for new users


# ---------- Step 1: read the report ----------
def load_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            pages.append((i, page.extract_text() or ""))
        return pages
    with open(path, encoding="utf-8") as f:
        return [(1, f.read())]


# ---------- Step 2: split it into chunks ----------
def make_chunks(pages):
    chunks = []
    for page_num, text in pages:
        words = text.split()
        step = CHUNK_WORDS - OVERLAP_WORDS
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if piece.strip():
                chunks.append({"text": piece, "page": page_num})
    return chunks


# ---------- Step 3: store the chunks in Chroma ----------
def build_database(chunks):
    client = chromadb.Client()  # in memory; rebuilt each time you run the script
    collection = client.create_collection("flu_report")
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection


# ---------- Step 4: find the most relevant chunks ----------
def retrieve(collection, question):
    results = collection.query(query_texts=[question], n_results=TOP_K)
    found = []
    for chunk_id, text, meta in zip(results["ids"][0],
                                    results["documents"][0],
                                    results["metadatas"][0]):
        found.append({"id": chunk_id, "text": text, "page": meta["page"]})
    return found


# ---------- Step 5: ask Gemini, using only those chunks ----------
def answer(client, question, chunks):
    context = "\n\n".join(
        f"[{c['id']}, page {c['page']}]\n{c['text']}" for c in chunks
    )
    prompt = (
        "Answer the question using ONLY the report excerpts below. "
        "If the excerpts don't contain the answer, say you don't know. "
        "After your answer, list the chunk ids you used.\n\n"
        f"Report excerpts:\n{context}\n\nQuestion: {question}"
    )
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text


def main():
    if len(sys.argv) < 2:
        print("Usage: python flu_report_chatbot.py <report.pdf or report.txt>")
        sys.exit(1)
    if not os.environ.get("GEMINI_API_KEY"):
        print("Please set the GEMINI_API_KEY environment variable first.")
        sys.exit(1)

    pages = load_text(sys.argv[1])
    chunks = make_chunks(pages)
    print(f"Loaded {len(pages)} page(s), split into {len(chunks)} chunks.")
    collection = build_database(chunks)
    llm = genai.Client()  # reads GEMINI_API_KEY

    print("Ask a question about the report (or type 'quit').")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", ""):
            break
        found = retrieve(collection, question)
        print("\n(Retrieved: " + ", ".join(f"{c['id']} p.{c['page']}" for c in found) + ")")
        print("\nBot:", answer(llm, question, found))


if __name__ == "__main__":
    main()
