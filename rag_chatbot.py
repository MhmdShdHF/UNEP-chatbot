
#!/usr/bin/env python3
"""
RAG Chatbot - Query existing ChromaDB with conversational AI

This chatbot queries an existing ChromaDB vector database to answer questions.
Assuming you have already ingested documents into a .chroma_db folder.

Features:
- Query existing ChromaDB vector database
- RAG chat with citations
- "Agent" step: improves query (typos/clarity) + adds translation queries (Arabic/English)
- Continuous conversation with history
- Interactive commands (quit, clear, etc.)

Installation:
pip install chromadb openai python-dotenv

Setup:
1. Create a .env file in the same directory with:
   OPENAI_API_KEY=your_actual_api_key_here
   
2. Or set the environment variable directly:
   export OPENAI_API_KEY="your_actual_api_key_here"
"""

import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings
from openai import OpenAI

# Load environment variables
load_dotenv()

# Configuration
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
AGENT_MODEL = "gpt-4o-mini"
AGENT_TEMPERATURE = 0.0

DB_DIR = ".chroma_db"
COLLECTION = "txt_rag"
EMBED_BATCH = 64

# # Initialize OpenAI client
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is missing. Put it in .env file or set it as an environment variable.")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

@dataclass
class Turn:
    role: str
    content: str

# Conversation history storage
conversation_history = []


def embed(texts: List[str], *, progress_prefix: str = "") -> List[List[float]]:
    """Generate embeddings for a list of texts."""
    vectors: List[List[float]] = []
    total = len(texts)
    if total == 0:
        return vectors

    for i in range(0, total, EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend([d.embedding for d in resp.data])
        done = min(i + len(batch), total)
        if progress_prefix:
            print(f"{progress_prefix}Embedding {done}/{total} chunks...", flush=True)

    return vectors

def get_collection():
    """Get or create the ChromaDB collection."""
    chroma = chromadb.PersistentClient(
        path=DB_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    return chroma.get_or_create_collection(name=COLLECTION)

def agent_prepare_queries(user_query: str) -> Tuple[List[str], str]:
    """Use an agent to prepare improved retrieval queries."""
    if user_query.strip().startswith("/"):
        return [user_query], "command"

    system = (
        "You help a RAG system retrieve better context.\n"
        "Task: produce retrieval queries.\n"
        "Rules:\n"
        "- Do NOT answer the user.\n"
        "- Keep meaning the same.\n"
        "- Fix typos.\n"
        "- If the query is not English, add an English translation.\n"
        "- If the query is English but might match Arabic documents, also provide an Arabic translation.\n"
        "Output format (exactly):\n"
        "Q1: <query>\n"
        "Q2: <query>\n"
        "Q3: <query> (optional)\n"
        "NOTE: <one short sentence>"
    )

    resp = client.chat.completions.create(
        model=AGENT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_query},
        ],
        temperature=AGENT_TEMPERATURE,
    )
    text = resp.choices[0].message.content.strip()

    qs = []
    note = "n/a"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Q") and ":" in line:
            qs.append(line.split(":", 1)[1].strip())
        if line.startswith("NOTE:"):
            note = line.split(":", 1)[1].strip()

    out = [user_query]
    for q in qs:
        if q and q not in out:
            out.append(q)

    return out[:4], note

def retrieve(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """Retrieve relevant chunks for a single query."""
    col = get_collection()
    qvec = embed([query])[0]
    res = col.query(
        query_embeddings=[qvec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta.get("source"),
            "chunk_index": meta.get("chunk_index"),
            "text": doc,
            "distance": float(dist),
        })
    return hits

def retrieve_multi(queries: List[str], top_k_each: int = 6) -> List[Dict[str, Any]]:
    """Retrieve and merge results from multiple queries."""
    seen = set()
    merged: List[Dict[str, Any]] = []
    for q in queries:
        for h in retrieve(q, top_k=top_k_each):
            key = (h["source"], h["chunk_index"])
            if key in seen:
                continue
            seen.add(key)
            merged.append(h)
    merged.sort(key=lambda x: x["distance"])
    return merged

def format_context(hits: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into context for the LLM."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] source: {h['source']} (chunk {h['chunk_index']})\n{h['text']}")
    return "\n\n".join(blocks)

def get_conversation_context() -> str:
    """Get the last few turns of conversation for context."""
    global conversation_history
    if not conversation_history:
        return ""
    
    # Get last 4 turns (2 user + 2 assistant messages max)
    recent_history = conversation_history[-4:]
    context_parts = []
    
    for turn in recent_history:
        role_label = "Human" if turn["role"] == "user" else "Assistant"
        context_parts.append(f"{role_label}: {turn['content']}")
    
    return "\n".join(context_parts)

def answer_rag(question: str, top_k: int = 10) -> str:
    queries, note = agent_prepare_queries(question)
    if len(queries) > 1:
        print("\n[agent] retrieval queries:")
        for i, q in enumerate(queries, 1):
            print(f"  Q{i}: {q}")
        print(f"[agent] note: {note}")

    hits = retrieve_multi(queries, top_k_each=6)[:top_k]
    if not hits:
        return "I don't know (no matching context was retrieved)."

    context = format_context(hits)
    
    # Get conversation context
    conv_context = get_conversation_context()
    
    system = (
        "You are a helpful RAG chatbot. Use ONLY the provided context to answer.\n"
        "If the answer is not in the context, say you don't know.\n"
        "Cite sources using [1], [2], etc.\n"
        "Consider the conversation history to provide contextually relevant responses."
    )

    # Build the user message with context and conversation history
    user_message = f"Context:\n{context}\n\n"
    if conv_context:
        user_message += f"Recent conversation:\n{conv_context}\n\n"
    user_message += f"Question: {question}"

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content
    
def db_stats():
    """Print database statistics."""
    col = get_collection()
    try:
        n = col.count()
    except Exception:
        n = "unknown"
    print(f"[db] path={DB_DIR!r} collection={COLLECTION!r} items={n}")

def chat_loop():
    """Interactive chat loop with conversation history."""
    global conversation_history
    print("🤖 RAG Chatbot ready! Type 'quit', 'exit', or 'bye' to end the conversation.")
    print("📚 I can answer questions based on your ingested documents.")
    print("🔄 Type 'clear' to clear conversation history.")
    print("-" * 60)
    
    while True:
        try:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                print("\n🤖 Goodbye! Thanks for chatting!")
                break
            
            # Check for clear command
            if user_input.lower() == 'clear':
                conversation_history.clear()
                print("🧹 Conversation history cleared!")
                continue
            
            # Check for empty input
            if not user_input:
                print("❓ Please enter a question or type 'quit' to exit.")
                continue
            
            # Add user message to history
            conversation_history.append({"role": "user", "content": user_input})
            
            # Get response
            print("\n🤖 Assistant: ", end="", flush=True)
            response = answer_rag(user_input)
            print(response)
            
            # Add assistant response to history
            conversation_history.append({"role": "assistant", "content": response})
            
            # Keep conversation history manageable (last 20 messages)
            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]
                
        except KeyboardInterrupt:
            print("\n\n🤖 Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again or type 'quit' to exit.")

def start_chat():
    """Initialize and start the chat session."""
    db_stats()
    print("\n" + "="*60)
    print("🚀 Starting RAG Chatbot...")
    print("="*60)
    chat_loop()

def main():
    """Main function to handle chat and single questions."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Chatbot - Query existing ChromaDB")
    parser.add_argument("--chat", "-c", action="store_true", 
                       help="Start the interactive chat interface")
    parser.add_argument("--question", "-q", type=str, 
                       help="Ask a single question and exit")
    
    args = parser.parse_args()
    
    # If no arguments, start chat by default
    if not any([args.chat, args.question]):
        print("🤖 RAG Chatbot - Querying existing ChromaDB")
        print("=" * 50)
        db_stats()
        print("\nStarting interactive chat...")
        print("Use --question 'text' for single questions or --chat for interactive mode")
        print("\nExamples:")
        print("  python rag_chatbot.py --chat")
        print('  python rag_chatbot.py --question "What is climate change?"')
        print("\n" + "=" * 50)
        start_chat()
        return
    
    # Handle single question
    if args.question:
        print(f"❓ Question: {args.question}")
        print("=" * 50)
        db_stats()
        response = answer_rag(args.question)
        print(f"\n🤖 Answer: {response}")
        return
    
    # Handle chat interface
    if args.chat:
        start_chat()


if __name__ == "__main__":
    main()
