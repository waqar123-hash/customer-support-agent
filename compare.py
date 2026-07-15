"""
compare.py
----------
Learning Task #14: Compare the AI Agent's performance against:
  1. A basic Chatbot (just the LLM, no tools, no memory)
  2. A RAG system (LLM + retrieval over faq.txt only, no other tools, no reasoning loop)

This shows WHY an agent is more capable than a plain chatbot or a plain RAG
pipeline for tasks that need live data (orders), math, or multi-step planning.
"""

import json
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from agent import run_agent

llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest", temperature=0)

FAQ_TEXT = (Path(__file__).parent / "data" / "faq.txt").read_text()

QUESTIONS = [
    "What is your return policy?",
    "What's the status of order ORD1002?",
    "My order ORD1002 costs how much, and what would a 15% refund be?",
]


def basic_chatbot(question: str) -> str:
    """No tools, no memory, no retrieval — just the raw LLM guessing."""
    resp = llm.invoke(f"You are a customer support bot. Answer: {question}")
    return resp.content


def rag_system(question: str) -> str:
    """LLM + retrieval over the FAQ file only (no order DB, no calculator)."""
    resp = llm.invoke(
        f"Using ONLY this knowledge base, answer the question. "
        f"If the answer isn't in the knowledge base, say you don't know.\n\n"
        f"KNOWLEDGE BASE:\n{FAQ_TEXT}\n\nQUESTION: {question}"
    )
    return resp.content


def agent_system(question: str) -> str:
    return run_agent(question, session_id="compare").answer


def main():
    comparison = []
    for q in QUESTIONS:
        print(f"\n{'='*70}\nQUESTION: {q}")
        row = {"question": q}

        row["basic_chatbot"] = basic_chatbot(q)
        print(f"\n[Basic Chatbot]\n{row['basic_chatbot']}")

        row["rag_system"] = rag_system(q)
        print(f"\n[RAG System]\n{row['rag_system']}")

        row["ai_agent"] = agent_system(q)
        print(f"\n[AI Agent]\n{row['ai_agent']}")

        comparison.append(row)

    with open("comparison_results.json", "w") as f:
        json.dump(comparison, f, indent=2)
    print("\n\nSaved comparison to comparison_results.json")
    print(
        "\nEXPECTED TAKEAWAY:\n"
        "- Basic Chatbot: will HALLUCINATE order status/refund numbers (no real data access).\n"
        "- RAG System: correctly answers policy questions (in the FAQ) but FAILS on order status "
        "and math (not in its knowledge base, no calculator).\n"
        "- AI Agent: correctly answers all three because it can call order_lookup, faq_search, "
        "and calculator as needed."
    )


if __name__ == "__main__":
    main()
