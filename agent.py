"""
agent.py
--------
Main Customer Support AI Agent, built with LangChain (v1.x `create_agent` API).

Maps to the learning tasks:
  #3  Role / Goal / Instructions / Constraints -> SYSTEM_PROMPT below
  #4  System Prompt + Agent Instructions       -> SYSTEM_PROMPT below
  #6  Memory for multi-turn conversations      -> InMemorySaver checkpointer + thread_id
  #7  ReAct (Reason -> Act -> Observe)         -> create_agent's built-in tool-calling loop
                                                   (debug=True prints each step)
  #8  Task Planning for multi-step problems    -> instructed in SYSTEM_PROMPT + demonstrated in tests
  #9  Tool Calling / Function Calling          -> create_agent(tools=[...])
  #10 Structured Output (Pydantic)             -> response_format=SupportResponse
  #11 Error Handling                           -> try/except wrapping every tool + the main run()
  #12 Logging                                  -> logging module, writes to agent.log
"""

import logging
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from tools import ALL_TOOLS
from schemas import SupportResponse

load_dotenv()

# ---------------------------------------------------------------------------
# Learning Task #12: Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler("agent.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("support_agent")


# ---------------------------------------------------------------------------
# Learning Task #3 & #4: Role, Goal, Instructions, Constraints -> System Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are "Nova", a Customer Support AI Agent for an online electronics store.

ROLE: You are a friendly, professional customer support representative.

GOAL: Resolve customer questions about orders, refunds, shipping, and general
policies as accurately and quickly as possible using the tools available to you.

INSTRUCTIONS:
- Always reason step by step before acting (Reason -> Act -> Observe).
- If a question requires multiple pieces of information (e.g. "when will my
  order arrive AND what's your return policy"), break it into sub-tasks and
  use a tool for each one before giving a final combined answer.
- Prefer order_lookup for anything about a specific order ID.
- Prefer faq_search for policy questions (returns, refunds, shipping, warranty).
- Use calculator for any math (refund amounts, discounts, totals).
- Only use web_search if the other tools cannot answer the question.
- Always double check an order ID exists before stating its status.

CONSTRAINTS:
- Never invent an order status, delivery date, or policy that a tool did not return.
- Never promise refunds or compensation yourself — only report what tools say.
- If a customer is angry, abusive, or the issue involves a refund dispute
  above $50, flag it for human escalation instead of resolving it yourself.
- Keep answers concise and polite. No more than 4-5 sentences.

Once you have all the information you need, ALSO fill in the structured
SupportResponse fields (intent, resolved, order_id, escalate_to_human, confidence)
based on the conversation.
"""

# Learning Task #6: Memory — InMemorySaver checkpoints conversation state per thread_id
checkpointer = InMemorySaver()

# Learning Task #9 + #10: Tool Calling + Structured Output, all in one agent object
# Using Google's Gemini (free tier, no credit card needed) instead of a paid API.
agent_executor = create_agent(
    model="google_genai:gemini-flash-lite-latest",
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
    response_format=SupportResponse,   # forces validated Pydantic output (Task #10)
    checkpointer=checkpointer,         # multi-turn memory (Task #6)
)


def run_agent(user_input: str, session_id: str = "default") -> SupportResponse:
    """
    Runs one turn of the agent and returns a validated SupportResponse object.
    Wrapped in try/except for Learning Task #11 (error handling / fallback).
    """
    try:
        logger.info(f"[SESSION {session_id}] User input: {user_input}")

        result = agent_executor.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"configurable": {"thread_id": session_id}},
        )

        structured: SupportResponse = result["structured_response"]
        logger.info(f"[SESSION {session_id}] Structured output: {structured.model_dump()}")
        return structured

    except Exception as e:
        logger.error(f"[SESSION {session_id}] Agent failed: {e}")
        # Fallback response so the app never crashes on the user
        return SupportResponse(
            answer="Sorry, something went wrong on our end. A human agent will follow up with you shortly.",
            intent="escalation",
            resolved=False,
            order_id=None,
            escalate_to_human=True,
            confidence=0.0,
        )


if __name__ == "__main__":
    print("Nova Customer Support Agent (type 'exit' to quit)\n")
    if not os.environ.get("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY is not set. Add it to a .env file first.\n")

    session_id = "cli-session"
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ("exit", "quit"):
            break
        response = run_agent(user_input, session_id=session_id)
        print(f"\nNova: {response.answer}")
        print(f"[intent={response.intent} | resolved={response.resolved} | "
              f"escalate={response.escalate_to_human} | confidence={response.confidence}]\n")
