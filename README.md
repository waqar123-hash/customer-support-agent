# Nova — AI Customer Support Agent

An AI agent built with **LangChain** that handles customer support queries
(order status, refunds, shipping policy) using tools, memory, reasoning, and
structured output.

## Features -> Task Mapping

| # | Learning Task | Where it lives |
|---|----------------|-----------------|
| 1 | Framework | LangChain |
| 2 | Use case | Customer Support Agent |
| 3-4 | Role/Goal/Instructions/Constraints + System Prompt | `agent.py` -> `SYSTEM_PROMPT` |
| 5 | 3+ external tools | `tools.py` -> `order_lookup` (DB), `faq_search` (File Reader), `calculator` (Python REPL), `web_search` (Web) |
| 6 | Memory | `agent.py` -> `RunnableWithMessageHistory` |
| 7 | ReAct (Reason→Act→Observe) | `agent.py` -> `AgentExecutor(verbose=True)` prints the trace |
| 8 | Task Planning | Instructed in `SYSTEM_PROMPT`; demonstrated by multi-tool test cases |
| 9 | Tool/Function Calling | `agent.py` -> `create_tool_calling_agent` |
| 10 | Structured Output | `schemas.py` -> `SupportResponse` (Pydantic), applied in `run_agent()` |
| 11 | Error Handling | try/except in every tool (`tools.py`) + `run_agent()` fallback |
| 12 | Logging | `logging` module -> writes to `agent.log` |
| 13 | Testing | `test_agent.py` -> 8 scenarios incl. edge cases |
| 14 | Comparison | `compare.py` -> Agent vs Basic Chatbot vs RAG |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# then edit .env and add your real GOOGLE_API_KEY
```

### Getting a free Google Gemini API key (no credit card needed)
1. Go to https://aistudio.google.com/apikey
2. Sign in with a Google account
3. Click "Create API Key"
4. Copy the key and paste it into `.env` as `GOOGLE_API_KEY=...`

The free tier gives generous daily limits (1000+ requests/day on Gemini 2.5
Flash) — more than enough for building, testing, and demoing this agent.

## Run the agent (interactive chat)

```bash
python agent.py
```

Example:
```
You: What's the status of order ORD1001?
Nova: Your order ORD1001 (Wireless Headphones) has shipped and is expected 
to arrive on 2026-07-18.
[intent=order_status | resolved=True | escalate=False | confidence=0.95]
```

## Run the web chat UI (Streamlit)

For a real browser-based chat window instead of the terminal:
```bash
streamlit run streamlit_app.py
```
This opens a browser tab with a proper chat interface — type messages,
see Nova's replies, and view resolved/escalated status for each answer.
Great for demos.

## Run the test suite

```bash
python test_agent.py
```
Runs 8 scenarios (normal + edge cases) and saves results to `test_results.json`.

## Run the comparison (Agent vs Chatbot vs RAG)

```bash
python compare.py
```
Saves results to `comparison_results.json`. This demonstrates that a plain
chatbot hallucinates order data, a RAG system can answer policy questions
but not live order/math questions, while the agent handles all of them
correctly by calling the right tool.

## Project Structure

```
customer-support-agent/
├── agent.py              # Main agent: LLM, prompt, tools, memory, structured output
├── streamlit_app.py        # Web chat UI (Streamlit)
├── tools.py               # 4 custom tools with error handling + logging
├── schemas.py              # Pydantic model for structured output
├── test_agent.py           # Test cases (normal + edge cases)
├── compare.py               # Agent vs Chatbot vs RAG comparison
├── data/
│   ├── orders.json         # Mock order "database"
│   └── faq.txt              # Company FAQ knowledge base
├── requirements.txt
├── .env.example
└── README.md
```

## Demo Video Checklist (5-10 min)

1. Show the code structure briefly (1 min)
2. Run `python agent.py`, ask an order status question — point out the
   verbose ReAct trace in the terminal (Reason → Act → Observe) (2 min)
3. Ask a multi-step question (order cost + refund %) to show task planning
   and multiple tool calls in one turn (2 min)
4. Ask something that triggers escalation (angry customer / big refund) (1 min)
5. Run `python compare.py` to show the agent beating the basic chatbot
   and RAG system on live-data questions (2 min)
6. Show `agent.log` and `test_results.json` as evidence of logging/testing (1 min)

## Notes

- Requires a free Google Gemini API key (get one at aistudio.google.com/apikey,
  no credit card required).
- `duckduckgo-search` is used for the web_search tool and needs internet access;
  if it's unavailable the tool fails gracefully and the agent falls back to
  its other tools.
