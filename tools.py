"""
tools.py
--------
All external tools the agent can call (Learning Task #5).
We implement 4 tools so we comfortably clear the "at least 3" requirement:

  1. order_lookup       -> Database tool (reads data/orders.json, acts like a SQL/NoSQL lookup)
  2. faq_search         -> File Reader tool (reads data/faq.txt, a knowledge base)
  3. calculator          -> Python REPL / Calculator tool (safe math evaluation, e.g. refund %)
  4. web_search          -> Web Search tool (DuckDuckGo, no API key needed)

Each tool has try/except error handling (Learning Task #11) and
logs its own execution (Learning Task #12).
"""

import json
import logging
import re
from pathlib import Path

from langchain.tools import tool

logger = logging.getLogger("support_agent.tools")

DATA_DIR = Path(__file__).parent / "data"


@tool
def order_lookup(order_id: str) -> str:
    """Look up an order's status, item, delivery date and amount by order ID.
    Input should be an order ID like 'ORD1001'. Use this whenever the customer
    asks about order status, delivery date, or tracking."""
    logger.info(f"[TOOL CALL] order_lookup(order_id={order_id!r})")
    try:
        order_id = order_id.strip().upper()
        with open(DATA_DIR / "orders.json", "r") as f:
            orders = json.load(f)

        if order_id not in orders:
            logger.warning(f"order_lookup: order {order_id} not found")
            return f"No order found with ID {order_id}. Please double check the order ID."

        order = orders[order_id]
        result = (
            f"Order {order_id}: item='{order['item']}', status='{order['status']}', "
            f"expected_delivery='{order['expected_delivery']}', amount=${order['amount']}"
        )
        logger.info(f"order_lookup result: {result}")
        return result

    except FileNotFoundError:
        logger.error("order_lookup: orders.json not found")
        return "Error: order database is currently unavailable. Please try again later."
    except json.JSONDecodeError:
        logger.error("order_lookup: orders.json is corrupted")
        return "Error: order database returned invalid data."
    except Exception as e:
        logger.error(f"order_lookup: unexpected error {e}")
        return f"Error while looking up order: {e}"


@tool
def faq_search(query: str) -> str:
    """Search the company FAQ knowledge base for policy questions such as
    returns, refunds, shipping times, cancellations, warranty, or payment methods.
    Input should be a short keyword or question."""
    logger.info(f"[TOOL CALL] faq_search(query={query!r})")
    try:
        with open(DATA_DIR / "faq.txt", "r") as f:
            content = f.read()

        entries = [e.strip() for e in content.split("\n\n") if e.strip()]
        query_words = set(re.findall(r"\w+", query.lower()))

        best_entry, best_score = None, 0
        for entry in entries:
            entry_words = set(re.findall(r"\w+", entry.lower()))
            score = len(query_words & entry_words)
            if score > best_score:
                best_entry, best_score = entry, score

        if best_entry is None or best_score == 0:
            logger.warning(f"faq_search: no match for {query!r}")
            return "No matching FAQ entry found. This may need a human agent."

        logger.info(f"faq_search: matched entry with score {best_score}")
        return best_entry

    except FileNotFoundError:
        logger.error("faq_search: faq.txt not found")
        return "Error: FAQ knowledge base is currently unavailable."
    except Exception as e:
        logger.error(f"faq_search: unexpected error {e}")
        return f"Error while searching FAQ: {e}"


@tool
def calculator(expression: str) -> str:
    """Evaluate a simple math expression. Useful for refund percentages,
    discounts, or totals, e.g. '89.50 * 0.15' for a 15% refund."""
    logger.info(f"[TOOL CALL] calculator(expression={expression!r})")
    try:
        if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s%]+", expression):
            logger.warning(f"calculator: rejected unsafe expression {expression!r}")
            return "Error: expression contains invalid characters."
        # Support a trailing % as divide-by-100 convenience
        safe_expr = expression.replace("%", "/100")
        result = eval(safe_expr, {"__builtins__": {}}, {})
        logger.info(f"calculator result: {result}")
        return str(result)
    except ZeroDivisionError:
        logger.error("calculator: division by zero")
        return "Error: division by zero."
    except Exception as e:
        logger.error(f"calculator: unexpected error {e}")
        return f"Error evaluating expression: {e}"


@tool
def web_search(query: str) -> str:
    """Search the public web for information not in the FAQ or order database,
    e.g. general product info or shipping carrier delays. Use only if the
    other tools cannot answer the question."""
    logger.info(f"[TOOL CALL] web_search(query={query!r})")
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            logger.warning(f"web_search: no results for {query!r}")
            return "No web results found."
        summary = "\n".join(f"- {r['title']}: {r['body'][:150]}" for r in results)
        logger.info("web_search: results returned")
        return summary
    except Exception as e:
        logger.error(f"web_search: unexpected error {e}")
        return f"Error: web search unavailable right now ({e}). Rely on FAQ/order tools instead."


ALL_TOOLS = [order_lookup, faq_search, calculator, web_search]
