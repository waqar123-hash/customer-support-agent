"""
schemas.py
----------
Pydantic models that define the STRUCTURED OUTPUT the agent must
produce at the end of every turn (Learning Task #10).

Why structured output matters:
Instead of the agent replying with free-form text only, we force it
to also return a machine-readable object. This makes it possible to
plug the agent into a real app (website, mobile app, ticketing system)
where the front-end needs predictable fields, not just a paragraph.
"""

from pydantic import BaseModel, Field
from typing import Optional, Literal


class SupportResponse(BaseModel):
    """Final structured answer returned to the customer/UI layer."""

    answer: str = Field(..., description="The natural language reply shown to the customer")
    intent: Literal[
        "order_status", "faq", "refund_policy", "complaint", "general", "escalation"
    ] = Field(..., description="Classified intent of the customer's message")
    resolved: bool = Field(..., description="Whether the query was fully resolved by the agent")
    order_id: Optional[str] = Field(None, description="Order ID mentioned/looked up, if any")
    escalate_to_human: bool = Field(
        False, description="True if this query needs a human agent (e.g. refund disputes, abuse, complex complaints)"
    )
    confidence: float = Field(..., ge=0, le=1, description="Agent's confidence in the answer (0-1)")
