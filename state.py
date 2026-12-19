"""
state.py
--------
Defines the SHARED STATE of the LangGraph workflow.

Every node in the graph receives this state, does its work, and returns a
dictionary with only the keys it wants to update. LangGraph merges those
updates into the state and passes it to the next node.
"""

from typing import Any, Dict, TypedDict


class EmailState(TypedDict, total=False):
    # What the user typed (purpose for drafting / email text for summary or classify)
    user_input: str

    # Optional hint from the UI page ("draft", "summarize" or "classify").
    # If empty (Smart Assistant page), the Intent Detection node asks the LLM.
    task_hint: str

    # The intent decided by the Intent Detection node
    intent: str

    # Extra form fields from the UI (recipient, tone, subject, ...)
    email_content: Dict[str, str]

    # The final structured result produced by one of the task nodes
    result: Dict[str, Any]

    # A friendly error message if anything went wrong
    error: str
