"""
nodes.py
--------
Contains every NODE of the LangGraph workflow plus small helper functions.

A node is just a Python function:  state in  ->  dictionary of updates out.
Nodes never crash the app: if something fails they return {"error": "..."}
and the graph routes straight to the Output node.
"""

import json
import os
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import prompts
from state import EmailState

VALID_INTENTS = ("draft", "summarize", "classify")
CATEGORIES = [
    "Academic",
    "Work / Internship",
    "Personal",
    "Meeting / Event",
    "Urgent",
    "Promotional",
    "Other",
]
PRIORITIES = ["High", "Medium", "Low"]


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
class MissingApiKeyError(Exception):
    """Raised when GOOGLE_API_KEY is missing from the .env file."""


def get_llm(temperature: float) -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model (through LangChain) using the key from .env."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise MissingApiKeyError(
            "Gemini API key not found. Open the .env file and set GOOGLE_API_KEY."
        )
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


def message_text(content: Any) -> str:
    """Gemini may return a plain string or a list of content blocks. Return text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def ask_llm(system_prompt: str, user_message: str, temperature: float = 0.3) -> str:
    """Send one system + user message to Gemini and return the text reply."""
    llm = get_llm(temperature)
    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
    )
    return message_text(response.content).strip()


def parse_json(text: str) -> Dict[str, Any]:
    """Turn the model's reply into a dict, even if it added ```json fences."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError("The AI response was not in the expected format. Please try again.")


def as_list(value: Any) -> List[str]:
    """Make sure a value is a clean list of non-empty strings."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def friendly_error(exc: Exception) -> str:
    """Convert technical exceptions into messages a beginner can understand."""
    if isinstance(exc, MissingApiKeyError):
        return str(exc)
    message = str(exc)
    lowered = message.lower()
    if (
        "api key" in lowered
        or "api_key_invalid" in lowered
        or "permission_denied" in lowered
        or "unauthenticated" in lowered
    ):
        return "Invalid Gemini API key. Please check GOOGLE_API_KEY in your .env file."
    if "429" in message or "quota" in lowered or "resource_exhausted" in lowered:
        return "Gemini rate limit or quota reached. Please wait a minute and try again."
    if "not found" in lowered and "model" in lowered:
        return "The Gemini model name is not valid. Check GEMINI_MODEL in your .env file."
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return message or "The AI response could not be understood. Please try again."
    if "connect" in lowered or "timeout" in lowered or "network" in lowered:
        return "Network problem while contacting Gemini. Check your internet connection."
    return f"Something went wrong: {message}"


# ----------------------------------------------------------------------------
# Node 1: Input
# ----------------------------------------------------------------------------
def input_node(state: EmailState) -> Dict[str, Any]:
    """Accept the user's request and make sure it is not empty."""
    user_input = (state.get("user_input") or "").strip()
    if not user_input:
        return {"error": "Please enter some text before running the assistant."}
    return {"user_input": user_input}


# ----------------------------------------------------------------------------
# Node 2: Intent detection
# ----------------------------------------------------------------------------
def intent_detection_node(state: EmailState) -> Dict[str, Any]:
    """Decide whether to draft, summarize or classify.

    If the UI page already knows the task (task_hint) we trust it.
    Otherwise (Smart Assistant page) we ask Gemini to detect the intent.
    """
    hint = (state.get("task_hint") or "").strip().lower()
    if hint in VALID_INTENTS:
        return {"intent": hint}

    try:
        raw = ask_llm(prompts.INTENT_SYSTEM, state["user_input"], temperature=0.0).lower()
    except Exception as exc:  # noqa: BLE001 - we want to show any failure nicely
        return {"error": friendly_error(exc)}

    for intent in VALID_INTENTS:
        if intent in raw:
            return {"intent": intent}
    return {"error": "I could not tell if you want to draft, summarize or classify an email."}


# ----------------------------------------------------------------------------
# Routing functions used by conditional edges
# ----------------------------------------------------------------------------
def route_after_input(state: EmailState) -> str:
    """If the input was invalid skip straight to the output node."""
    return "output" if state.get("error") else "intent"


def route_by_intent(state: EmailState) -> str:
    """Send the request to the correct task node based on the detected intent."""
    if state.get("error"):
        return "output"
    return state.get("intent", "output")


# ----------------------------------------------------------------------------
# Node 3: Draft email
# ----------------------------------------------------------------------------
def draft_email_node(state: EmailState) -> Dict[str, Any]:
    """Write a complete email (subject + body)."""
    fields = state.get("email_content") or {}
    purpose = fields.get("purpose") or state["user_input"]

    user_message = (
        "Write an email with these details:\n"
        f"- Email type: {fields.get('email_type') or 'General'}\n"
        f"- Tone: {fields.get('tone') or 'Professional'}\n"
        f"- Recipient: {fields.get('recipient') or 'Not specified'}\n"
        f"- Subject: {fields.get('subject') or 'Not specified (please write one)'}\n"
        f"- Purpose / instructions: {purpose}\n"
        f"- Extra details: {fields.get('details') or 'None'}"
    )
    try:
        data = parse_json(ask_llm(prompts.DRAFT_SYSTEM, user_message, temperature=0.7))
        subject = str(data.get("subject", "")).strip()
        body = str(data.get("body", "")).strip()
        if not body:
            raise ValueError("The AI did not return an email body. Please try again.")
        return {"result": {"subject": subject, "body": body}}
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


# ----------------------------------------------------------------------------
# Node 4: Summarization
# ----------------------------------------------------------------------------
def summarization_node(state: EmailState) -> Dict[str, Any]:
    """Summarize a long email: purpose, bullets, dates and action items."""
    fields = state.get("email_content") or {}
    email_text = fields.get("email_text") or state["user_input"]
    try:
        data = parse_json(
            ask_llm(prompts.SUMMARIZE_SYSTEM, f"Email:\n{email_text}", temperature=0.2)
        )
        return {
            "result": {
                "purpose": str(data.get("purpose", "")).strip(),
                "one_line_summary": str(data.get("one_line_summary", "")).strip(),
                "key_points": as_list(data.get("key_points")),
                "important_dates": as_list(data.get("important_dates")),
                "action_items": as_list(data.get("action_items")),
            }
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


# ----------------------------------------------------------------------------
# Node 5: Classification
# ----------------------------------------------------------------------------
def classification_node(state: EmailState) -> Dict[str, Any]:
    """Predict the email category and priority with a short explanation."""
    fields = state.get("email_content") or {}
    subject = fields.get("subject") or "Not provided"
    body = fields.get("email_body") or state["user_input"]
    try:
        data = parse_json(
            ask_llm(
                prompts.CLASSIFY_SYSTEM,
                f"Subject: {subject}\n\nBody:\n{body}",
                temperature=0.1,
            )
        )
        # Make sure the values are exactly from our allowed lists.
        category = next(
            (c for c in CATEGORIES if c.lower() == str(data.get("category", "")).strip().lower()),
            "Other",
        )
        priority = next(
            (p for p in PRIORITIES if p.lower() == str(data.get("priority", "")).strip().lower()),
            "Medium",
        )
        return {
            "result": {
                "category": category,
                "priority": priority,
                "explanation": str(data.get("explanation", "")).strip(),
            }
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": friendly_error(exc)}


# ----------------------------------------------------------------------------
# Node 6: Output
# ----------------------------------------------------------------------------
def output_node(state: EmailState) -> Dict[str, Any]:
    """Final node: package the result (or leave it empty when there is an error)."""
    if state.get("error"):
        return {"result": {}}
    result = dict(state.get("result") or {})
    result["intent"] = state.get("intent", "")
    return {"result": result}
