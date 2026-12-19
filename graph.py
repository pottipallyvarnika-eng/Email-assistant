"""
graph.py
--------
Builds the LangGraph StateGraph and connects all the nodes.

Flow:
    START -> input -> (conditional) -> intent -> (conditional) -> draft | summarize | classify -> output -> END
                          |                          |
                          +---- on error ----------> output
"""

from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from nodes import (
    classification_node,
    draft_email_node,
    input_node,
    intent_detection_node,
    output_node,
    route_after_input,
    route_by_intent,
    summarization_node,
)
from state import EmailState


def build_graph():
    """Create and compile the email assistant workflow."""
    workflow = StateGraph(EmailState)

    # 1. Register the nodes
    workflow.add_node("input", input_node)
    workflow.add_node("intent", intent_detection_node)
    workflow.add_node("draft", draft_email_node)
    workflow.add_node("summarize", summarization_node)
    workflow.add_node("classify", classification_node)
    workflow.add_node("output", output_node)

    # 2. Connect them
    workflow.add_edge(START, "input")

    # Conditional edge: skip to output when the input is empty
    workflow.add_conditional_edges(
        "input",
        route_after_input,
        {"intent": "intent", "output": "output"},
    )

    # Conditional edge: route to the correct task node using the detected intent
    workflow.add_conditional_edges(
        "intent",
        route_by_intent,
        {
            "draft": "draft",
            "summarize": "summarize",
            "classify": "classify",
            "output": "output",
        },
    )

    # All task nodes finish at the output node
    workflow.add_edge("draft", "output")
    workflow.add_edge("summarize", "output")
    workflow.add_edge("classify", "output")
    workflow.add_edge("output", END)

    return workflow.compile()


def run_workflow(
    user_input: str,
    task_hint: str = "",
    email_content: Optional[Dict[str, str]] = None,
    graph=None,
) -> Dict[str, Any]:
    """Run the graph once and return the final state."""
    graph = graph or build_graph()
    initial_state: EmailState = {
        "user_input": user_input,
        "task_hint": task_hint,
        "email_content": email_content or {},
    }
    return graph.invoke(initial_state)
