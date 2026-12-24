import sqlite3
from typing import Literal
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt

from graph.state import SupportState
from graph.tools import search_knowledge_base, get_order_details, execute_refund

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    reasoning_effort="low",
    max_retries=2,
)


class TriageSchema(BaseModel):
    intent: Literal["refund", "inquiry", "general"]
    sentiment: Literal["frustrated", "neutral", "satisfied"]
    order_id: str | None = None


class CriticSchema(BaseModel):
    is_grounded: bool
    feedback: str


def triage_node(state: SupportState):
    structured = llm.with_structured_output(TriageSchema)
    last_msg = state["messages"][-1].content
    res = structured.invoke(
        f"Extract intent, customer sentiment, and any order ID (format ORD-XXX) from: {last_msg}"
    )
    update = {"intent": res.intent, "sentiment": res.sentiment}
    if res.order_id:
        update["pending_action"] = {"order_id": res.order_id.upper(), "type": "refund"}
    return update


def supervisor_router(state: SupportState) -> Literal["rag_agent", "crm_agent", "respond"]:
    if state["intent"] == "inquiry":
        return "rag_agent"
    if state["intent"] == "refund":
        return "crm_agent"
    return "respond"


def rag_node(state: SupportState):
    query = state["messages"][-1].content
    context = search_knowledge_base.invoke(query)
    reply = llm.invoke([
        SystemMessage(content=f"Draft a concise answer strictly grounded in this policy:\n{context}"),
        *state["messages"],
    ])
    return {"retrieved_context": context, "draft_response": reply.content}


def critic_node(state: SupportState):
    structured = llm.with_structured_output(CriticSchema)
    check = structured.invoke(
        f"Context:\n{state.get('retrieved_context', '')}\n\nDraft:\n{state.get('draft_response', '')}\n\n"
        "Is the draft fully supported by the context with no invented policies?"
    )
    if check.is_grounded or state.get("revision_count", 0) >= 1:
        return {"messages": [AIMessage(content=state["draft_response"])]}
    revised = llm.invoke([
        SystemMessage(content=f"Fix this draft using feedback: {check.feedback}\nContext:\n{state.get('retrieved_context', '')}"),
        *state["messages"],
    ])
    return {
        "draft_response": revised.content,
        "revision_count": state.get("revision_count", 0) + 1,
        "messages": [AIMessage(content=revised.content)],
    }


def crm_node(state: SupportState):
    pending = state.get("pending_action") or {}
    order_id = pending.get("order_id")
    if not order_id:
        return {
            "pending_action": None,
            "messages": [AIMessage(content="Please share your Order ID (e.g., ORD-101) so I can check eligibility.")],
        }
    order = get_order_details.invoke(order_id)
    if "error" in order:
        return {"pending_action": None, "messages": [AIMessage(content=order["error"])]}

    return {
        "pending_action": {
            "type": "refund",
            "order_id": order["order_id"],
            "amount": order["amount"],
            "idempotency_key": f"refund-{order['order_id']}",
        }
    }


def resolution_node(state: SupportState):
    action = state.get("pending_action")
    if not action or "amount" not in action:
        return {}

    manager_approved = False
    if action["amount"] > 50.0:
        decision = interrupt({
            "message": f"Approve refund of ${action['amount']:.2f} for {action['order_id']}?",
            "action": action,
        })
        if decision != "approved":
            return {
                "pending_action": None,
                "messages": [AIMessage(content="Your refund request was declined by a supervisor. We can offer store credit instead.")],
            }
        manager_approved = True

    result = execute_refund.invoke({
        "order_id": action["order_id"],
        "amount": action["amount"],
        "idempotency_key": action["idempotency_key"],
        "manager_approved": manager_approved,
    })
    return {"pending_action": None, "messages": [AIMessage(content=result)]}


def respond_node(state: SupportState):
    reply = llm.invoke([
        SystemMessage(content="You are a concise, polite customer support agent."),
        *state["messages"],
    ])
    return {"messages": [reply]}


def crm_router(state: SupportState) -> Literal["resolution_agent", "__end__"]:
    return "resolution_agent" if state.get("pending_action") else END


builder = StateGraph(SupportState)
builder.add_node("triage", triage_node)
builder.add_node("rag_agent", rag_node)
builder.add_node("critic", critic_node)
builder.add_node("crm_agent", crm_node)
builder.add_node("resolution_agent", resolution_node)
builder.add_node("respond", respond_node)

builder.add_edge(START, "triage")
builder.add_conditional_edges(
    "triage",
    supervisor_router,
    {"rag_agent": "rag_agent", "crm_agent": "crm_agent", "respond": "respond"},
)
builder.add_edge("rag_agent", "critic")
builder.add_edge("critic", END)
builder.add_conditional_edges("crm_agent", crm_router, {"resolution_agent": "resolution_agent", END: END})
builder.add_edge("resolution_agent", END)
builder.add_edge("respond", END)

conn = sqlite3.connect("db/checkpoints.sqlite", check_same_thread=False)
support_graph = builder.compile(checkpointer=SqliteSaver(conn))