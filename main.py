import json
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph.workflow import support_graph

app = FastAPI(title="Agentic Customer Support API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    thread_id: str
    customer_id: str = "CUST-001"
    message: str


class ApprovalRequest(BaseModel):
    thread_id: str
    decision: str  # "approved" or "rejected"


@app.get("/")
async def root():
    return {"status": "ok", "docs": "/docs"}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}

    def event_generator():
        inputs = {
            "messages": [HumanMessage(content=req.message)],
            "customer_id": req.customer_id,
            "revision_count": 0,
        }
        for event in support_graph.stream(inputs, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                payload = {"node": node_name, "type": "node_update"}
                if node_name == "__interrupt__":
                    payload = {"type": "interrupt", "data": node_output[0].value}
                elif isinstance(node_output, dict) and "messages" in node_output:
                    last_msg = node_output["messages"][-1]
                    payload["message"] = last_msg.content
                yield f"data: {json.dumps(payload)}\n\n"
        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/approve")
async def approve_action(req: ApprovalRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    snapshot = support_graph.get_state(config)
    has_interrupt = any(t.interrupts for t in snapshot.tasks)

    if not has_interrupt:
        raise HTTPException(
            status_code=400,
            detail=f"No pending approval found for thread '{req.thread_id}'.",
        )

    result = support_graph.invoke(Command(resume=req.decision), config=config)
    final_msg = result["messages"][-1].content if result.get("messages") else "Done."
    return {"status": req.decision, "message": final_msg}


@app.get("/state/{thread_id}")
async def get_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = support_graph.get_state(config)
    interrupts = [t.interrupts[0].value for t in snapshot.tasks if t.interrupts]
    return {
        "sentiment": snapshot.values.get("sentiment"),
        "intent": snapshot.values.get("intent"),
        "pending_interrupts": interrupts,
        "messages": [
            {"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in snapshot.values.get("messages", [])
        ],
    }