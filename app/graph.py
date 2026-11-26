from datetime import date
from typing import Callable

from langgraph.graph import END, START, StateGraph

from app.compose import clarification_message, format_tool_results, synthesize
from app.config import MAX_HISTORY
from app.memory import (
    contextualize,
    route_with_memory,
    update_context,
)
from app.rag.pipeline import RagError, RagResult
from app.router import CATEGORY_MISSING, classify_with_llm
from app.state import AgentState
from app.tools.registry import call_tool


def _remember(state: AgentState, answer: str, context: dict) -> dict:
    history = (state.get("history") or []) + [
        {"role": "user", "content": state["question"]},
        {"role": "assistant", "content": answer},
    ]
    return {"history": history[-MAX_HISTORY:], "context": context}


def build_graph(
    rag_fn: Callable[[str], RagResult],
    llm=None,
    checkpointer=None,
):

    def route_node(state: AgentState) -> dict:
        today = state.get("today")
        decision, effective, note = route_with_memory(
            state["question"],
            state.get("pending"),
            state.get("context") or {},
            date.fromisoformat(today) if today else date.today(),
            llm,
        )

        rag_question = effective
        if decision.intent in ("rag", "both"):
            rag_question = contextualize(
                effective, state.get("history") or [], llm
            )

        return {
            "intent": decision.intent,
            "tools": decision.tools,
            "args": decision.args,
            "missing": decision.missing,
            "category": decision.category,
            "effective_question": effective,
            "rag_question": rag_question,
            "note": note,
            "tool_results": {},
            "rag": None,
            "error": None,
        }

    def clarify_node(state: AgentState) -> dict:
        answer = clarification_message(state["missing"])
        pending = (
            None
            if state["missing"] == ["question"]
            else {
                "question": state["effective_question"],
                "missing": state["missing"],
            }
        )
        return {
            "answer": answer,
            "source": "clarification",
            "sources": [],
            "is_simulated": False,
            "pending": pending,
            **_remember(state, answer, state.get("context") or {}),
        }

    def tools_node(state: AgentState) -> dict:
        return {
            "tool_results": {
                name: call_tool(name, state["args"]) for name in state["tools"]
            }
        }

    def rag_node(state: AgentState) -> dict:
        try:
            result = rag_fn(state.get("rag_question") or state["question"])
        except RagError as exc:
            return {"rag": None, "error": str(exc)}

        return {
            "rag": {
                "status": result.answer.status,
                "answer": result.answer.answer,
                "sources": result.sources,
                "is_simulated": result.is_simulated,
            },
            "error": None,
        }

    def rescue_node(state: AgentState) -> dict:
        category = classify_with_llm(state["question"], llm)
        missing = CATEGORY_MISSING.get(category)
        if missing:
            return {"intent": "clarify", "missing": missing, "category": category}
        return {"category": category}

    def after_rag(state: AgentState) -> str:
        rag = state.get("rag")
        needs_rescue = (
            llm is not None
            and state["intent"] == "rag"
            and rag is not None
            and rag["status"] == "unavailable"
            and state.get("category") is None  
        )
        return "rescue" if needs_rescue else "compose"

    def compose_node(state: AgentState) -> dict:
        intent = state["intent"]
        results = state.get("tool_results") or {}
        rag = state.get("rag")
        error = state.get("error")

        used = list(results)
        if intent in ("rag", "both"):
            used.append("rag")

        tool_text = format_tool_results(results) if results else ""

        if intent == "rag":
            answer = rag["answer"] if rag else f"Désolé, {error}"
        elif intent == "tools":
            answer = tool_text
        elif rag is None:  
            answer = (
                f"{tool_text}\n\n"
                f"La documentation n'a pas pu être consultée : {error}"
            )
        elif rag["status"] != "answer":  
            answer = f"{tool_text}\n\nDocumentation : {rag['answer']}"
        else:  
            answer = synthesize(
                state["question"], tool_text, rag["answer"], llm
            )

        if state.get("note"):
            answer = f"{state['note']}\n\n{answer}"

        context = update_context(state.get("context"), state.get("args") or {}, results)

        return {
            "answer": answer,
            "source": "+".join(used),
            "sources": rag["sources"] if rag else [],
            "is_simulated": bool(results) or bool(rag and rag["is_simulated"]),
            "pending": None,  
            **_remember(state, answer, context),
        }

    graph = StateGraph(AgentState)
    graph.add_node("route", route_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("tools", tools_node)
    graph.add_node("rag", rag_node)
    graph.add_node("rescue", rescue_node)
    graph.add_node("compose", compose_node)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda s: {"clarify": "clarify", "rag": "rag"}.get(s["intent"], "tools"),
        {"clarify": "clarify", "rag": "rag", "tools": "tools"},
    )
    graph.add_conditional_edges(
        "tools",
        lambda s: "rag" if s["intent"] == "both" else "compose",
        {"rag": "rag", "compose": "compose"},
    )
    graph.add_conditional_edges(
        "rag", after_rag, {"rescue": "rescue", "compose": "compose"}
    )
    graph.add_conditional_edges(
        "rescue",
        lambda s: "clarify" if s["intent"] == "clarify" else "compose",
        {"clarify": "clarify", "compose": "compose"},
    )
    graph.add_edge("clarify", END)
    graph.add_edge("compose", END)

    return graph.compile(checkpointer=checkpointer)


def run_chat(
    app,
    question: str,
    today: date | None = None,
    thread_id: str | None = None,
) -> AgentState:
    state: AgentState = {"question": question}
    if today is not None:
        state["today"] = today.isoformat()

    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    return app.invoke(state, config)
