"""État partagé entre les nœuds du graphe LangGraph."""
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    today: str  

    # Memory
    history: list[dict]   
    context: dict         
    pending: dict | None  

    # Routing
    intent: str  
    tools: list[str]
    args: dict[str, Any]
    missing: list[str]
    category: str | None  
    effective_question: str  
    rag_question: str  
    note: str  

    # Results
    tool_results: dict[str, dict]
    rag: dict | None  
    error: str | None

    # Output
    answer: str
    source: str  
    sources: list[dict]  
    is_simulated: bool
