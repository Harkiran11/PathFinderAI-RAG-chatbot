import re
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .config import settings
from .store import LocalVectorStore
from .tools import fetch_live_jobs_adzuna, salary_lookup, search_jobs

ROLES = [
    "software engineer",
    "data engineer",
    "machine learning engineer",
    "data scientist",
    "mechanical engineer",
    "electrical engineer",
    "product manager",
]


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    intent: str
    role: str
    retrieved: list[dict[str, object]]
    tool_result: dict[str, object]
    answer: str
    citations: list[str]


def detect_intent(question: str) -> str:
    q = question.lower()
    if any(word in q for word in ["salary", "pay", "compensation", "wage", "earn"]):
        return "salary"
    if any(word in q for word in ["job", "jobs", "posting", "openings", "hiring"]):
        return "jobs"
    if any(
        word in q for word in ["program", "course", "coop", "mcmaster", "degree", "requirement"]
    ):
        return "program"
    return "general"


def extract_role(question: str) -> str:
    q = question.lower()
    for role in ROLES:
        if role in q:
            return role
    if "ml" in q or "machine learning" in q:
        return "machine learning engineer"
    if "software" in q or "developer" in q:
        return "software engineer"
    if "data" in q:
        return "data engineer"
    if "mechanical" in q:
        return "mechanical engineer"
    if "electrical" in q:
        return "electrical engineer"
    return ""


def resolve_question(question: str, history: list[dict[str, str]]) -> str:
    role = extract_role(question)
    if role:
        return question
    for turn in reversed(history):
        prior_role = extract_role(turn.get("content", ""))
        if prior_role:
            return f"{question} ({prior_role})"
    return question


def retrieve(state: AgentState) -> AgentState:
    store = LocalVectorStore(settings.store_path)
    store.load()
    question = state["question"]
    retrieved = store.search(question, top_k=settings.top_k)
    citations = []
    for item in retrieved:
        source = str(item.get("source", ""))
        name = source.split("/")[-1] if source else "source"
        citations.append(name)
    return {"retrieved": retrieved, "citations": sorted(set(citations))}


def route_tools(state: AgentState) -> AgentState:
    question = state["question"]
    history = state.get("history", [])
    full_question = resolve_question(question, history)
    intent = detect_intent(full_question)
    role = extract_role(full_question) or "software engineer"
    result: dict[str, object] = {}
    if intent == "salary":
        result = salary_lookup(role=role, location="Canada")
    elif intent == "jobs":
        if settings.adzuna_app_id and settings.adzuna_app_key:
            live = fetch_live_jobs_adzuna(
                role=role,
                location="Ontario",
                app_id=settings.adzuna_app_id,
                app_key=settings.adzuna_app_key,
            )
            result = live if live.get("ok") else search_jobs(role=role, location="Ontario")
        else:
            result = search_jobs(role=role, location="Ontario")
    return {"intent": intent, "role": role, "tool_result": result}


def clean_excerpt(text: str, limit: int = 240) -> str:
    text = text.strip()
    if not text:
        return ""
    if not text[0].isupper():
        match = re.search(r"[.!?]\s+(?=[A-Z\"“])", text[:160])
        if match:
            text = text[match.end() :].strip()
    end = text.find(". ", 40, limit)
    if end != -1:
        text = text[: end + 1]
    elif len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        text = text[:cut] if cut > 0 else text[:limit]
    return text


def compose_answer(state: AgentState) -> AgentState:
    intent = state.get("intent", "general")
    retrieved = state.get("retrieved", [])
    tool_result = state.get("tool_result", {})
    citations = state.get("citations", [])

    context_lines = []
    for item in retrieved[:3]:
        excerpt = clean_excerpt(str(item.get("text", "")))
        if excerpt:
            context_lines.append(excerpt)

    parts = []
    if intent == "salary" and tool_result.get("found"):
        parts.append(
            f"Median pay for {tool_result['role']} in {tool_result['location']} is about "
            f"${int(tool_result['median_salary_cad']):,} CAD."
        )
        parts.append(
            f"Typical range is ${int(tool_result['p25_salary_cad']):,} to "
            f"${int(tool_result['p75_salary_cad']):,} CAD."
        )
        if tool_result.get("outlook"):
            parts.append(str(tool_result["outlook"]))
    elif intent == "jobs" and tool_result.get("jobs"):
        jobs = tool_result["jobs"]
        parts.append(f"Matching postings from {tool_result.get('source', 'job listings')}:")
        for job in jobs:
            parts.append(f"- {job['title']} at {job['company']} ({job['location']})")
    elif context_lines:
        parts.append("Based on the indexed career material:")
        parts.append(context_lines[0])
    else:
        parts.append("I could not find a grounded answer in the indexed sources.")

    if context_lines and intent in {"jobs", "salary"}:
        parts.append("Program context: " + clean_excerpt(context_lines[0], limit=180))

    if tool_result.get("sources"):
        citations.extend(str(s) for s in tool_result["sources"])
    if citations:
        parts.append("Sources: " + ", ".join(dict.fromkeys(citations)))
    return {"answer": "\n".join(parts)}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("route_tools", route_tools)
    graph.add_node("compose_answer", compose_answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "route_tools")
    graph.add_edge("route_tools", "compose_answer")
    graph.add_edge("compose_answer", END)
    return graph.compile()


def run_agent(question: str, history: list[dict[str, str]] | None = None) -> dict[str, object]:
    result = build_graph().invoke(
        {
            "question": question,
            "history": history or [],
        }
    )
    return {
        "question": question,
        "intent": result.get("intent", detect_intent(question)),
        "role": result.get("role", ""),
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "tool_result": result.get("tool_result", {}),
        "retrieved": result.get("retrieved", []),
    }
