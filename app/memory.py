import logging
import re
from datetime import date

from app.config import LLM_MODEL_NAME, MAX_HISTORY
from app.router import (
    RouteDecision,
    extract_airport_code,
    extract_booking_reference,
    extract_date,
    extract_flight_number,
    extract_places,
    normalize,
    route_question,
)

logger = logging.getLogger(__name__)

 
CONTEXT_LABELS = {
    "flight_number": "le vol {}",
    "booking_reference": "la réservation {}",
    "airport_code": "l'aéroport {}",
}



def message_provides(missing: list[str], message: str, today: date) -> bool:
    t = normalize(message)
    upper = message.upper().replace("’", "'")

    checks = {
        "flight_number": lambda: extract_flight_number(upper),
        "booking_reference": lambda: extract_booking_reference(upper),
        "airport_code": lambda: extract_airport_code(message, upper, t),
        "departure_date": lambda: extract_date(t, today),
        "origin": lambda: any(extract_places(message, t)),
        "destination": lambda: any(extract_places(message, t)),
    }
    return any(checks[m]() for m in missing if m in checks)



def route_with_memory(
    question: str,
    pending: dict | None,
    context: dict,
    today: date,
    llm=None,
) -> tuple[RouteDecision, str, str]:
    effective = question


    if pending and message_provides(pending["missing"], question, today):
        effective = f"{pending['question']} {question}"

    decision = route_question(effective, today, llm)
    note = ""

    if decision.intent == "clarify" and decision.missing != ["question"]:
        fill = {m: context[m] for m in decision.missing if context.get(m)}
        if fill and len(fill) == len(decision.missing):
            refilled = f"{effective} {' '.join(fill.values())}"
            new_decision = route_question(refilled, today, llm)
            if new_decision.intent != "clarify":
                decision, effective = new_decision, refilled
                parts = [CONTEXT_LABELS[m].format(v) for m, v in fill.items()]
                note = f"Je reprends {' et '.join(parts)} dont nous parlions."

    return decision, effective, note



def update_context(
    context: dict | None, args: dict, tool_results: dict[str, dict]
) -> dict:
    ctx = dict(context or {})

    booking = tool_results.get("get_booking")
    if booking and booking.get("found"):
        ctx["booking_reference"] = booking["booking_reference"]
        ctx["flight_number"] = booking["flight_number"]

    status = tool_results.get("get_flight_status")
    if status and status.get("found"):
        ctx["flight_number"] = status["flight_number"]

    airport = tool_results.get("get_airport_info")
    if airport and airport.get("found"):
        ctx["airport_code"] = airport["code"]

    return ctx



FOLLOW_UP = re.compile(
    r"^(et|mais|alors|donc|ok|dans ce cas|pour|aussi|pareil)\b"
)

REWRITE_PROMPT = """\
Réécris la DERNIÈRE QUESTION de l'utilisateur pour qu'elle soit compréhensible
seule, en t'aidant de la QUESTION PRÉCÉDENTE.
Si elle est déjà autonome, renvoie-la telle quelle.
Réponds uniquement par la question réécrite, sur une seule ligne, sans
explication et sans rien ajouter."""


def is_follow_up(question: str) -> bool:
    t = normalize(question)
    return bool(FOLLOW_UP.match(t)) or len(t.split()) <= 3


def contextualize(question: str, history: list[dict], llm=None) -> str:
    last_user = next(
        (m["content"] for m in reversed(history) if m["role"] == "user"), None
    )
    if last_user is None or not is_follow_up(question):
        return question

    fallback = f"{last_user} {question}"
    if llm is None:
        return fallback

    try:
        response = llm.chat(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION PRÉCÉDENTE : {last_user}\n"
                        f"DERNIÈRE QUESTION : {question}"
                    ),
                },
            ],
            stream=False,
            options={"temperature": 0, "num_ctx": 2048, "num_predict": 300},
            think=False,
        )
        lines = (response.message.content or "").strip().splitlines()
        rewritten = lines[0].strip() if lines else ""
        if response.done_reason == "length" or not rewritten or len(rewritten) > 300:
            return fallback
        return rewritten
    except Exception:  
        logger.warning("Réécriture LLM indisponible", exc_info=True)
        return fallback
