import logging

from app.config import LLM_MODEL_NAME

logger = logging.getLogger(__name__)

MISSING_LABELS = {
    "question": "votre question",
    "flight_number": "le numéro du vol (par exemple AH1235)",
    "booking_reference": "votre référence de réservation (par exemple ABC123)",
    "airport_code": "le code de l'aéroport (par exemple CDG)",
    "origin": "la ville ou l'aéroport de départ",
    "destination": "la ville ou l'aéroport d'arrivée",
    "departure_date": "la date de départ (par exemple demain ou 2026-11-23)",
}

STATUS_LABELS = {"on_time": "à l'heure", "cancelled": "annulé"}


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " et " + items[-1]


def clarification_message(missing: list[str]) -> str:
    if missing == ["question"]:
        return "Posez-moi votre question sur le voyage (bagages, vols, réservation...)."
    labels = [MISSING_LABELS.get(m, m) for m in missing]
    return f"Pour vous répondre, j'ai besoin de : {_join(labels)}."


# Formatting

def _format_status(r: dict) -> str:
    if r["status"] == "delayed":
        label = f"retardé de {r['delay_minutes']} minutes"
    else:
        label = STATUS_LABELS.get(r["status"], r["status"])

    text = f"Le vol {r['flight_number']} du {r['date']} est {label}."
    if r["status"] == "cancelled":
        return text + f" Il était prévu à {r['scheduled_departure']}."

    text += f" Départ prévu à {r['scheduled_departure']}"
    if r["estimated_departure"] != r["scheduled_departure"]:
        text += f" (estimé à {r['estimated_departure']})"
    text += (
        f", arrivée à {r['arrival_time']}. Terminal de départ : "
        f"{r['departure_terminal']}, terminal d'arrivée : "
        f"{r['arrival_terminal']}"
    )
    if r.get("gate"):
        text += f", porte {r['gate']}"
    return text + "."


def _format_search(r: dict) -> str:
    lines = [
        f"- {f['flight_number']} : {f['origin']} → {f['destination']}, "
        f"départ {f['departure']}, arrivée {f['arrival']}, {f['price_eur']} €"
        for f in r["flights"]
    ]
    return f"Vols disponibles le {r['flights'][0]['date']} :\n" + "\n".join(lines)


def _format_airport(r: dict) -> str:
    return (
        f"{r['name']} ({r['code']}), {r['city']}, {r['country']}. "
        f"Terminaux : {', '.join(r['terminals'])}. "
        f"Fuseau horaire : {r['timezone']}. {r['info']}"
    )


def _format_booking(r: dict) -> str:
    return (
        f"Réservation {r['booking_reference']} : vol {r['flight_number']} "
        f"le {r['date']}, {r['origin']} → {r['destination']}, "
        f"classe {r['cabin_class']}. Passagers : {', '.join(r['passengers'])}. "
        f"Bagages : {r['baggage']}."
    )


FORMATTERS = {
    "get_flight_status": _format_status,
    "search_flights": _format_search,
    "get_airport_info": _format_airport,
    "get_booking": _format_booking,
}


def format_tool_results(results: dict[str, dict]) -> str:
    parts = []
    for name, result in results.items():
        if result.get("found"):
            parts.append(FORMATTERS[name](result))
        else:
            parts.append(result.get("error", "Information indisponible."))
    return "\n\n".join(parts)


# Both

SYNTHESIS_PROMPT = """\
Tu rédiges la réponse finale d'un assistant de voyage, en français, en
quelques phrases.

Tu disposes de deux éléments :
1. FAITS : le résultat réel d'un outil (statut de vol, réservation...).
2. DOCUMENTATION : la réponse tirée des règles officielles.

Règles :
- Utilise uniquement ces deux éléments, sans rien ajouter.
- Si l'utilisateur affirme quelque chose que les FAITS contredisent
  (par exemple « mon vol est annulé » alors qu'il est seulement retardé),
  dis-le clairement et applique la règle à la situation réelle.
- N'invente aucun numéro, horaire, montant ou condition."""


def synthesize(question: str, tool_text: str, rag_text: str, llm) -> str:
    fallback = f"{tool_text}\n\nDocumentation : {rag_text}"

    if llm is None:
        return fallback

    try:
        response = llm.chat(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": SYNTHESIS_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION : {question}\n\n"
                        f"FAITS :\n{tool_text}\n\n"
                        f"DOCUMENTATION :\n{rag_text}"
                    ),
                },
            ],
            stream=False,
            options={"temperature": 0, "num_ctx": 4096, "num_predict": 800},
            think=False,
        )
        text = (response.message.content or "").strip()
        if response.done_reason == "length" or not text:
            return fallback
        return text
    except Exception:  
        logger.warning("Synthèse LLM indisponible", exc_info=True)
        return fallback
