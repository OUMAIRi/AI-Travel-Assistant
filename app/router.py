"""Routage de la question:
  RAG, Tools, Both, Clarify
"""
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

from app.config import LLM_MODEL_NAME
from app.tools.data import AIRPORTS, CITY_TO_CODES

logger = logging.getLogger(__name__)


@dataclass
class RouteDecision:
    intent: str  # rag | tools | both | clarify
    tools: list[str] = field(default_factory=list)
    args: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    reason: str = ""
    category: str | None = None  # catégorie LLM, si le repli LLM a été utilisé



def normalize(text: str) -> str:
    """Minuscules, sans accents, apostrophes simples, espaces compactés."""
    text = text.replace("’", "'").replace("‘", "'")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text.lower()).strip()


# key words

RAG_WORDS = re.compile(
    r"\b(bagages?|valises?|franchise|rembours\w*|indemn\w*|compensation|"
    r"conditions?|politique|regles?|reglement|procedures?|documents?|"
    r"passeports?|visas?|piece d'identite|enregistrement|check-?in|"
    r"assistance|mobilite reduite|handicap\w*|animaux|animal|chat|chien|"
    r"modification|modifier|changer|echanger|options?|droits?|liquides?|"
    r"poids|dimensions?|cabine|soute|combien de temps avant)\b"
    r"|arriver a l'aeroport"
)
STATUS_WORDS = re.compile(
    r"\b(statut|status|etat|retard\w*|annul\w*|heure|porte|embarquement|"
    r"terminal|decoll\w*|atterri\w*|arriv\w*|depart|delay\w*|cancel\w*|gate)\b"
)
STATUS_NO_NUMBER = re.compile(
    r"\b(statut|status|retard\w*|annul\w*|a l'heure|porte|embarquement|"
    r"terminal)\b"
)
# modif apres probleme des status
STATUS_WEAK = re.compile(
    r"\b(heure|part|partir|decolle\w*|arrive\w*|arrivee|atterri\w*|"
    r"depart|quai)\b"
)
MY_FLIGHT = re.compile(r"\b(mon|ma|le|ce|notre|du|de mon) vol\b")
SEARCH_VERB = re.compile(
    r"\b(trouv\w*|cherch\w*|recherch\w*|propos\w*|disponibilit\w*|"
    r"veux|voudrais|souhaite|besoin|existe|y a-t-il)\b"
)
BOOKING_WORDS = re.compile(r"\b(reservation|booking|pnr|dossier)\b")
AIRPORT_WORD = re.compile(r"\b(aeroport|airport)\b")
AIRPORT_INFO_WORDS = re.compile(
    r"\b(informations?|infos?|fuseau|terminaux|ville|nom)\b"
)
HYPOTHETICAL = re.compile(r"\bsi\b")

# mots en 2 lettres pour eviter de confondre un code d'aéroport avec un mot courant
NOT_AIRLINE = {
    "DE", "EN", "LE", "LA", "AU", "DU", "ET", "UN", "ON", "SI", "NE", "SE",
    "CE", "JE", "TU", "IL", "MA", "TA", "SA", "OU", "LU", "VU",
}
HYPHEN_STOP = {
    "moi", "toi", "nous", "vous", "lui", "ce", "je", "il", "elle", "on",
    "tu", "t", "ci", "la", "ils", "elles", "etre", "y",
}

WEEKDAYS = {
    "lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3,
    "vendredi": 4, "samedi": 5, "dimanche": 6,
}
MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "aout": 8, "septembre": 9, "octobre": 10,
    "novembre": 11, "decembre": 12,
}


# Extraction de parametres pour traitement deterministe

def extract_flight_number(upper: str) -> str | None:
    for m in re.finditer(r"\b([A-Z]{2})\s?(\d{3,4})\b", upper):
        if m.group(1) not in NOT_AIRLINE:
            return f"{m.group(1)}{m.group(2)}"
    return None


def extract_booking_reference(upper: str) -> str | None:
    m = re.search(r"\b([A-Z]{3}\d{3})\b", upper)
    return m.group(1) if m else None


def extract_airport_code(question: str, upper: str, t: str) -> str | None:
    for code in AIRPORTS:
        if re.search(rf"\b{code}\b", upper):
            return code

    m = re.search(
        r"(?i:\b(?:a[ée]roport|airport)\s+(?:de\s+|d')?)([A-Z]{3})\b", question
    )
    if m:
        return m.group(1)

    for city, codes in CITY_TO_CODES.items():
        if re.search(rf"\b{city.lower()}\b", t) and len(codes) == 1:
            return next(iter(codes))
    return None


def _build_date(day: int, month: int, year: int | None, today: date):
    try:
        if year is not None:
            return date(year, month, day)
        candidate = date(today.year, month, day)
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def extract_date(t: str, today: date) -> str | None:
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        d = _build_date(int(m[3]), int(m[2]), int(m[1]), today)
        return d.isoformat() if d else None

    if "apres-demain" in t:
        return (today + timedelta(days=2)).isoformat()
    if re.search(r"\bdemain\b", t):
        return (today + timedelta(days=1)).isoformat()
    if re.search(r"\b(aujourd'hui|ce jour)\b", t):
        return today.isoformat()

    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", t)
    if m:
        d = _build_date(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, today)
        return d.isoformat() if d else None

    m = re.search(
        rf"\b(\d{{1,2}})(?:er)?\s+({'|'.join(MONTHS)})(?:\s+(\d{{4}}))?\b", t
    )
    if m:
        d = _build_date(
            int(m[1]), MONTHS[m[2]], int(m[3]) if m[3] else None, today
        )
        return d.isoformat() if d else None

    m = re.search(rf"\b({'|'.join(WEEKDAYS)})\b", t)
    if m:
        delta = (WEEKDAYS[m[1]] - today.weekday()) % 7 or 7
        return (today + timedelta(days=delta)).isoformat()

    return None


def extract_places(question: str, t: str) -> tuple[str | None, str | None]:
    m = re.search(
        r"\b(?:de|depuis|from)\s+([^\W\d_][\w'-]*)\s+(?:à|a|vers|pour|to)\s+"
        r"([^\W\d_][\w'-]*)",
        question,
        re.IGNORECASE,
    )
    if m:
        return m.group(1), m.group(2)
    for m in re.finditer(
        r"\b([^\W\d_]{2,})\s*[-–→>]\s*([^\W\d_]{2,})\b", question
    ):
        if {normalize(m.group(1)), normalize(m.group(2))} & HYPHEN_STOP:
            continue
        return m.group(1), m.group(2)
    places = []
    for name in [*CITY_TO_CODES, *AIRPORTS]:
        found = re.search(rf"\b{name.lower()}\b", t)
        if found:
            places.append((found.start(), name.title() if len(name) > 3 else name))
    places.sort()

    if len(places) >= 2:
        return places[0][1], places[1][1]
    if len(places) == 1:
        name = places[0][1]
        if re.search(rf"\b(vers|pour|a|destination de)\s+{name.lower()}\b", t):
            return None, name
        return name, None
    return None, None


# Retour LLM 

class _Category(BaseModel):
    category: Literal[
        "flight_status", "search_flights", "booking", "airport",
        "documentation", "other",
    ]


CLASSIFIER_PROMPT = """\
Classe la question d'un voyageur dans UNE catégorie :
- flight_status : statut, retard, annulation, porte ou terminal d'un vol
- search_flights : chercher des vols disponibles
- booking : consulter une réservation
- airport : informations sur un aéroport
- documentation : règles, conditions, procédures (bagages, remboursement,
  enregistrement, documents de voyage, assistance...)
- other : tout le reste
Réponds uniquement avec le JSON demandé."""


# Mapping categorie LLM et parametres a demander 
CATEGORY_MISSING = {
    "flight_status": ["flight_number"],
    "search_flights": ["origin", "destination", "departure_date"],
    "booking": ["booking_reference"],
    "airport": ["airport_code"],
}


def classify_with_llm(question: str, llm) -> str | None:
    try:
        response = llm.chat(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": question},
            ],
            format=_Category.model_json_schema(),
            stream=False,
            options={"temperature": 0, "num_ctx": 2048, "num_predict": 256},
            think=False,
        )
        return _Category.model_validate_json(
            response.message.content or ""
        ).category
    except Exception:  
        logger.warning("Classification LLM indisponible", exc_info=True)
        return None


# routeur core

def route_question(
    question: str,
    today: date | None = None,
    llm=None,
) -> RouteDecision:
    today = today or date.today()
    question = (question or "").strip()

    if not question:
        return RouteDecision(
            "clarify", missing=["question"], reason="question vide"
        )

    t = normalize(question)
    upper = question.upper().replace("’", "'")

    flight_number = extract_flight_number(upper)
    booking_ref = extract_booking_reference(upper)
    airport_code = extract_airport_code(question, upper, t)
    explicit_date = extract_date(t, today)

    rag_words = bool(RAG_WORDS.search(t))
    tools: list[str] = []
    args: dict = {}
    missing: list[str] = []
    reasons: list[str] = []

    # Statut
    if flight_number and (STATUS_WORDS.search(t) or not rag_words):
        tools.append("get_flight_status")
        args["flight_number"] = flight_number
        args["date"] = explicit_date or today.isoformat()
        reasons.append("numéro de vol")
    elif (
        not flight_number
        and MY_FLIGHT.search(t)
        and (
            STATUS_NO_NUMBER.search(t)
            or (STATUS_WEAK.search(t) and not rag_words)
        )
        and not HYPOTHETICAL.search(t)
    ):
        missing.append("flight_number")
        reasons.append("statut demandé sans numéro de vol")

    # Reservation
    if booking_ref:
        tools.append("get_booking")
        args["booking_reference"] = booking_ref
        reasons.append("référence de réservation")
    elif BOOKING_WORDS.search(t) and not rag_words:
        missing.append("booking_reference")
        reasons.append("réservation sans référence")

    # Search
    wants_search = (
        not flight_number
        and SEARCH_VERB.search(t)
        and re.search(r"\bvols?\b", t)
    )
    if wants_search:
        origin, destination = extract_places(question, t)
        needed = {
            "origin": origin,
            "destination": destination,
            "departure_date": explicit_date,
        }
        absent = [k for k, v in needed.items() if not v]
        if absent:
            missing.extend(absent)
            reasons.append("recherche de vol incomplète")
        else:
            tools.append("search_flights")
            args.update(needed)
            reasons.append("recherche de vol")

    # Airport
    airport_context = AIRPORT_WORD.search(t) or (
        airport_code
        and re.search(r"\b(fuseau|terminaux|informations?|infos?)\b", t)
    )
    if airport_context:
        wants_info = AIRPORT_INFO_WORDS.search(t) or not rag_words
        if airport_code and wants_info:
            tools.append("get_airport_info")
            args["airport_code"] = airport_code
            reasons.append("aéroport identifié")
        elif not airport_code and AIRPORT_INFO_WORDS.search(t) and not rag_words:
            missing.append("airport_code")
            reasons.append("aéroport sans code")

    # Decision finale
    if missing:
        return RouteDecision(
            "clarify", missing=missing, reason="; ".join(reasons)
        )
    if tools and rag_words:
        return RouteDecision(
            "both", tools, args, reason="; ".join(reasons) + "; règle documentaire"
        )
    if tools:
        return RouteDecision("tools", tools, args, reason="; ".join(reasons))
    if rag_words:
        return RouteDecision("rag", reason="mots-clés documentaires")

    # LLM fallback
    category = classify_with_llm(question, llm) if llm is not None else None
    fallback_missing = CATEGORY_MISSING.get(category)

    if fallback_missing:
        return RouteDecision(
            "clarify",
            missing=fallback_missing,
            reason=f"repli LLM : {category}",
            category=category,
        )

    return RouteDecision(
        "rag",
        reason=f"repli : {category or 'LLM non utilisé'}",
        category=category,
    )
