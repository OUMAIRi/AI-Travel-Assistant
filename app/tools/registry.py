import logging
from typing import Any, Callable

from app.tools.airports import get_airport_info
from app.tools.bookings import get_booking
from app.tools.flights import get_flight_status, search_flights

logger = logging.getLogger(__name__)

TOOLS: dict[str, Callable[[dict[str, Any]], dict]] = {
    "search_flights": lambda a: search_flights(
        a["origin"], a["destination"], a["departure_date"]
    ),
    "get_flight_status": lambda a: get_flight_status(
        a["flight_number"], a.get("date")
    ),
    "get_airport_info": lambda a: get_airport_info(a["airport_code"]),
    "get_booking": lambda a: get_booking(a["booking_reference"]),
}


def call_tool(name: str, args: dict[str, Any]) -> dict:
    tool = TOOLS.get(name)
    if tool is None:
        return {"found": False, "error": f"Outil inconnu : {name}."}

    try:
        return tool(args)
    except Exception:  
        logger.exception("Échec de l'outil %s", name)
        return {"found": False, "error": f"L'outil {name} est indisponible."}
