from datetime import date, datetime, time, timedelta

from app.tools.data import AIRPORTS, CITY_TO_CODES, FLIGHTS


def _parse_date(value: str | None) -> date | None:
    if not value:
        return date.today()
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _resolve_codes(place: str) -> set[str]:
    key = place.strip().upper()
    if key in AIRPORTS:
        return {key}
    return CITY_TO_CODES.get(key, set())


def search_flights(origin: str, destination: str, departure_date: str) -> dict:
    day = _parse_date(departure_date)
    if day is None:
        return {"found": False, "error": "Date invalide (format AAAA-MM-JJ attendu)."}

    origins = _resolve_codes(origin)
    destinations = _resolve_codes(destination)
    if not origins or not destinations:
        return {"found": False, "error": "Ville ou aéroport inconnu."}

    flights = [
        {
            "flight_number": number,
            "origin": f["origin"],
            "destination": f["destination"],
            "date": day.isoformat(),
            "departure": f["departure"],
            "arrival": f["arrival"],
            "price_eur": f["price_eur"],
        }
        for number, f in FLIGHTS.items()
        if f["origin"] in origins
        and f["destination"] in destinations
        and f["status"] != "cancelled"
    ]

    if not flights:
        return {"found": False, "error": "Aucun vol disponible sur cette liaison."}

    return {"found": True, "flights": flights}


def get_flight_status(flight_number: str, date_str: str | None = None) -> dict:
    number = flight_number.strip().upper()
    day = _parse_date(date_str)
    if day is None:
        return {"found": False, "error": "Date invalide (format AAAA-MM-JJ attendu)."}

    flight = FLIGHTS.get(number)
    if flight is None:
        return {"found": False, "error": f"Vol {number} introuvable."}

    estimated = None
    if flight["status"] != "cancelled":
        scheduled = datetime.combine(day, time.fromisoformat(flight["departure"]))
        estimated = (
            scheduled + timedelta(minutes=flight["delay_minutes"])
        ).strftime("%H:%M")

    return {
        "found": True,
        "flight_number": number,
        "date": day.isoformat(),
        "status": flight["status"],
        "delay_minutes": flight["delay_minutes"],
        "scheduled_departure": flight["departure"],
        "estimated_departure": estimated,
        "arrival_time": flight["arrival"],
        "departure_terminal": flight["departure_terminal"],
        "arrival_terminal": flight["arrival_terminal"],
        "gate": flight["gate"],
    }