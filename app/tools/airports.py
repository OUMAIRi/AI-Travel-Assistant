from app.tools.data import AIRPORTS


def get_airport_info(airport_code: str) -> dict:
    code = airport_code.strip().upper()
    airport = AIRPORTS.get(code)

    if airport is None:
        return {"found": False, "error": f"Aéroport {code} introuvable."}

    return {"found": True, "code": code, **airport}