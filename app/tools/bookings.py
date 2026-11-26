from app.tools.data import BOOKINGS


def get_booking(booking_reference: str) -> dict:
    reference = booking_reference.strip().upper()
    booking = BOOKINGS.get(reference)

    if booking is None:
        return {"found": False, "error": f"Réservation {reference} introuvable."}

    return {"found": True, "booking_reference": reference, **booking}