from app.tools.airports import get_airport_info
from app.tools.bookings import get_booking
from app.tools.flights import get_flight_status, search_flights


def test_flight_status_delayed():
    r = get_flight_status("AH1235", "2026-11-23")
    assert r["found"] and r["status"] == "delayed"
    assert r["estimated_departure"] == "11:15"


def test_flight_status_cancelled_has_no_estimate():
    r = get_flight_status("ah1236")
    assert r["status"] == "cancelled" and r["estimated_departure"] is None


def test_flight_status_unknown_and_bad_date():
    assert get_flight_status("ZZ0000")["found"] is False
    assert get_flight_status("AH1235", "demain")["found"] is False


def test_search_paris_alger_excludes_cancelled():
    r = search_flights("Paris", "Alger", "2026-11-23")
    numbers = {f["flight_number"] for f in r["flights"]}
    assert numbers == {"AH1235", "AH1009"}


def test_search_unknown_city():
    assert search_flights("Atlantis", "Alger", "2026-11-23")["found"] is False


def test_airport_and_booking():
    assert get_airport_info("cdg")["timezone"] == "Europe/Paris"
    assert get_airport_info("XXX")["found"] is False
    assert get_booking("abc123")["flight_number"] == "AH1235"
    assert get_booking("NOPE00")["found"] is False