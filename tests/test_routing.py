from datetime import date

import pytest

from app.router import route_question

TODAY = date(2026, 11, 22)  


def route(question: str):
    return route_question(question, today=TODAY)



SCENARIOS = [
    ("Trouve-moi un vol Paris-Alger demain.", "tools", ["search_flights"]),
    ("Quel est le statut du vol AH1235 ?", "tools", ["get_flight_status"]),
    ("Quels sont les bagages autorisés en cabine ?", "rag", []),
    (
        "Donne-moi les informations de la réservation ABC123.",
        "tools",
        ["get_booking"],
    ),
    (
        "Mon vol AH1235 est annulé. Puis-je demander un remboursement ?",
        "both",
        ["get_flight_status"],
    ),
    (
        "Donne-moi des informations sur l'aéroport CDG.",
        "tools",
        ["get_airport_info"],
    ),
]


@pytest.mark.parametrize("question, intent, tools", SCENARIOS)
def test_enonce_scenarios(question, intent, tools):
    decision = route(question)
    assert decision.intent == intent
    assert decision.tools == tools




@pytest.mark.parametrize(
    "question",
    [
        "Combien de bagages puis-je prendre en cabine ?",
        "Quelles sont les conditions de remboursement d'un billet ?",
        "Combien de temps avant le départ dois-je arriver à l'aéroport ?",
        "Quels documents sont nécessaires pour voyager ?",
        "Puis-je être remboursé si mon vol est annulé ?",
    ],
)
def test_general_questions_go_to_rag_only(question):
    decision = route(question)
    assert decision.intent == "rag"
    assert decision.tools == []


@pytest.mark.parametrize(
    "question, tool",
    [
        ("Est-ce que le vol AH1235 est à l'heure ?", "get_flight_status"),
        ("Dans quel terminal arrive le vol AH1009 ?", "get_flight_status"),
        (
            "Quel est le fuseau horaire de l'aéroport d'Alger ?",
            "get_airport_info",
        ),
    ],
)
def test_dynamic_questions_use_one_tool_and_no_rag(question, tool):
    decision = route(question)
    assert decision.intent == "tools"
    assert decision.tools == [tool]



def test_flight_number_is_extracted_and_normalized():
    assert route("statut du vol ah1235").args["flight_number"] == "AH1235"


def test_booking_reference_is_extracted():
    decision = route("Infos de ma réservation abc123 s'il te plaît")
    assert decision.args["booking_reference"] == "ABC123"


def test_airport_code_is_extracted():
    decision = route("Donne-moi des informations sur l'aéroport cdg")
    assert decision.args["airport_code"] == "CDG"


def test_airport_city_name_is_resolved_to_code():
    decision = route("Quel est le fuseau horaire de l'aéroport d'Alger ?")
    assert decision.args["airport_code"] == "ALG"


def test_search_flights_origin_destination_and_relative_date():
    decision = route("Trouve-moi un vol Paris-Alger demain.")
    assert decision.args["origin"].lower() == "paris"
    assert decision.args["destination"].lower() == "alger"
    assert decision.args["departure_date"] == "2026-11-23"


def test_search_flights_with_weekday():
    decision = route("Trouve-moi un vol Paris-Alger vendredi.")
    assert decision.args["departure_date"] == "2026-11-27"


def test_search_flights_with_iso_date():
    decision = route("Je cherche un vol de Paris à Alger le 2026-12-01")
    assert decision.args["departure_date"] == "2026-12-01"


def test_status_today_uses_current_date():
    decision = route("Quel est le statut du vol AH1235 aujourd'hui ?")
    assert decision.args["flight_number"] == "AH1235"
    assert decision.args["date"] == "2026-11-22"


def test_combined_question_passes_flight_number_to_tool():
    decision = route(
        "Mon vol AH1236 est annulé. Puis-je demander un remboursement ?"
    )
    assert decision.intent == "both"
    assert decision.args["flight_number"] == "AH1236"



@pytest.mark.parametrize(
    "question, missing",
    [
        ("Quel est le statut de mon vol ?", ["flight_number"]),
        ("Mon vol est annulé, quelles sont mes options ?", ["flight_number"]),
        ("Donne-moi les informations de ma réservation.", ["booking_reference"]),
        ("Trouve-moi un vol Paris-Alger.", ["departure_date"]),
        ("Trouve-moi un vol demain.", ["origin", "destination"]),
        ("Donne-moi des informations sur l'aéroport.", ["airport_code"]),
    ],
)
def test_missing_parameters_trigger_clarification(question, missing):
    decision = route(question)
    assert decision.intent == "clarify"
    assert decision.tools == []
    assert sorted(decision.missing) == sorted(missing)



def test_flight_status_does_not_trigger_rag():
    decision = route("Quel est le statut du vol AH1235 ?")
    assert decision.intent == "tools"
    assert "search_flights" not in decision.tools


def test_cabin_baggage_does_not_call_search_flights():
    decision = route("Quels sont les bagages autorisés en cabine ?")
    assert decision.tools == []


def test_word_airport_alone_does_not_trigger_airport_tool():
    decision = route(
        "Combien de temps avant le départ dois-je arriver à l'aéroport ?"
    )
    assert decision.tools == []



@pytest.mark.parametrize(
    "question",
    [
        "QUEL EST LE STATUT DU VOL AH1235 ?",
        "  quel est le statut du vol AH1235 ?  ",
        "statut vol AH 1235",
    ],
)
def test_case_and_spacing_do_not_change_routing(question):
    decision = route(question)
    assert decision.intent == "tools"
    assert decision.tools == ["get_flight_status"]
    assert decision.args["flight_number"] == "AH1235"


def test_empty_question_asks_for_clarification():
    decision = route("   ")
    assert decision.intent == "clarify"
    assert decision.tools == []



@pytest.mark.parametrize(
    "question",
    [
        "À quelle heure part mon vol ?",
        "A quelle heure décolle mon vol ?",
        "Mon vol arrive à quelle heure ?",
    ],
)
def test_flight_time_without_number_asks_for_flight_number(question):
    decision = route(question)
    assert decision.intent == "clarify"
    assert decision.missing == ["flight_number"]


def test_check_in_deadline_stays_documentation():
    decision = route("Quelle est l'heure limite d'enregistrement pour mon vol ?")
    assert decision.intent == "rag"


def test_flight_time_with_number_uses_status_tool():
    decision = route("À quelle heure part le vol AH1235 ?")
    assert decision.intent == "tools"
    assert decision.tools == ["get_flight_status"]
