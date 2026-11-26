"""
API DATA Simule
"""

AIRPORTS = {
    "CDG": {
        "name": "Paris-Charles de Gaulle",
        "city": "Paris",
        "country": "France",
        "terminals": ["1", "2A", "2B", "2C", "2D", "2E", "2F", "2G", "3"],
        "timezone": "Europe/Paris",
        "info": "Gares RER B et TGV sur place ; navette gratuite entre terminaux.",
    },
    "ORY": {
        "name": "Paris-Orly",
        "city": "Paris",
        "country": "France",
        "terminals": ["1", "2", "3", "4"],
        "timezone": "Europe/Paris",
        "info": "Liaison tramway T7 et métro ligne 14.",
    },
    "ALG": {
        "name": "Houari Boumediene",
        "city": "Alger",
        "country": "Algérie",
        "terminals": ["1", "3"],
        "timezone": "Africa/Algiers",
        "info": "Terminal 1 : vols internationaux ; Terminal 3 : vols Air Algérie.",
    },
    "ORN": {
        "name": "Ahmed Ben Bella",
        "city": "Oran",
        "country": "Algérie",
        "terminals": ["1"],
        "timezone": "Africa/Algiers",
        "info": "Aéroport international d'Oran.",
    },
}

CITY_TO_CODES = {
    "PARIS": {"CDG", "ORY"},
    "ALGER": {"ALG"},
    "ALGIERS": {"ALG"},
    "ORAN": {"ORN"},
}

# Vols réguliers : opèrent tous les jours (simplification assumée).
FLIGHTS = {
    "AH1235": {
        "origin": "CDG", "destination": "ALG",
        "departure": "10:30", "arrival": "13:00",
        "status": "delayed", "delay_minutes": 45,
        "departure_terminal": "2E", "arrival_terminal": "3",
        "gate": "K45", "price_eur": 189,
    },
    "AH1236": {
        "origin": "CDG", "destination": "ALG",
        "departure": "18:15", "arrival": "20:45",
        "status": "cancelled", "delay_minutes": 0,
        "departure_terminal": "2E", "arrival_terminal": "3",
        "gate": None, "price_eur": 175,
    },
    "AH1009": {
        "origin": "ORY", "destination": "ALG",
        "departure": "07:50", "arrival": "10:20",
        "status": "on_time", "delay_minutes": 0,
        "departure_terminal": "4", "arrival_terminal": "1",
        "gate": "B12", "price_eur": 159,
    },
    "AH1010": {
        "origin": "ALG", "destination": "CDG",
        "departure": "14:00", "arrival": "17:30",
        "status": "on_time", "delay_minutes": 0,
        "departure_terminal": "3", "arrival_terminal": "2E",
        "gate": "A03", "price_eur": 195,
    },
}

BOOKINGS = {
    "ABC123": {
        "flight_number": "AH1235",
        "date": "2026-11-23",
        "passengers": ["Karim BENALI", "Sofia BENALI"],
        "cabin_class": "Économie",
        "origin": "CDG",
        "destination": "ALG",
        "baggage": "1 bagage cabine (8 kg) + 1 bagage en soute (23 kg) par passager",
    },
    "XYZ789": {
        "flight_number": "AH1236",
        "date": "2026-11-23",
        "passengers": ["Lina MERAD"],
        "cabin_class": "Économie",
        "origin": "CDG",
        "destination": "ALG",
        "baggage": "1 bagage cabine (8 kg)",
    },
}