import requests
from datetime import datetime
from typing import Optional

from f1_utils import normalize_text, canonicalize_race_name

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"


def fetch_json(url: str):
    headers = {"User-Agent": "F1-AI-Analyst/1.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()


def get_current_season():
    return datetime.now().year


def resolve_race_to_round(season: int, race_name: Optional[str]) -> Optional[int]:
    if not race_name:
        return None

    canonical_race_name = canonicalize_race_name(race_name)
    query = normalize_text(canonical_race_name)

    url = f"{JOLPICA_BASE_URL}/{season}/races.json?limit=100"
    data = fetch_json(url)
    races = data["MRData"]["RaceTable"]["Races"]

    for race in races:
        candidates = [
            race.get("raceName", ""),
            race.get("Circuit", {}).get("circuitName", ""),
            race.get("Circuit", {}).get("Location", {}).get("country", ""),
            race.get("Circuit", {}).get("Location", {}).get("locality", "")
        ]
        normalized_candidates = [normalize_text(c) for c in candidates if c]

        if query in normalized_candidates:
            return int(race["round"])

        if any(query in candidate or candidate in query for candidate in normalized_candidates):
            return int(race["round"])

    return None


def get_next_race(season: int | None = None):
    if season is None:
        season = get_current_season()

    url = f"{JOLPICA_BASE_URL}/{season}/races.json?limit=100"
    data = fetch_json(url)

    races = data["MRData"]["RaceTable"]["Races"]
    today = datetime.now().date()

    for race in races:
        race_date = datetime.fromisoformat(race["date"]).date()
        if race_date >= today:
            race_name = race.get("raceName", "Unknown race")
            circuit = race.get("Circuit", {}).get("circuitName", "Unknown circuit")
            country = race.get("Circuit", {}).get("Location", {}).get("country", "Unknown country")
            date_str = race.get("date", "Unknown date")
            round_number = race.get("round", "Unknown round")

            answer = (
                f"The next race is the {race_name} "
                f"(Round {round_number}), on {date_str}, at {circuit} in {country}."
            )

            return {
                "route": "next_race",
                "answer": answer,
                "data": race
            }

    return {
        "route": "next_race",
        "answer": f"No upcoming race found for season {season}.",
        "data": None
    }


def get_driver_standings(
    season: int | None = None,
    round_number: int | None = None,
    top_n: int = 5
):
    if season is None:
        season = get_current_season()

    if round_number is None:
        url = f"{JOLPICA_BASE_URL}/{season}/driverstandings.json"
    else:
        url = f"{JOLPICA_BASE_URL}/{season}/{round_number}/driverstandings.json"

    data = fetch_json(url)

    standings_lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not standings_lists:
        if round_number is None:
            return {
                "route": "driver_standings",
                "answer": f"No driver standings found for season {season}.",
                "data": []
            }
        return {
            "route": "driver_standings",
            "answer": f"No driver standings found for season {season} after round {round_number}.",
            "data": []
        }

    standings = standings_lists[0]["DriverStandings"][:top_n]

    if round_number is None:
        lines = [f"Top {top_n} drivers in the {season} championship:"]
    else:
        lines = [f"Top {top_n} drivers in the {season} championship after round {round_number}:"]

    for item in standings:
        position = item["position"]
        points = item["points"]
        driver = item["Driver"]
        name = f"{driver['givenName']} {driver['familyName']}"
        lines.append(f"{position}. {name} — {points} pts")

    return {
        "route": "driver_standings",
        "answer": "\n".join(lines),
        "data": standings
    }


def get_constructor_standings(
    season: int | None = None,
    round_number: int | None = None,
    top_n: int = 5
):
    if season is None:
        season = get_current_season()

    if round_number is None:
        url = f"{JOLPICA_BASE_URL}/{season}/constructorstandings.json"
    else:
        url = f"{JOLPICA_BASE_URL}/{season}/{round_number}/constructorstandings.json"

    data = fetch_json(url)

    standings_lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not standings_lists:
        if round_number is None:
            return {
                "route": "constructor_standings",
                "answer": f"No constructor standings found for season {season}.",
                "data": []
            }
        return {
            "route": "constructor_standings",
            "answer": f"No constructor standings found for season {season} after round {round_number}.",
            "data": []
        }

    standings = standings_lists[0]["ConstructorStandings"][:top_n]

    if round_number is None:
        lines = [f"Top {top_n} constructors in the {season} championship:"]
    else:
        lines = [f"Top {top_n} constructors in the {season} championship after round {round_number}:"]

    for item in standings:
        position = item["position"]
        points = item["points"]
        constructor = item["Constructor"]["name"]
        lines.append(f"{position}. {constructor} — {points} pts")

    return {
        "route": "constructor_standings",
        "answer": "\n".join(lines),
        "data": standings
    }