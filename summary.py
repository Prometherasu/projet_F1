import json
from collections import Counter, defaultdict
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from actions import (
    fetch_json,
    JOLPICA_BASE_URL,
    get_current_season,
    get_driver_standings,
    get_constructor_standings,
    resolve_race_to_round,
)
from f1_utils import normalize_text


SEASON_SUMMARY_SYSTEM_PROMPT = """
You are an F1 season analyst.

Use ONLY the structured data provided.
Do not invent facts that are not in the data.
Explain clearly what was decisive in the championship.

Formatting rules:
- If summary_format = short: write a compact summary with a few key takeaways.
- If summary_format = detailed: write a structured summary with clear sections.
- If summary_format = analytical: emphasize gaps, consistency, momentum, and constructor evolution.

If focus_driver or focus_team is provided, add a dedicated short section about it.
Write in the same language as the user's question when possible.
"""

RACE_SUMMARY_SYSTEM_PROMPT = """
You are an F1 race analyst.

Use ONLY the structured data provided.
Do not invent incidents, strategic details, or controversies that are not present in the data.

Formatting rules:
- If summary_format = short: write a compact summary with a few key takeaways.
- If summary_format = detailed: write a structured summary with clear sections.
- If summary_format = analytical: emphasize podium, retirements, fastest lap, and impact on championship standings.

If focus_driver or focus_team is provided, add a dedicated short section about it.
Write in the same language as the user's question when possible.
"""


def _to_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _clean_number(value: float):
    if float(value).is_integer():
        return int(value)
    return round(float(value), 2)


def _driver_name_from_result(result: dict) -> str:
    driver = result.get("Driver", {})
    return f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()


def _driver_name_from_standing(item: dict) -> str:
    driver = item.get("Driver", {})
    return f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()


def _parse_driver_standings(data: list) -> list:
    parsed = []
    for item in data:
        parsed.append({
            "position": int(item["position"]),
            "driver": _driver_name_from_standing(item),
            "points": _clean_number(_to_float(item.get("points", 0))),
            "wins": int(item.get("wins", 0)),
        })
    return parsed


def _parse_constructor_standings(data: list) -> list:
    parsed = []
    for item in data:
        parsed.append({
            "position": int(item["position"]),
            "constructor": item["Constructor"]["name"],
            "points": _clean_number(_to_float(item.get("points", 0))),
            "wins": int(item.get("wins", 0)),
        })
    return parsed


def _find_focus_match(label: Optional[str], candidates) -> Optional[str]:
    if not label:
        return None

    label_norm = normalize_text(label)

    for candidate in candidates:
        candidate_norm = normalize_text(candidate)
        if label_norm == candidate_norm:
            return candidate

    for candidate in candidates:
        candidate_norm = normalize_text(candidate)
        if label_norm in candidate_norm or candidate_norm in label_norm:
            return candidate

    return None


def _get_season_race_results(season: int) -> list:
    url = f"{JOLPICA_BASE_URL}/{season}/results.json?limit=1000"
    data = fetch_json(url)
    return data["MRData"]["RaceTable"]["Races"]


def _get_race_results(season: int, round_number: int) -> Optional[dict]:
    url = f"{JOLPICA_BASE_URL}/{season}/{round_number}/results.json"
    data = fetch_json(url)
    races = data["MRData"]["RaceTable"]["Races"]
    if not races:
        return None
    return races[0]


def _build_season_summary_data(
    season: int,
    focus_team: Optional[str] = None,
    focus_driver: Optional[str] = None,
) -> dict:
    driver_standings_raw = get_driver_standings(season=season, round_number=None, top_n=3)
    constructor_standings_raw = get_constructor_standings(season=season, round_number=None, top_n=3)

    top_3_drivers = _parse_driver_standings(driver_standings_raw["data"])
    top_3_constructors = _parse_constructor_standings(constructor_standings_raw["data"])

    races = _get_season_race_results(season)

    driver_wins = Counter()
    constructor_wins = Counter()
    driver_podiums = Counter()
    constructor_total_points = Counter()
    driver_total_points = Counter()

    constructor_points_by_race = []
    per_race_driver_points = []

    for race in races:
        round_number = int(race["round"])
        race_name = race["raceName"]

        race_constructor_points = defaultdict(float)
        race_driver_points = {}

        for result in race.get("Results", []):
            driver_name = _driver_name_from_result(result)
            constructor_name = result["Constructor"]["name"]
            position = result.get("position")
            points = _to_float(result.get("points", 0))

            driver_total_points[driver_name] += points
            constructor_total_points[constructor_name] += points

            race_driver_points[driver_name] = points
            race_constructor_points[constructor_name] += points

            if position == "1":
                driver_wins[driver_name] += 1
                constructor_wins[constructor_name] += 1

            if position in {"1", "2", "3"}:
                driver_podiums[driver_name] += 1

        constructor_points_by_race.append({
            "round": round_number,
            "race_name": race_name,
            "constructor_points": {
                name: _clean_number(points)
                for name, points in race_constructor_points.items()
            }
        })

        per_race_driver_points.append({
            "round": round_number,
            "race_name": race_name,
            "driver_points": {
                name: _clean_number(points)
                for name, points in race_driver_points.items()
            }
        })

    driver_gaps = {}
    if len(top_3_drivers) >= 2:
        driver_gaps["p1_to_p2"] = _clean_number(
            _to_float(top_3_drivers[0]["points"]) - _to_float(top_3_drivers[1]["points"])
        )
    if len(top_3_drivers) >= 3:
        driver_gaps["p2_to_p3"] = _clean_number(
            _to_float(top_3_drivers[1]["points"]) - _to_float(top_3_drivers[2]["points"])
        )

    constructor_gaps = {}
    if len(top_3_constructors) >= 2:
        constructor_gaps["p1_to_p2"] = _clean_number(
            _to_float(top_3_constructors[0]["points"]) - _to_float(top_3_constructors[1]["points"])
        )
    if len(top_3_constructors) >= 3:
        constructor_gaps["p2_to_p3"] = _clean_number(
            _to_float(top_3_constructors[1]["points"]) - _to_float(top_3_constructors[2]["points"])
        )

    key_races_for_title = []
    if len(top_3_drivers) >= 2:
        champion = top_3_drivers[0]["driver"]
        runner_up = top_3_drivers[1]["driver"]

        for race in per_race_driver_points:
            champion_points = _to_float(race["driver_points"].get(champion, 0))
            runner_up_points = _to_float(race["driver_points"].get(runner_up, 0))
            swing = champion_points - runner_up_points

            key_races_for_title.append({
                "round": race["round"],
                "race_name": race["race_name"],
                "champion_points": _clean_number(champion_points),
                "runner_up_points": _clean_number(runner_up_points),
                "swing_vs_runner_up": _clean_number(swing)
            })

        key_races_for_title = sorted(
            key_races_for_title,
            key=lambda x: x["swing_vs_runner_up"],
            reverse=True
        )[:3]

    if len(races) >= 10:
        window = 5
    elif len(races) >= 6:
        window = 3
    else:
        window = max(1, len(races) // 2)

    first_slice = constructor_points_by_race[:window]
    last_slice = constructor_points_by_race[-window:] if window > 0 else []

    constructor_trends = []
    constructors_of_interest = [c["constructor"] for c in top_3_constructors]

    for constructor_name in constructors_of_interest:
        first_total = sum(
            _to_float(r["constructor_points"].get(constructor_name, 0))
            for r in first_slice
        )
        last_total = sum(
            _to_float(r["constructor_points"].get(constructor_name, 0))
            for r in last_slice
        )

        constructor_trends.append({
            "constructor": constructor_name,
            "first_window_races": len(first_slice),
            "last_window_races": len(last_slice),
            "first_window_points": _clean_number(first_total),
            "last_window_points": _clean_number(last_total),
            "delta": _clean_number(last_total - first_total),
        })

    focus_section = {}

    if focus_driver:
        matched_driver = _find_focus_match(focus_driver, driver_total_points.keys())
        if matched_driver:
            best_races = []

            for race in per_race_driver_points:
                pts = _to_float(race["driver_points"].get(matched_driver, 0))
                if pts > 0:
                    best_races.append({
                        "round": race["round"],
                        "race_name": race["race_name"],
                        "points": _clean_number(pts)
                    })

            best_races = sorted(best_races, key=lambda x: x["points"], reverse=True)[:3]

            focus_section["driver"] = {
                "name": matched_driver,
                "total_points_from_race_results": _clean_number(driver_total_points[matched_driver]),
                "wins": int(driver_wins.get(matched_driver, 0)),
                "podiums": int(driver_podiums.get(matched_driver, 0)),
                "best_races_by_points": best_races
            }

    if focus_team:
        matched_team = _find_focus_match(focus_team, constructor_total_points.keys())
        if matched_team:
            first_total = sum(
                _to_float(r["constructor_points"].get(matched_team, 0))
                for r in first_slice
            )
            last_total = sum(
                _to_float(r["constructor_points"].get(matched_team, 0))
                for r in last_slice
            )

            focus_section["team"] = {
                "name": matched_team,
                "total_points_from_race_results": _clean_number(constructor_total_points[matched_team]),
                "wins": int(constructor_wins.get(matched_team, 0)),
                "first_window_points": _clean_number(first_total),
                "last_window_points": _clean_number(last_total),
                "delta": _clean_number(last_total - first_total),
            }

    return {
        "season": season,
        "number_of_races": len(races),
        "top_3_drivers": top_3_drivers,
        "top_3_constructors": top_3_constructors,
        "final_driver_gaps": driver_gaps,
        "final_constructor_gaps": constructor_gaps,
        "top_driver_wins": [
            {"driver": name, "wins": wins}
            for name, wins in driver_wins.most_common(5)
        ],
        "top_constructor_wins": [
            {"constructor": name, "wins": wins}
            for name, wins in constructor_wins.most_common(5)
        ],
        "top_driver_podiums": [
            {"driver": name, "podiums": podiums}
            for name, podiums in driver_podiums.most_common(5)
        ],
        "key_races_for_title": key_races_for_title,
        "constructor_trends": constructor_trends,
        "focus": focus_section
    }


def _build_race_summary_data(
    season: int,
    round_number: int,
    focus_team: Optional[str] = None,
    focus_driver: Optional[str] = None,
) -> dict:
    race = _get_race_results(season=season, round_number=round_number)
    if race is None:
        return {
            "season": season,
            "round": round_number,
            "error": "No race data found."
        }

    race_name = race["raceName"]
    circuit_name = race["Circuit"]["circuitName"]
    country = race["Circuit"]["Location"]["country"]
    date = race["date"]
    results = race.get("Results", [])

    podium = []
    retirements = []
    fastest_lap = None

    for result in results[:3]:
        podium.append({
            "position": int(result["position"]),
            "driver": _driver_name_from_result(result),
            "constructor": result["Constructor"]["name"],
            "points": _clean_number(_to_float(result.get("points", 0))),
            "status": result.get("status", "")
        })

    for result in results:
        driver_name = _driver_name_from_result(result)
        status = result.get("status", "")

        if fastest_lap is None:
            fl = result.get("FastestLap")
            if fl and fl.get("rank") == "1":
                fastest_lap = {
                    "driver": driver_name,
                    "constructor": result["Constructor"]["name"],
                    "lap": fl.get("lap"),
                    "time": fl.get("Time", {}).get("time")
                }

        if not (status == "Finished" or status.startswith("+")):
            retirements.append({
                "driver": driver_name,
                "constructor": result["Constructor"]["name"],
                "status": status
            })

    driver_standings_after = _parse_driver_standings(
        get_driver_standings(season=season, round_number=round_number, top_n=3)["data"]
    )
    constructor_standings_after = _parse_constructor_standings(
        get_constructor_standings(season=season, round_number=round_number, top_n=3)["data"]
    )

    focus_section = {}

    if focus_driver:
        matched_driver = _find_focus_match(
            focus_driver,
            [_driver_name_from_result(r) for r in results]
        )
        if matched_driver:
            for result in results:
                if _driver_name_from_result(result) == matched_driver:
                    focus_section["driver"] = {
                        "name": matched_driver,
                        "position": int(result["position"]),
                        "constructor": result["Constructor"]["name"],
                        "points": _clean_number(_to_float(result.get("points", 0))),
                        "status": result.get("status", "")
                    }
                    break

    if focus_team:
        matched_team = _find_focus_match(
            focus_team,
            [r["Constructor"]["name"] for r in results]
        )
        if matched_team:
            team_drivers = []
            team_points = 0.0

            for result in results:
                if result["Constructor"]["name"] == matched_team:
                    pts = _to_float(result.get("points", 0))
                    team_points += pts
                    team_drivers.append({
                        "driver": _driver_name_from_result(result),
                        "position": int(result["position"]),
                        "points": _clean_number(pts),
                        "status": result.get("status", "")
                    })

            focus_section["team"] = {
                "name": matched_team,
                "race_points": _clean_number(team_points),
                "drivers": team_drivers
            }

    return {
        "season": season,
        "round": round_number,
        "race_name": race_name,
        "date": date,
        "circuit": circuit_name,
        "country": country,
        "podium": podium,
        "fastest_lap": fastest_lap,
        "retirements": retirements[:5],
        "driver_standings_after_race": driver_standings_after,
        "constructor_standings_after_race": constructor_standings_after,
        "focus": focus_section
    }


def _generate_text(system_prompt: str, payload: dict, user_question: str) -> str:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        (
            "human",
            "User question:\n{user_question}\n\n"
            "Structured data:\n{payload}\n\n"
            "Write the summary."
        )
    ])

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "user_question": user_question or "",
        "payload": json.dumps(payload, ensure_ascii=False, indent=2)
    })


def generate_season_summary(
    season: Optional[int] = None,
    summary_format: str = "detailed",
    focus_team: Optional[str] = None,
    focus_driver: Optional[str] = None,
    user_question: str = "",
) -> dict:
    if season is None:
        season = get_current_season()

    data = _build_season_summary_data(
        season=season,
        focus_team=focus_team,
        focus_driver=focus_driver,
    )

    payload = {
        "summary_format": summary_format,
        "focus_team": focus_team,
        "focus_driver": focus_driver,
        "season_data": data
    }

    answer = _generate_text(
        system_prompt=SEASON_SUMMARY_SYSTEM_PROMPT,
        payload=payload,
        user_question=user_question
    )

    return {
        "route": "season_summary",
        "answer": answer,
        "data": data
    }


def generate_race_summary(
    season: Optional[int] = None,
    round_number: Optional[int] = None,
    race_name: Optional[str] = None,
    summary_format: str = "detailed",
    focus_team: Optional[str] = None,
    focus_driver: Optional[str] = None,
    user_question: str = "",
) -> dict:
    if season is None:
        season = get_current_season()

    if round_number is None and race_name:
        round_number = resolve_race_to_round(season=season, race_name=race_name)

    if round_number is None:
        return {
            "route": "race_summary",
            "answer": f"Could not determine the round for season {season}.",
            "data": None
        }

    data = _build_race_summary_data(
        season=season,
        round_number=round_number,
        focus_team=focus_team,
        focus_driver=focus_driver,
    )

    payload = {
        "summary_format": summary_format,
        "focus_team": focus_team,
        "focus_driver": focus_driver,
        "race_data": data
    }

    answer = _generate_text(
        system_prompt=RACE_SUMMARY_SYSTEM_PROMPT,
        payload=payload,
        user_question=user_question
    )

    return {
        "route": "race_summary",
        "answer": answer,
        "data": data
    }