from actions import (
    get_next_race,
    get_driver_standings,
    get_constructor_standings,
    resolve_race_to_round,
    get_current_season,
)
from rag import ask_regulation
from summary import generate_season_summary, generate_race_summary


def _prepare_standings_params(step: dict, metadata: dict):
    params = step.get("params", {})

    season = params.get("season", metadata.get("season"))
    if season is None:
        season = get_current_season()

    round_number = params.get("round", metadata.get("round"))
    race_name = params.get("race_name", metadata.get("race_name"))

    explicit_round_requested = round_number is not None
    race_reference_requested = bool(race_name)

    if round_number is None and race_name:
        round_number = resolve_race_to_round(season=season, race_name=race_name)

    return {
        "season": season,
        "round": round_number,
        "race_name": race_name,
        "explicit_round_requested": explicit_round_requested,
        "race_reference_requested": race_reference_requested
    }


def execute_step(step: dict, metadata: dict) -> dict:
    action = step["action"]
    params = step.get("params", {})

    if action == "next_race":
        season = params.get("season", metadata.get("season"))
        result = get_next_race(season=season)
        return {
            "step": step["step"],
            "action": action,
            "output": result["answer"],
            "raw_data": result["data"],
            "sources": []
        }

    if action == "driver_standings":
        prepared = _prepare_standings_params(step, metadata)

        if prepared["race_reference_requested"] and prepared["round"] is None:
            return {
                "step": step["step"],
                "action": action,
                "output": (
                    f"Could not resolve the race '{prepared['race_name']}' "
                    f"to a round for season {prepared['season']}."
                ),
                "raw_data": None,
                "sources": []
            }

        result = get_driver_standings(
            season=prepared["season"],
            round_number=prepared["round"]
        )
        return {
            "step": step["step"],
            "action": action,
            "output": result["answer"],
            "raw_data": result["data"],
            "sources": []
        }

    if action == "constructor_standings":
        prepared = _prepare_standings_params(step, metadata)

        if prepared["race_reference_requested"] and prepared["round"] is None:
            return {
                "step": step["step"],
                "action": action,
                "output": (
                    f"Could not resolve the race '{prepared['race_name']}' "
                    f"to a round for season {prepared['season']}."
                ),
                "raw_data": None,
                "sources": []
            }

        result = get_constructor_standings(
            season=prepared["season"],
            round_number=prepared["round"]
        )
        return {
            "step": step["step"],
            "action": action,
            "output": result["answer"],
            "raw_data": result["data"],
            "sources": []
        }

    if action == "race_summary":
        prepared = _prepare_standings_params(step, metadata)

        if prepared["race_reference_requested"] and prepared["round"] is None:
            return {
                "step": step["step"],
                "action": action,
                "output": (
                    f"Could not resolve the race '{prepared['race_name']}' "
                    f"to a round for season {prepared['season']}."
                ),
                "raw_data": None,
                "sources": []
            }

        result = generate_race_summary(
            season=prepared["season"],
            round_number=prepared["round"],
            race_name=prepared["race_name"],
            summary_format=params.get("summary_format", metadata.get("summary_format", "detailed")),
            focus_team=params.get("focus_team", metadata.get("focus_team")),
            focus_driver=params.get("focus_driver", metadata.get("focus_driver")),
            user_question=params.get("user_question", "")
        )

        return {
            "step": step["step"],
            "action": action,
            "output": result["answer"],
            "raw_data": result["data"],
            "sources": []
        }

    if action == "season_summary":
        season = params.get("season", metadata.get("season"))
        if season is None:
            season = get_current_season()

        result = generate_season_summary(
            season=season,
            summary_format=params.get("summary_format", metadata.get("summary_format", "detailed")),
            focus_team=params.get("focus_team", metadata.get("focus_team")),
            focus_driver=params.get("focus_driver", metadata.get("focus_driver")),
            user_question=params.get("user_question", "")
        )

        return {
            "step": step["step"],
            "action": action,
            "output": result["answer"],
            "raw_data": result["data"],
            "sources": []
        }

    if action == "regulation_rag":
        rag_question = params.get("question")
        if not rag_question:
            rag_question = params.get("user_question")

        answer, docs = ask_regulation(rag_question)
        return {
            "step": step["step"],
            "action": action,
            "output": answer,
            "raw_data": None,
            "sources": docs
        }

    return {
        "step": step["step"],
        "action": action,
        "output": f"Unsupported action: {action}",
        "raw_data": None,
        "sources": []
    }


def execute_plan(plan_data: dict, user_question: str) -> list:
    metadata = plan_data.get("metadata", {})
    plan = plan_data.get("plan", [])

    results = []

    for step in plan:
        step = dict(step)
        params = dict(step.get("params", {}))

        if step["action"] == "regulation_rag":
            if "question" not in params:
                params["question"] = user_question

        if step["action"] in {"race_summary", "season_summary"}:
            params["user_question"] = user_question

        step["params"] = params

        result = execute_step(step, metadata)
        results.append(result)

    return results