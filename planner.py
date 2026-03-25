from typing import List, Optional, Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from metadata_extractor import extract_metadata


ActionLiteral = Literal[
    "regulation_rag",
    "next_race",
    "driver_standings",
    "constructor_standings",
    "race_summary",
    "season_summary",
]


class DecompositionOutput(BaseModel):
    sub_questions: List[str] = Field(default_factory=list)


class ActionChoice(BaseModel):
    action: ActionLiteral


DECOMPOSITION_SYSTEM_PROMPT = """
You are an F1 query decomposition assistant.

Your job is to split the user question into the MINIMAL set of atomic sub-questions.

Rules:
- If the user asks only one thing, return exactly one sub-question.
- If the user asks multiple distinct things, return multiple sub-questions.
- NEVER drop part of the user's request.
- Each sub-question must correspond to one main information need.
- Keep the wording close to the original question.

Examples:

Question:
What is the minimum weight of the car?
Output:
{{
  "sub_questions": [
    "What is the minimum weight of the car?"
  ]
}}

Question:
Who leads the drivers' championship?
Output:
{{
  "sub_questions": [
    "Who leads the drivers' championship?"
  ]
}}

Question:
What is the minimum weight of the car and who leads the drivers' championship?
Output:
{{
  "sub_questions": [
    "What is the minimum weight of the car?",
    "Who leads the drivers' championship?"
  ]
}}

Question:
What is the next race and who leads the constructors' championship?
Output:
{{
  "sub_questions": [
    "What is the next race?",
    "Who leads the constructors' championship?"
  ]
}}

Question:
Summarize the 2025 season and tell me who won the constructors' championship.
Output:
{{
  "sub_questions": [
    "Summarize the 2025 season.",
    "Who won the constructors' championship in 2025?"
  ]
}}

Return ONLY the structured decomposition.
"""


ACTION_CLASSIFIER_SYSTEM_PROMPT = """
You are an F1 action classifier.

You must classify ONE sub-question into exactly ONE action.

Available actions:
- regulation_rag: rules, regulations, penalties, technical rules, sporting rules
- next_race: next race, next Grand Prix, upcoming race
- driver_standings: driver standings, who leads the drivers' championship
- constructor_standings: constructor standings, who leads the constructors' championship
- race_summary: summary of a race / Grand Prix / weekend
- season_summary: summary or analysis of a season

Examples:

Sub-question:
What is the minimum weight of the car?
Output:
{{"action": "regulation_rag"}}

Sub-question:
Who leads the drivers' championship?
Output:
{{"action": "driver_standings"}}

Sub-question:
What is the next race?
Output:
{{"action": "next_race"}}

Sub-question:
Summarize the 2025 season.
Output:
{{"action": "season_summary"}}

Sub-question:
Summarize the Chinese Grand Prix 2025.
Output:
{{"action": "race_summary"}}

Return ONLY the structured classification.
"""


def _fallback_single_target_plan(question: str, metadata: dict) -> list:
    target = metadata.get("target")

    if target == "next_race":
        return [
            {
                "step": 1,
                "action": "next_race",
                "params": {
                    "season": metadata.get("season")
                }
            }
        ]

    if target == "driver_standings":
        return [
            {
                "step": 1,
                "action": "driver_standings",
                "params": {
                    "season": metadata.get("season"),
                    "round": metadata.get("round"),
                    "race_name": metadata.get("race_name")
                }
            }
        ]

    if target == "constructor_standings":
        return [
            {
                "step": 1,
                "action": "constructor_standings",
                "params": {
                    "season": metadata.get("season"),
                    "round": metadata.get("round"),
                    "race_name": metadata.get("race_name")
                }
            }
        ]

    if target == "race_summary":
        return [
            {
                "step": 1,
                "action": "race_summary",
                "params": {
                    "season": metadata.get("season"),
                    "round": metadata.get("round"),
                    "race_name": metadata.get("race_name"),
                    "summary_format": metadata.get("summary_format"),
                    "focus_team": metadata.get("focus_team"),
                    "focus_driver": metadata.get("focus_driver"),
                }
            }
        ]

    if target == "season_summary":
        return [
            {
                "step": 1,
                "action": "season_summary",
                "params": {
                    "season": metadata.get("season"),
                    "summary_format": metadata.get("summary_format"),
                    "focus_team": metadata.get("focus_team"),
                    "focus_driver": metadata.get("focus_driver"),
                }
            }
        ]

    return [
        {
            "step": 1,
            "action": "regulation_rag",
            "params": {
                "question": question
            }
        }
    ]


def _decompose_question(question: str) -> List[str]:
    print("\n===== DEBUG DECOMPOSITION INPUT =====")
    print("QUESTION:", question)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(DecompositionOutput)

    prompt = ChatPromptTemplate.from_messages([
        ("system", DECOMPOSITION_SYSTEM_PROMPT),
        ("human", "Question:\n{question}")
    ])

    chain = prompt | structured_llm
    result = chain.invoke({"question": question})

    print("===== DEBUG DECOMPOSITION OUTPUT =====")
    print(result)

    if not result.sub_questions:
        print("===== DEBUG: EMPTY DECOMPOSITION, FALLBACK TO ORIGINAL QUESTION =====")
        return [question]

    return result.sub_questions


def _classify_subquestion(sub_question: str) -> str:
    print("\n===== DEBUG CLASSIFICATION INPUT =====")
    print("SUB-QUESTION:", sub_question)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(ActionChoice)

    prompt = ChatPromptTemplate.from_messages([
        ("system", ACTION_CLASSIFIER_SYSTEM_PROMPT),
        ("human", "Sub-question:\n{sub_question}")
    ])

    chain = prompt | structured_llm
    result = chain.invoke({"sub_question": sub_question})

    print("===== DEBUG CLASSIFICATION OUTPUT =====")
    print(result)

    return result.action


def build_plan(question: str) -> dict:
    print("\n==============================")
    print("DEBUG: build_plan called")
    print("==============================")

    metadata_obj = extract_metadata(question)
    metadata = metadata_obj.model_dump()

    print("===== DEBUG METADATA =====")
    print(metadata)

    try:
        sub_questions = _decompose_question(question)

        print("===== DEBUG SUB QUESTIONS =====")
        print(sub_questions)

        plan = []

        for i, sub_question in enumerate(sub_questions, start=1):
            action = _classify_subquestion(sub_question)

            print(f"===== DEBUG ACTION FOR STEP {i} =====")
            print("SUB-QUESTION:", sub_question)
            print("ACTION:", action)

            if action == "regulation_rag":
                params = {
                    "question": sub_question
                }

            elif action == "next_race":
                params = {
                    "season": metadata.get("season")
                }

            elif action in {"driver_standings", "constructor_standings"}:
                params = {
                    "season": metadata.get("season"),
                    "round": metadata.get("round"),
                    "race_name": metadata.get("race_name")
                }

            elif action == "season_summary":
                params = {
                    "season": metadata.get("season"),
                    "summary_format": metadata.get("summary_format"),
                    "focus_team": metadata.get("focus_team"),
                    "focus_driver": metadata.get("focus_driver")
                }

            elif action == "race_summary":
                params = {
                    "season": metadata.get("season"),
                    "round": metadata.get("round"),
                    "race_name": metadata.get("race_name"),
                    "summary_format": metadata.get("summary_format"),
                    "focus_team": metadata.get("focus_team"),
                    "focus_driver": metadata.get("focus_driver")
                }

            else:
                params = {}

            step = {
                "step": i,
                "action": action,
                "params": params
            }

            print(f"===== DEBUG STEP {i} BUILT =====")
            print(step)

            plan.append(step)

        print("===== DEBUG FINAL PLAN =====")
        print(plan)

        if not plan:
            print("===== DEBUG: PLAN EMPTY, USING FALLBACK =====")
            plan = _fallback_single_target_plan(question, metadata)
            print("===== DEBUG FALLBACK PLAN =====")
            print(plan)

    except Exception as e:
        print("===== DEBUG PLANNER ERROR =====")
        print(repr(e))
        raise

    return {
        "metadata": metadata,
        "plan": plan
    }