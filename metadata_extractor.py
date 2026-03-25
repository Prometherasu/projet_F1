from typing import Optional, Literal

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from f1_utils import (
    extract_year,
    extract_round,
    detect_race_name_from_question,
    infer_target_from_question,
)


TargetLiteral = Literal[
    "regulation_rag",
    "next_race",
    "driver_standings",
    "constructor_standings",
    "race_summary",
    "season_summary",
]

SummaryFormatLiteral = Literal[
    "short",
    "detailed",
    "analytical",
]


class QuestionMetadata(BaseModel):
    season: Optional[int] = Field(default=None)
    round: Optional[int] = Field(default=None)
    race_name: Optional[str] = Field(default=None)
    target: Optional[TargetLiteral] = Field(default=None)

    summary_format: Optional[SummaryFormatLiteral] = Field(default="detailed")
    focus_team: Optional[str] = Field(default=None)
    focus_driver: Optional[str] = Field(default=None)


METADATA_SYSTEM_PROMPT_save = """
You extract structured metadata from Formula 1 user questions.

Rules:
- target must be one of:
  - regulation_rag
  - next_race
  - driver_standings
  - constructor_standings
  - race_summary
  - season_summary

Target rules:
- If the user asks for a driver ranking / standing / classification, use driver_standings.
- If the user asks for a constructor / team ranking / standing / classification, use constructor_standings.
- If the user asks about the next Grand Prix, use next_race.
- If the user asks about rules, penalties, technical regulations, sporting regulations, use regulation_rag.
- If the user asks to summarize a Grand Prix / race / weekend, use race_summary.
- If the user asks to summarize or analyze a season, use season_summary.

Metadata rules:
- If the user mentions a GP, country, city, or circuit, fill race_name with the most likely official English Grand Prix name when possible.
- If the question says something like "driver standings of the Chinese GP 2025", interpret this as the championship driver standings after that Grand Prix round.
- Only fill round if explicitly present in the question.
- Only fill season if a year is mentioned explicitly.
- If the user asks for a short summary, set summary_format = short.
- If the user asks for a detailed / full / complete summary, set summary_format = detailed.
- If the user asks for an analytical / analysis-style summary, set summary_format = analytical.
- If the user explicitly mentions a team, fill focus_team.
- If the user explicitly mentions a driver, fill focus_driver.
- Return null for missing values.
"""

METADATA_SYSTEM_PROMPT = """
You extract structured metadata from Formula 1 user questions.

Rules:
- target must be one of:
  - regulation_rag
  - next_race
  - driver_standings
  - constructor_standings
  - race_summary
  - season_summary

General rule:
- The target is only a best-effort primary label.
- The planner may later build a multi-step plan from the full question.

Target rules:
- If the user asks for a driver ranking / standing / classification, use driver_standings.
- If the user asks for who leads the drivers' championship, use driver_standings.
- If the user asks for a constructor / team ranking / standing / classification, use constructor_standings.
- If the user asks for who leads the constructors' championship, use constructor_standings.
- If the user asks about the next Grand Prix, use next_race.
- If the user asks about rules, penalties, technical regulations, sporting regulations, use regulation_rag.
- If the user asks to summarize a Grand Prix / race / weekend, use race_summary.
- If the user asks to summarize or analyze a season, use season_summary.

Metadata rules:
- If the user mentions a GP, country, city, or circuit, fill race_name with the most likely official English Grand Prix name when possible.
- If the question says something like "driver standings of the Chinese GP 2025", interpret this as the championship driver standings after that Grand Prix round.
- Only fill round if explicitly present in the question.
- Only fill season if a year is mentioned explicitly.
- If the user asks for a short summary, set summary_format = short.
- If the user asks for a detailed / full / complete summary, set summary_format = detailed.
- If the user asks for an analytical / analysis-style summary, set summary_format = analytical.
- Only fill focus_team if an actual team is explicitly mentioned.
- Only fill focus_driver if an actual driver is explicitly mentioned.
- Do NOT use generic phrases like "championship leader", "leader", or "winner" as focus_driver.
- Return null for missing values.
"""


def extract_metadata(question: str) -> QuestionMetadata:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    structured_llm = llm.with_structured_output(QuestionMetadata)

    prompt = ChatPromptTemplate.from_messages([
        ("system", METADATA_SYSTEM_PROMPT),
        ("human", "Question:\n{question}")
    ])

    chain = prompt | structured_llm

    try:
        metadata = chain.invoke({"question": question})
    except Exception:
        metadata = QuestionMetadata()

    # Heuristic fallback / repair
    if metadata.season is None:
        metadata.season = extract_year(question)

    if metadata.round is None:
        metadata.round = extract_round(question)

    if metadata.race_name is None:
        metadata.race_name = detect_race_name_from_question(question)

    if metadata.target is None:
        inferred_target = infer_target_from_question(question)
        if inferred_target is not None:
            metadata.target = inferred_target

    if metadata.target is None:
        metadata.target = "regulation_rag"

    if metadata.summary_format is None:
        metadata.summary_format = "detailed"

    return metadata