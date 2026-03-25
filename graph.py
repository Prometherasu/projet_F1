from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from planner import build_plan
from executor import execute_plan

load_dotenv()


FINAL_ANSWER_SYSTEM_PROMPT = """
You are an F1 assistant.

Your task is to answer the user's question using ONLY the execution results provided.
Do not invent missing facts.
If some information is missing, say so clearly.
Reply in the same language as the user's question.
"""


def format_step_results(step_results: list) -> str:
    parts = []

    for result in step_results:
        parts.append(
            f"Step {result['step']} | Action: {result['action']}\n"
            f"Output:\n{result['output']}"
        )

    return "\n\n".join(parts)


def collect_rag_sources(step_results: list) -> list:
    all_sources = []

    for result in step_results:
        sources = result.get("sources", [])
        if sources:
            all_sources.extend(sources)

    return all_sources


def generate_final_answer(question: str, plan_data: dict, step_results: list) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", FINAL_ANSWER_SYSTEM_PROMPT),
        (
            "human",
            "User question:\n{question}\n\n"
            "Metadata:\n{metadata}\n\n"
            "Plan:\n{plan}\n\n"
            "Execution results:\n{results}\n\n"
            "Write the final answer."
        )
    ])

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "question": question,
        "metadata": str(plan_data.get("metadata", {})),
        "plan": str(plan_data.get("plan", [])),
        "results": format_step_results(step_results)
    })


def run_graph(question: str) -> dict:
    state = {
        "question": question,
        "metadata": {},
        "plan": [],
        "step_results": [],
        "sources": [],
        "final_answer": None
    }

    plan_data = build_plan(question)
    state["metadata"] = plan_data.get("metadata", {})
    state["plan"] = plan_data.get("plan", [])

    step_results = execute_plan(plan_data, question)
    state["step_results"] = step_results

    state["sources"] = collect_rag_sources(step_results)

    state["final_answer"] = generate_final_answer(
        question=question,
        plan_data=plan_data,
        step_results=step_results
    )

    return state