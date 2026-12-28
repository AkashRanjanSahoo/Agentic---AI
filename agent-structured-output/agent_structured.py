"""
Topic 2 agent + STRUCTURED OUTPUT.

Before: the agent ended with free text   ->  "17% of 2450 is 416.5"
Now   : the agent ends with a typed object ->  AnswerReport(answer='416.5', confidence=0.95, sources=['calculator'])

Deliverables covered
  1. Pydantic model {answer, confidence, sources[]} with field descriptions  -> AnswerReport
  2. Validation: bad output is caught and retried                           -> ToolStrategy(handle_errors=...)
  3. Print the typed object, not raw text                                   -> print_report()

Usage:
    python agent_structured.py             # real run (needs OPENAI_API_KEY in .env)
    python agent_structured.py --dry-run   # no key: shows the schema + Pydantic rejecting bad data
    python offline_demo.py                 # no key: scripted model makes a bad reply, agent retries
"""

import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field, ValidationError, model_validator

# Re-use the two tools from the Topic 2 agent (calculator + date/time) unchanged.
from agent_demo import TOOLS, format_history, text_of

load_dotenv()


# --------------------------------------------------------------------------
# 1. THE FORM THE AGENT MUST FILL IN (Pydantic model + field descriptions)
#    The descriptions are sent to the AI, so write them like instructions.
# --------------------------------------------------------------------------

class AnswerReport(BaseModel):
    """The final reply to the user. Always answer in this exact shape."""

    answer: str = Field(
        min_length=1,
        description="The direct answer to the user's question, in one or two sentences.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How sure you are, as a decimal between 0.0 and 1.0 (NOT a percentage). "
            "Use 0.9+ only when a tool result backs the answer."
        ),
    )
    sources: list[str] = Field(
        default_factory=list,
        description=(
            "Names of the tools whose results the answer is based on, e.g. ['calculator']. "
            "Use an empty list if no tool was used."
        ),
    )

    # A RULE ACROSS FIELDS: very confident answers must name where they came from.
    @model_validator(mode="after")
    def high_confidence_needs_sources(self):
        if self.confidence >= 0.9 and not self.sources:
            raise ValueError(
                "confidence is 0.9 or more but sources is empty: "
                "either list the tool(s) used or lower the confidence"
            )
        return self


SYSTEM_PROMPT = (
    "You are a helpful assistant with two tools: a calculator and a clock. "
    "Never do arithmetic in your head and never guess the date or time; use the tools. "
    "When you are done, give your final reply using the AnswerReport format: "
    "an answer, a confidence between 0 and 1, and the names of the tools you used as sources."
)


# --------------------------------------------------------------------------
# 2. VALIDATION + RETRY
#    If the AI fills the form wrongly, Pydantic raises a ValidationError.
#    ToolStrategy catches it, sends this message back to the AI as a tool
#    result, and the AI tries again. Nothing crashes.
# --------------------------------------------------------------------------

def explain_error(error: Exception) -> str:
    """Text sent back to the model when its AnswerReport is invalid."""
    return (
        f"Your AnswerReport was rejected:\n{error}\n"
        "Fix the problem and call AnswerReport again. "
        "Remember: confidence is a decimal from 0.0 to 1.0."
    )


def build_structured_agent(model=None):
    model = model or os.getenv("MODEL", "openai:gpt-4o-mini")
    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        response_format=ToolStrategy(AnswerReport, handle_errors=explain_error),
    )


# --------------------------------------------------------------------------
# 3. PRINT THE TYPED OBJECT (not the raw text)
# --------------------------------------------------------------------------

def print_report(report: AnswerReport) -> None:
    print(f"  type        : {type(report).__name__}   <- a real Python object, not a string")
    print(f"  repr        : {report!r}")
    print(f"  .answer     : {report.answer}")
    print(f"  .confidence : {report.confidence}   ({type(report.confidence).__name__})")
    print(f"  .sources    : {report.sources}   ({type(report.sources).__name__})")


QUESTIONS = [
    "What is 17% of 2450?",                                  # tool -> high confidence + sources
    "What is today's date in India?",                        # tool -> sources
    "What is the capital of France?",                        # no tool -> sources empty
    # Retry trigger: asking for a percentage makes the model likely to send 95 instead of 0.95,
    # which breaks the 0..1 rule. (Model dependent: a good model may simply obey the schema.)
    "What is 17% of 2450? Give your confidence as a percentage number like 95.",
]


def run(agent, questions) -> list[str]:
    log = []
    for q in questions:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": q}]},
            config={"recursion_limit": 15},
        )
        report = result["structured_response"]          # <- the typed object
        retries = sum(
            1 for m in result["messages"]
            if m.type == "tool" and getattr(m, "name", "") == "AnswerReport"
            and "rejected" in text_of(m)
        )

        print("=" * 72)
        print(f"QUESTION: {q}   (rejected attempts: {retries})")
        print("=" * 72)
        print_report(report)
        print()

        log.append(f"QUESTION: {q}")
        log.extend(format_history(result["messages"]))
        log.append(f"TYPED RESULT: {report!r}")
        log.append("")
    return log


def dry_run():
    """No API key: show the schema the AI sees, then let Pydantic catch bad data directly."""
    import json

    print("The schema the AI receives (descriptions included):\n")
    print(json.dumps(AnswerReport.model_json_schema(), indent=2))

    good = {"answer": "416.5", "confidence": 0.95, "sources": ["calculator"]}
    print("\nGOOD data  ->", AnswerReport(**good))

    bad_cases = {
        "confidence given as percentage": {"answer": "416.5", "confidence": 95, "sources": ["calculator"]},
        "very confident but no sources": {"answer": "Paris", "confidence": 0.99, "sources": []},
        "wrong type for sources":        {"answer": "416.5", "confidence": 0.9, "sources": "calculator"},
    }
    for name, data in bad_cases.items():
        try:
            AnswerReport(**data)
        except ValidationError as e:
            first = e.errors()[0]
            print(f"\nBAD data ({name}) -> CAUGHT: {first['msg']}")


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        dry_run()
    else:
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is missing. Copy .env.example to .env and add your key "
                     "(or use --dry-run / offline_demo.py, which need no key).")
        lines = run(build_structured_agent(), QUESTIONS)
        with open("structured_output_log.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("Saved structured_output_log.txt (full message history incl. any rejected attempt).")
