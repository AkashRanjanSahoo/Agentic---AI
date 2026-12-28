"""
Simple agent demo: create_agent with two tools (calculator, current date/time).

Flow:  input -> model decides -> tool call -> result -> answer
The script prints the whole message history so you can SEE the tool call.

Usage:
    python agent_demo.py             # runs the agent (needs an API key in .env)
    python agent_demo.py --dry-run   # no API key: shows the tools and tests them directly
"""

import ast
import operator
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()


# --------------------------------------------------------------------------
# TOOLS: ordinary Python functions. The docstring is the label the AI reads;
# the type hints are the "order form" for its inputs.
# --------------------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node):
    """Evaluate a maths expression without using eval() (which is unsafe)."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _safe_eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a maths expression such as '0.17 * 2450' or '(12 + 8) / 4'.
    Supports + - * / // % ** and parentheses. Convert percentages to decimals first.

    Args:
        expression: The maths expression to evaluate.
    """
    try:
        result = _safe_eval(ast.parse(expression.strip(), mode="eval"))
        if isinstance(result, float):
            result = round(result, 10)  # hides float noise like 416.50000000000006
        return str(result)
    except Exception as e:  # return the error as text so the model can retry
        return f"Error: could not evaluate '{expression}' ({e})"


@tool
def get_current_datetime(timezone: str = "UTC") -> str:
    """Get the current date and time in a given timezone.

    Args:
        timezone: An IANA timezone name such as 'UTC', 'Asia/Kolkata' or 'America/New_York'.
    """
    try:
        now = datetime.now(ZoneInfo(timezone))
        return now.strftime("%A, %d %B %Y, %H:%M:%S %Z")
    except Exception as e:
        return f"Error: unknown timezone '{timezone}' ({e})"


TOOLS = [calculator, get_current_datetime]

SYSTEM_PROMPT = (
    "You are a helpful assistant with two tools: a calculator and a clock. "
    "Never do arithmetic in your head and never guess the date or time; "
    "use the tools for those. If no tool is needed, just answer directly. "
    "Be concise."
)

# Questions chosen so the agent takes a DIFFERENT path each time.
QUESTIONS = [
    "Say hello in one short sentence.",                                  # no tool
    "What is 17% of 2450?",                                              # calculator
    "What time is it in Tokyo right now?",                               # date/time tool
    "What is today's date in India, and what is 365 * 24 * 60?",         # both tools
]


# --------------------------------------------------------------------------
# Build and run the agent
# --------------------------------------------------------------------------

def build_agent(model=None):
    """create_agent = the model + tools + system prompt, with the loop built in."""
    model = model or os.getenv("MODEL", "openai:gpt-4o-mini")
    return create_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def text_of(message) -> str:
    """Get the plain text of a message, whatever the provider's format."""
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = message.content
    return content if isinstance(content, str) else str(content)


def format_history(messages) -> list[str]:
    """Turn the message list into readable lines. This is where the tool call shows up."""
    lines = []
    for i, m in enumerate(messages, start=1):
        if m.type == "human":
            lines.append(f"[{i}] HUMAN : {text_of(m)}")
        elif m.type == "ai" and getattr(m, "tool_calls", None):
            for call in m.tool_calls:
                lines.append(
                    f"[{i}] AI    : >>> TOOL CALL: {call['name']}({call['args']})  id={call['id']}"
                )
        elif m.type == "ai":
            lines.append(f"[{i}] AI    : {text_of(m)}")
        elif m.type == "tool":
            lines.append(f"[{i}] TOOL  : result from {m.name} = {text_of(m)}  (id={m.tool_call_id})")
        else:
            lines.append(f"[{i}] {m.type.upper():<6}: {text_of(m)}")
    return lines


def run(agent, questions) -> list[str]:
    report = ["FLOW: input -> model decides -> tool call -> result -> answer", ""]
    for q in questions:
        # recursion_limit is a safety brake so a confused agent cannot loop for ages
        result = agent.invoke(
            {"messages": [{"role": "user", "content": q}]},
            config={"recursion_limit": 10},
        )
        n_calls = sum(len(getattr(m, "tool_calls", None) or []) for m in result["messages"])
        report.append("=" * 72)
        report.append(f"QUESTION: {q}   (tool calls made: {n_calls})")
        report.append("=" * 72)
        report.extend(format_history(result["messages"]))
        report.append("")
    return report


def dry_run():
    """No API key needed: show what the model is told about each tool, then test them."""
    print("What the model sees about each tool:\n")
    for t in TOOLS:
        print(f"- name       : {t.name}")
        print(f"  description: {t.description.splitlines()[0]}")
        print(f"  inputs     : {t.args}\n")

    print("Calling the tools directly (no AI involved):")
    print("  calculator('0.17 * 2450')        ->", calculator.invoke({"expression": "0.17 * 2450"}))
    print("  calculator('2 ** 10 + 5')        ->", calculator.invoke({"expression": "2 ** 10 + 5"}))
    print("  calculator('__import__(\"os\")')   ->", calculator.invoke({"expression": '__import__("os")'}))
    print("  get_current_datetime('Asia/Tokyo') ->", get_current_datetime.invoke({"timezone": "Asia/Tokyo"}))
    print("  get_current_datetime('Mars/Base')  ->", get_current_datetime.invoke({"timezone": "Mars/Base"}))


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        dry_run()
    else:
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is missing. Copy .env.example to .env and add your key "
                     "(or run with --dry-run to test the tools without a key).")
        lines = run(build_agent(), QUESTIONS)
        print("\n".join(lines))
        with open("message_history.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("Saved message_history.txt. Paste a few of these into README.md as evidence.")
