"""
Prompt exercise: PromptTemplate, ChatPromptTemplate, and the same task done
three ways (zero-shot, role prompt, few-shot).

Task: classify customer-support tickets into one of four categories.

Usage:
    python prompt_exercise.py             # calls the model, writes results.md
    python prompt_exercise.py --dry-run   # only prints the filled-in prompts (no API key needed)
"""

import json
import os
import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    PromptTemplate,
)

load_dotenv()

CATEGORIES = "Billing, Technical, Shipping, Other"

# The same test tickets are used for all three approaches.
TICKETS = [
    "I was charged twice for my order this month.",
    "The app crashes every time I open the settings page.",
    "My package says delivered but I never received it.",
    "Do you have a store near Pune?",
    "I can't log in, and I also want a refund for this month.",  # ambiguous on purpose
]


# --------------------------------------------------------------------------
# PART 1: the two kinds of template (the basic building blocks)
# --------------------------------------------------------------------------

# 1a. PromptTemplate: one block of text with {blanks}
plain_template = PromptTemplate.from_template(
    "Classify this support ticket into one of these categories: {categories}.\n"
    "Ticket: {ticket}"
)

# 1b. ChatPromptTemplate: a list of messages, here system + human
chat_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant for {company}."),
        ("human", "Ticket: {ticket}"),
    ]
)


# --------------------------------------------------------------------------
# PART 2: the same task, three ways
# --------------------------------------------------------------------------

# Way 1: ZERO-SHOT. Just the task. No role, no examples.
zero_shot_prompt = PromptTemplate.from_template(
    "Classify this support ticket into one of these categories: {categories}.\n"
    "Ticket: {ticket}"
)

# Way 2: ROLE PROMPT. Same task, but the AI is given a job title and rules.
role_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior customer-support triage specialist. "
            "You read tickets quickly and route them to the right team. "
            "Be precise and consistent.",
        ),
        (
            "human",
            "Classify this support ticket into one of these categories: {categories}.\n"
            "Ticket: {ticket}",
        ),
    ]
)

# Way 3: FEW-SHOT. Same task, plus worked examples (human question, ai answer).
examples = [
    {"ticket": "My card was charged but I never got an invoice.", "category": "Billing"},
    {"ticket": "The website shows a blank page after I sign in.", "category": "Technical"},
    {"ticket": "My parcel has been stuck in transit for 9 days.", "category": "Shipping"},
    {"ticket": "Can I speak to someone about a partnership?", "category": "Other"},
]

example_prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{ticket}"),
        ("ai", "{category}"),
    ]
)

few_shot_block = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

few_shot_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify each support ticket into one of: {categories}. "
            "Reply with the category only.",
        ),
        few_shot_block,  # the examples are inserted here
        ("human", "{ticket}"),
    ]
)

APPROACHES = {
    "Zero-shot": zero_shot_prompt,
    "Role prompt": role_prompt,
    "Few-shot": few_shot_prompt,
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def show_prompts():
    """Print what each template looks like once its blanks are filled in."""
    print("=" * 70)
    print("PART 1: the two template types")
    print("=" * 70)
    print("\n--- PromptTemplate ---")
    print(plain_template.format(categories=CATEGORIES, ticket=TICKETS[0]))
    print("\n--- ChatPromptTemplate (system + human) ---")
    for m in chat_template.format_messages(company="BookNest", ticket=TICKETS[0]):
        print(f"{m.type.upper():>7}: {m.content}")

    print("\n" + "=" * 70)
    print("PART 2: the same task, three ways (filled in for the first ticket)")
    print("=" * 70)
    for name, prompt in APPROACHES.items():
        print(f"\n--- {name} ---")
        value = prompt.invoke({"categories": CATEGORIES, "ticket": TICKETS[0]})
        for m in value.to_messages():
            print(f"{m.type.upper():>7}: {m.content}")


def clean(text: str) -> str:
    """Make model output safe for a Markdown table cell."""
    return text.strip().replace("|", "\\|").replace("\n", "<br>")


def run_all():
    from langchain_openai import ChatOpenAI

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is missing. Copy .env.example to .env and add your key.")

    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)  # temperature 0 = repeatable results

    chains = {name: prompt | llm | StrOutputParser() for name, prompt in APPROACHES.items()}

    results = []
    for ticket in TICKETS:
        row = {"ticket": ticket}
        for name, chain in chains.items():
            row[name] = chain.invoke({"categories": CATEGORIES, "ticket": ticket})
        results.append(row)
        print(f"done: {ticket}")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    names = list(APPROACHES)
    lines = [
        f"Model: `{model_name}` (temperature 0)",
        "",
        "| Ticket | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for row in results:
        cells = [clean(row[n]) for n in names]
        lines.append(f"| {clean(row['ticket'])} | " + " | ".join(cells) + " |")

    with open("results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print("\nSaved results.md and results.json. Paste the table into README.md.")


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        show_prompts()
    else:
        show_prompts()
        run_all()
