# Simple Agent Demo: `create_agent` with a calculator and a clock

An agent is a model that calls tools in a loop until the task is done. This demo builds one with two tools and prints the full message history so the tool call is visible.

## What is in this project

| Deliverable | Where |
|---|---|
| `create_agent` with 1 to 2 tools | `build_agent()` in `agent_demo.py`, with `calculator` and `get_current_datetime` |
| Flow: input, model decides, tool call, result, answer | `run()` asks 4 questions that take different paths |
| Print the message history to show the tool call | `format_history()` prints every message; the tool call appears as `>>> TOOL CALL` |
| 5-line note | Section at the bottom of this file |

## The flow

```
HUMAN  : What is 17% of 2450?
AI     : >>> TOOL CALL: calculator({'expression': '0.17 * 2450'})     <- model decides
TOOL   : result from calculator = 416.5                               <- tool runs, result returns
AI     : 17% of 2450 is 416.5.                                        <- final answer
```

The four test questions are chosen so the agent takes a different route each time:

| Question | Expected route |
|---|---|
| "Say hello in one short sentence." | No tool, direct answer |
| "What is 17% of 2450?" | Calculator |
| "What time is it in Tokyo right now?" | Date/time tool |
| "What is today's date in India, and what is 365 * 24 * 60?" | Both tools |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env   (then add your key)

python agent_demo.py --dry-run     # no API key needed: shows the tools and tests them directly
python agent_demo.py               # runs the agent, prints the history, saves message_history.txt
```

## Real output

> Run the script, then paste 2 or 3 of the history blocks from `message_history.txt` here
> (include one with a tool call and one without).

<!-- PASTE OUTPUT HERE -->

## Note: agent vs prompt vs workflow (5 lines)

> DRAFT using this demo as the example. Check line 4 against your real output and reword everything in your own voice.

1. **Prompt:** one instruction to the model, which answers from what it already knows, so "What is 17% of 2450?" is a guess I can't verify.
2. **Workflow:** I write the steps in code (always run the calculator, then phrase the answer), which is predictable but only handles the path I planned.
3. **Agent:** the model decides at run time whether to call the calculator, the clock, both, or neither, and loops until the job is done.
4. **In my demo:** "Say hello" used zero tool calls while "today's date and 365 * 24 * 60" used two, with the same code and different paths.
5. **When to use which:** prompt for simple one-step tasks, workflow for fixed multi-step jobs, agent when the steps can't be known in advance, accepting extra cost and the need for limits like `recursion_limit`.
