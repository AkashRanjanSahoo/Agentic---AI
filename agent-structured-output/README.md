# Topic 3: Structured output on the Topic 2 agent

The Topic 2 agent (calculator + clock) used to end with free text. Now it ends with a typed object:

    AnswerReport(answer='17% of 2450 is 416.5', confidence=0.95, sources=['calculator'])

## Deliverable map

| Deliverable | Where |
|---|---|
| Pydantic model `{answer, confidence, sources[]}` with field descriptions | `AnswerReport` in `agent_structured.py` |
| 1 case where bad output is caught and retried | `offline_demo.py` (guaranteed) and question 4 of the real run (model dependent) |
| Print the typed object, not raw text | `print_report()` in `agent_structured.py` |

## How it works

1. `response_format=ToolStrategy(AnswerReport, handle_errors=explain_error)` gives the agent a final "form" to fill in.
2. Pydantic checks the form: `confidence` must be 0 to 1, and a confidence of 0.9 or more must list `sources`.
3. If the check fails, `explain_error` sends the error back to the model as a tool result and it tries again.
4. The result is read from `result["structured_response"]`, which is an `AnswerReport` object, not a string.

## Run it

    pip install -r requirements.txt
    python agent_structured.py --dry-run   # no key: schema + Pydantic catching bad data
    python offline_demo.py                 # no key: scripted bad reply -> rejected -> retried
    copy .env.example .env                 # then add your OPENAI_API_KEY
    python agent_structured.py             # real run, saves structured_output_log.txt

## Evidence: bad output caught and retried (from `offline_demo.py`)

    [4] AI    : >>> TOOL CALL: AnswerReport({'answer': '17% of 2450 is 416.5', 'confidence': 95, 'sources': ['calculator']})
    [5] TOOL  : Your AnswerReport was rejected:
                ... confidence  Input should be less than or equal to 1 [input_value=95]
                Fix the problem and call AnswerReport again...
    [6] AI    : >>> TOOL CALL: AnswerReport({'answer': '17% of 2450 is 416.5', 'confidence': 0.95, 'sources': ['calculator']})
    [7] TOOL  : Returning structured response: answer='17% of 2450 is 416.5' confidence=0.95 sources=['calculator']

    FINAL TYPED OBJECT:
      type        : AnswerReport   <- a real Python object, not a string
      .answer     : 17% of 2450 is 416.5
      .confidence : 0.95   (float)
      .sources    : ['calculator']   (list)

Note: `offline_demo.py` uses a scripted fake model so the failure is guaranteed. The agent, the validation
and the retry loop are the real code.

## Real run output

(Paste your own output from `python agent_structured.py` here.)

## Caveat

`confidence` is a number the model reports about itself. It is a hint, not a measured probability.

## Push to Git

    git add agent-structured-output
    git commit -m "Add structured output to agent"
    git push
