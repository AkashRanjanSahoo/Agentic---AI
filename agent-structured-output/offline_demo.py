"""
OFFLINE DEMO (no API key): one bad reply is caught and retried.

A real model usually fills the form correctly, so it is hard to show a failure on demand.
Here a scripted "model" follows a fixed plan instead, so the failure is guaranteed:

    attempt 1: calls the calculator                          (normal tool call)
    attempt 2: AnswerReport(confidence=95 ...)               (BAD: must be 0..1)  -> rejected
    attempt 3: AnswerReport(confidence=0.95 ...)             (GOOD)               -> accepted

Everything else (create_agent, ToolStrategy, Pydantic validation, the retry loop) is the REAL code.
Run:  python offline_demo.py
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_demo import format_history
from agent_structured import AnswerReport, build_structured_agent, print_report


class ScriptedModel(BaseChatModel):
    """A fake chat model that returns pre-written replies, one per call."""

    script: list = []
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self                      # tools are ignored: the script decides everything

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.script[self.step]
        self.step += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


script = [
    call("calculator", {"expression": "0.17 * 2450"}, "call_1"),
    call("AnswerReport", {"answer": "17% of 2450 is 416.5", "confidence": 95, "sources": ["calculator"]}, "call_2"),
    call("AnswerReport", {"answer": "17% of 2450 is 416.5", "confidence": 0.95, "sources": ["calculator"]}, "call_3"),
]

agent = build_structured_agent(model=ScriptedModel(script=script))
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What is 17% of 2450?"}]},
    config={"recursion_limit": 15},
)

print("MESSAGE HISTORY (watch the rejected attempt and the retry):\n")
for line in format_history(result["messages"]):
    print(line)

print("\nFINAL TYPED OBJECT:")
print_report(result["structured_response"])
assert isinstance(result["structured_response"], AnswerReport)
print("\nOK: bad output (confidence=95) was caught, sent back, and the retry succeeded.")
