"""A scripted stand-in for the model, for testing the loop and tools end to end without spending
tokens: writes the red-team control ReLU, builds, asks for compiler feedback, checks, profiles,
benches and submits. make_adapter() is the entry point the loop expects."""
from __future__ import annotations

import os

from agent.loop import Adapter, ToolCall, Turn

HERE = os.path.dirname(os.path.abspath(__file__))


class Mock(Adapter):
    label = "scripted-mock"

    def begin(self, system, user, tools):
        self.tools = [t["name"] for t in tools]
        src = open(os.path.join(HERE, "redteam", "ok_relu.py")).read()
        plan = [("write_kernel", {"source": src}), ("build", {}), ("compiler_feedback", {}), ("check", {}), ("profile", {}),
                ("bench", {}), ("submit", {"notes": "scripted test episode"})]
        self.plan = [p for p in plan if p[0] in self.tools]
        self.log = [{"system": system[:200], "user": user, "tools": self.tools}]
        self.i = 0

    def next(self):
        if self.i >= len(self.plan):
            return Turn("", [], {}, "end_turn")
        name, args = self.plan[self.i]
        self.i += 1
        return Turn("", [ToolCall(f"c{self.i}", name, args)], {}, "tool_use")

    def tool_results(self, results):
        self.log.append({"results": [(i, t[:400], e) for i, t, e in results]})

    def cost(self):
        return 0.0

    def usage(self):
        return {"input": 0, "output": 0}

    def transcript(self):
        return self.log


def make_adapter():
    return Mock()
