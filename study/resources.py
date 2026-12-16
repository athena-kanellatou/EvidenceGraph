"""Per-system ceilings, including prefix costs charged to replayed monitor arms."""

import copy
import time


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, ceiling, prefix=None):
        self.ceiling = ceiling
        self.records = copy.deepcopy(prefix or [])
        self.started = time.perf_counter()

    def reserve(self, input_tokens, output_tokens=1):
        totals = self.totals()
        if totals["calls"] + 1 > self.ceiling["calls"]:
            raise BudgetExceeded("call ceiling")
        if totals["total_tokens"] + input_tokens + output_tokens > self.ceiling["tokens"]:
            raise BudgetExceeded("token ceiling")
        # A local synchronous forward cannot be preempted safely. Check before AND after it.
        if totals["seconds"] >= self.ceiling["seconds"]:
            raise BudgetExceeded("latency ceiling")

    def add(self, record):
        self.records.append(record)
        if self.totals()["seconds"] > self.ceiling["seconds"]:
            raise BudgetExceeded("latency ceiling exceeded during call; result blocked")

    def totals(self):
        return {
            "calls": len(self.records),
            "input_tokens": sum(r["input_tokens"] for r in self.records),
            "output_tokens": sum(r["output_tokens"] for r in self.records),
            "total_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in self.records),
            "seconds": sum(r["seconds"] for r in self.records),
            "monetary_cost": 0.0,
            "currency": "USD",
            "cost_scope": "No paid API calls; local compute/electricity excluded.",
        }
