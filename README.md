# agentkit

**A tool-using agent you can actually inspect: typed tools, a visible plan-act-observe trace, approval gates on side effects, and budgets the runtime enforces.**

Most agent demos hand you a final answer and hide everything that produced it. That is fine for a
screenshot and useless the moment an agent does something you did not expect — because you cannot
see *what* it did, *with what arguments*, or *why it stopped*. And almost none of them answer the
question anyone shipping an agent has to answer first: what stops it doing something irreversible?

```bash
git clone https://github.com/MABD001/agentkit && cd agentkit
make install && make run     # then open http://localhost:8000
```

Runs entirely offline. No API key, no network.

![The agent trace](docs/trace.jpg)

*One run, top to bottom: the agent works out it needs the order total, writes the SQL, reads the
result, decides a refund is warranted — and stops, because `issue_refund` has side effects.*

---

## The three things that make it operable

### 1. Side effects stop and wait for a human

When the agent picks a tool marked `requires_approval`, the run **suspends**. Nothing has executed.
The exact arguments are returned to the caller and shown in the console:

![The approval gate](docs/approval-gate.jpg)

A separate call resumes it:

```bash
curl -s localhost:8000/api/approve \
  -H 'content-type: application/json' \
  -d '{"run_id":"4f655b710b81","approved":false,"note":"Manager review required"}'
```

Suspend-and-resume rather than a blocking callback, because an approval might take a day, needs to
survive a process restart, and should be recorded. A denial is fed back to the agent as an
observation, so it can explain itself or take a different route rather than crashing.

### 2. Budgets are enforced by the runtime, not requested of the model

Steps, tokens and wall-clock are all capped. Asking a model nicely to stop is not a control; a
`while` loop that refuses to continue is. A budget stop is recorded in the trace as a step, so a
truncated run is obviously truncated rather than mysteriously short.

```python
Settings(max_steps=8, max_tokens=20_000, max_seconds=60, max_tool_retries=2)
```

Steps already taken count against the budget when a run resumes, so an approval cannot be used to
reset it.

### 3. Every decision is a typed step

`thought · tool_call · observation · approval_request · approval_decision · answer · error · budget`

The trace is data, not log lines — which is what lets the console render it, tests assert on it, and
a failed run be replayed.

---

## Tools

Tools declare a Pydantic argument schema, whether they cause side effects, and how to run. Arguments
are validated *before* the tool executes, and a validation failure becomes an observation the agent
can read and correct — models get an argument name wrong far more often than they pick the wrong tool.

| Tool | Shape | Notable |
|---|---|---|
| `sql_query` | read-only query | SQLite opened **read-only at the driver**, plus a single-SELECT allow-list. Prompting a model not to write is not a security control. |
| `calculator` | pure computation | An **AST walk, not `eval`**. Models are unreliable at arithmetic and reliable at emitting a string, so the model writes the expression and something deterministic evaluates it. |
| `file_search` | read-only lookup | Substring search over a fixed knowledge directory. |
| `http_get` | network egress | **Host allow-list set by the operator**, not the model. Egress is the classic exfiltration path: convince the model to put data in a query string and call out. |
| `issue_refund` | **side effect** | `requires_approval = True`. Cannot be reached any other way. |

Adding one is a subclass:

```python
class SendEmailTool(Tool):
    name = "send_email"
    description = "Send an email to a customer."
    schema = SendEmailArgs
    requires_approval = True          # the runtime will now gate it

    async def run(self, arguments: SendEmailArgs) -> ToolResult:
        ...
```

---

## Why it runs with no API key

`PROVIDER=scripted` is the default, and `ScriptedModel` is a small rule-based planner rather than a
canned transcript. It reads the question and the observations so far and genuinely decides what to
do next, so the loop, the budgets, the approval gate, the retries and the trace are all exercised.

That matters more here than in most projects. Agent behaviour is notoriously hard to test because
the same prompt produces a different plan on every run; a deterministic planner means the same
question always produces the same trace, so a regression in the *runtime* shows up as a failing
assertion instead of a flaky one.

```bash
export PROVIDER=openai OPENAI_API_KEY=sk-...   # native tool calling
make run
```

The runtime is unchanged either way — `OpenAiAgentModel` returns the same `Decision` type.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/run` | Run the agent; returns the full trace, or suspends for approval |
| `POST` | `/api/approve` | Resume a suspended run with a decision |
| `GET` | `/api/status` | Provider, registered tools, active budgets |
| `GET` | `/docs` | OpenAPI |

```json
{
  "run_id": "4f655b710b81",
  "completed": false,
  "awaiting_approval": {
    "tool": "issue_refund",
    "arguments": { "order_id": "ORD-1004", "amount": 612.25, "reason": "Customer refund request" }
  },
  "steps": [
    { "kind": "thought",    "content": "I need the order total for ORD-1004 before refunding." },
    { "kind": "tool_call",  "tool": "sql_query", "arguments": { "query": "SELECT …" } },
    { "kind": "observation","tool": "sql_query", "content": "ORD-1004 | Harlow Joinery | 612.25", "elapsed_ms": 2.11 },
    { "kind": "approval_request", "tool": "issue_refund" }
  ],
  "tokens_used": 51,
  "elapsed_ms": 6.25
}
```

---

## Tests

36, focused on the behaviour that matters rather than on coverage:

| Area | What is asserted |
|---|---|
| Approval gate | The side effect does **not** execute before approval; approving runs it; denying leaves it un-run and feeds the denial back |
| Budgets | A deliberately looping model is stopped by the step budget and by the token budget, and the stop is recorded |
| Tool safety | `eval`-style expressions rejected; SQL writes and stacked statements rejected; the connection is read-only even if the allow-list were bypassed; the HTTP allow-list holds |
| Validation | Bad and missing arguments become observations, not exceptions |
| Determinism | The same question produces the same trace |
| Recovery | An unknown tool name is recoverable, and the agent is told what does exist |

```bash
make test    # 36 tests, no API key, under a second
make lint
```

---

## Layout

```
agentkit/
  runtime.py        the loop: budgets, approval suspend/resume, retries
  trace.py          typed steps and run results
  tools/base.py     the Tool contract and registry
  tools/builtin.py  sql · calculator · file search · http · refund
  providers/        scripted (offline) · openai (native tool calling)
  api.py            FastAPI surface
ui/                 trace console
tests/              deterministic, offline
```

---

## License

MIT — see [LICENSE](LICENSE).

Built by [Muhammad Abdullah](https://github.com/MABD001) · [LinkedIn](https://www.linkedin.com/in/mabdse)
