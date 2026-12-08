# harness

A minimal **JAZ-style `invoke` agent loop** implemented in Python on top of [Pydantic AI](https://ai.pydantic.dev/).

This repo implements the core ideas from [*Harness as a Language: A Minimalist Agent Framework With Maximal Expressivity*](https://arxiv.org/abs/2609.26891) (Li et al., 2026 / JAZ):

1. **Recursive subagents by default** — the model writes Python that may call `invoke(...)` as an ordinary function.
2. **Everything is a live variable** — prompts, tools, data, and the REPL `__history__` are bound in the code environment.

Pydantic AI supplies the model layer (`openai:…`, `anthropic:…`, etc.). Harness supplies the language-level `invoke` loop, REPL, dynamic `scope`, and hooks.

> Not affiliated with the JAZ authors or Pydantic. See the official JAZ code at [jaz-lang/jaz](https://github.com/jaz-lang/jaz) and [pydantic-ai-harness](https://pypi.org/project/pydantic-ai-harness/) for the production ecosystems.

## Install

```bash
pip install -e ".[dev]"
```

Set a provider key the same way Pydantic AI expects, e.g. `OPENAI_API_KEY`.

## Quick start

```python
from harness import configure, invoke
from harness.hooks import ReturnType

configure(model="openai:gpt-4.1-mini")

total = invoke(
    ReturnType(int),
    task="Return the sum of the numbers",
    numbers=[1, 2, 3],
)
```

Every input is a **keyword** argument (including the prompt). Positional args are hooks / `ConfigOverride`.

### Dynamic scope

```python
from harness import invoke, scope

def web_search(q: str) -> str: ...

with scope(web_search=web_search):
    invoke(task="Find 10 agent-framework papers using subagents.")
```

Scoped names propagate to nested sub-invokes.

### Hooks

```python
from harness.hooks import BudgetPool, IterationLimit, PrintLogger, ReturnType, ValidateReturn

with BudgetPool(max_cost_usd=1.0), PrintLogger():
    invoke(
        ReturnType(dict),
        ValidateReturn(lambda d: "total" in d),
        IterationLimit(max_steps=25),
        question="What is ...?",
    )
```

Built-ins: `PrintLogger`, `FileLogger`, `BudgetPool`, `TokenBudget`, `IterationLimit`, `RecursionLimit`, `ReturnType`, `ValidateReturn`, `ValidateREPLCode`, `TrajectoryRecorder`, `ContextWindowWarning`.

Scoped hooks (used as `with Hook():`) apply to nested sub-invokes; positional hooks are local to one call.

## How it maps to the paper

| Paper idea | This repo |
| --- | --- |
| Functional / REPL `invoke` | `harness.invoke` / `ainvoke` |
| Inputs as REPL variables | kwargs bound in `PythonREPL` |
| `__history__` as a variable | live list of step records |
| Recursive sub-invokes | `invoke` injected into the REPL |
| `scope` dynamic scoping | `harness.scope` (contextvars) |
| Hooks | `harness.hooks` |
| Model backend | Pydantic AI `infer_model` / `Model` |

## Vercel AI Gateway

```python
from harness import configure, invoke, vercel_model

configure(model=vercel_model("openai/gpt-6.1-terra"))
```

Requires `AI_GATEWAY_API_KEY`. See `examples/gateway_terra.py`, `examples/complex_gateway.py`, and `examples/nextjs_fullstack_sonnet.py` (Claude Sonnet 5.5 builds a Next.js App Router task board with nested `invoke`s, filesystem tools, and `npm run build`).

## Trajectories

```python
result = invoke(..., return_result=True)
result.value
result.trajectory.steps
result.trajectory.total_tokens
```

## Testing without an API key

```python
from harness import configure, invoke
from harness.llm import ScriptedModel

configure(model=ScriptedModel(responses=["return sum(numbers)"]))
assert invoke(numbers=[1, 2, 3]) == 6
```

```bash
pytest
```

## Layout

```
src/harness/
  invoke.py      # agent loop
  repl.py        # Python REPL + __history__
  llm.py         # Pydantic AI bridge + ScriptedModel
  gateway.py     # Vercel AI Gateway helper
  protocol.py    # CodeOnly prompts / code extraction
  result.py      # InvokeResult / Trajectory
  hooks/         # observability & constraints
  scope.py       # dynamic scoping
  config.py      # configure / ConfigOverride
examples/
tests/
```

## Citation

```bibtex
@article{li2026jaz,
  title={Harness as a Language: A Minimalist Agent Framework With Maximal Expressivity},
  author={Li, Zhening and Liu, Joshua and Vukelic, Mateja and Shen, Nicole and Lall, Supriya and Thakur, Amitayush and Zhang, Alex and Khattab, Omar and Light, Jonathan and Solar-Lezama, Armando},
  journal={arXiv preprint arXiv:2609.26891},
  year={2026}
}
```

## License

MIT
