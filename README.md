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

## T3 Code / ACP

Harness also ships an [Agent Client Protocol](https://agentclientprotocol.com/) (ACP v1) stdio server, so it can be registered in T3 Code as a **Custom ACP** provider.

```bash
pip install -e ".[dev]"   # from a checkout
# pip install harness     # once published
```

In T3 Code: **Settings → Providers → Add provider → Custom ACP**.

| Field | Value |
| --- | --- |
| Agent executable | `harness-acp` (or `python -m harness.acp`) |
| Arguments | none |

Then set environment variables on the provider card. `HARNESS_MODEL` is required; add the provider key the model needs:

```bash
HARNESS_MODEL=openai:gpt-4.1-mini
OPENAI_API_KEY=sk-...
```

```bash
HARNESS_MODEL=gateway:anthropic/claude-sonnet-4.5
AI_GATEWAY_API_KEY=...
```

`HARNESS_MODEL` is still required — `HARNESS_MODELS` only **adds** choices to the picker's list (it is a superset; the default stays `HARNESS_MODEL`):

```bash
HARNESS_MODEL=openai:gpt-4.1-mini
HARNESS_MODELS=openai:gpt-4.1-mini,anthropic:claude-sonnet-4.5
```

`gateway:<provider/model>` goes through the Vercel AI Gateway helper; `scripted` exists only for tests.

| Variable | Required | Meaning |
| --- | --- | --- |
| `HARNESS_MODEL` | yes | Default model spec used for the session |
| `HARNESS_MODELS` | no | Comma-separated specs added to the model picker (does not replace `HARNESS_MODEL`) |
| `HARNESS_MAX_STEPS` | no | Step cap per prompt (default 30) |
| `HARNESS_RECURSION` | no | `0` / `false` disables the recursive `invoke` tool |
| `HARNESS_EXEC_TIMEOUT` | no | Best-effort per-cell timeout in seconds (default: no timeout; see caveat below) |
| `HARNESS_SESSION_DIR` | no | Where conversation history is persisted for `session/resume` (default `~/.harness/sessions`) |
| `HARNESS_LOG_DIR` | no | Where per-session JSONL traces are written (default `~/.harness/logs/acp`) |
| `HARNESS_SHELL` | no | Shell for `run_command`: `bash`, `sh`, `pwsh`, `powershell`, `cmd`, or an absolute executable (default: Git Bash, then PowerShell, then `cmd` on Windows; `bash`, then `/bin/sh` elsewhere) |
| `T3_USERDATA_DIR` | no | T3 userdata dir whose `attachments/` subdir may be read for `[Attached image …]` placeholders (default `~/.t3/userdata`) |
| `HARNESS_SCRIPT` | no | Test-only JSON array for `ScriptedModel` |

Caveat for `HARNESS_EXEC_TIMEOUT`: the T3 provider card does not set it. A timed cell runs in a **daemon** thread with copied contextvars (so nested `invoke` keeps the session model and hooks), and the caller stops waiting at the timeout. Python cannot forcibly interrupt a running thread, so an overrunning cell keeps executing in the background — it will not block process exit, and anything it still does (writes, prints) may land after the timeout. `run_command` is separately cancellable and bounded; treat `HARNESS_EXEC_TIMEOUT` as best-effort for side effects.

**In the session.** T3 shows a `model` picker and a `max_steps` session option, tool-call cards, and ACP permission prompts. Each prompt runs a fresh `invoke` REPL with the prior turns passed as `conversation_history`.

**Streaming.** Model output is streamed while a step is in flight: a cheap `Model step N…` heartbeat arrives at the start of every step, then the model's reasoning/code is streamed as `agent_thought_chunk` updates. The Vercel AI Gateway streams over OpenAI-compatible **SSE** (`POST /chat/completions` with `"stream": true`), and Pydantic AI models stream through `model_request_stream_sync`; models that don't implement streaming (custom `Model` subclasses) automatically fall back to the non-streaming request. Deltas are coalesced aggressively — one update per ~1 s or ~2000 chars, capped at ~8000 streamed chars per step — so per-token updates never flood the ACP pipe or T3's session view. A reasoning-only reply (content empty, reasoning present) is promoted to the completion content instead of failing. `session/cancel` aborts mid-stream: the chunk callback raises and the HTTP stream closes promptly. If the Gateway rejects `stream: true` before any chunk, the request falls back to the non-streaming call; once chunks have been sent, errors surface instead of duplicating output. `HARNESS_STREAM=1` makes the test-only `scripted` model emit chunks.

**Tools.** ACP sessions bind `read_file`, `write_file`, `list_dir`, and `run_command`. Tool file paths are resolved and validated inside the session `cwd`; `run_command` is permission-gated but runs an unsandboxed shell in that `cwd`. Reads and listings are reported as read tool calls; writes and commands ask for permission (`session/request_permission`) before running. `run_command` is non-interactive — the child's stdin is closed, so a command can never consume the ACP JSON-RPC stream — writes output to temp files (a background grandchild holding stdout cannot stall the call), prefers the project `.venv` on `PATH` (so bare `python`/`pytest` use it instead of a Windows Store stub), and is cancellable/bounded: `session/cancel` or the timeout kills the process tree and ends the turn.

`run_command` uses a POSIX-capable shell so `ls`, `ls -la`, `cat`, `grep` work on Windows too: `HARNESS_SHELL` overrides, otherwise Git Bash is preferred, then PowerShell, then `cmd` (the system prompt tells the model which one is active). ACP payloads are deliberately small: tool-call `rawInput`/`rawOutput`/content are capped (a `write_file` sends `{path, bytes, preview}`, not the file body; command stdout/stderr previews are ≤2000 chars), and the model still receives the full values.

**MCP.** T3 Code's MCP servers (the stdio entries in `session/new.mcpServers`) are connected when the session starts, and every MCP tool is bound into the REPL as a Python function named `mcp_<server>_<tool>` — for example `mcp_t3_code_create_thread`. Calling one emits an ACP tool call carrying the original `server/tool` names, and its result is returned as plain text. Only the **stdio transport** is supported for now: HTTP/SSE/ACP MCP transports are skipped with a log line, and MCP prompts, resources, sampling and elicitation are not implemented. T3 integrations become available exactly as these tools (whatever T3 exposes over its `acp-mcp-bridge` is callable from the REPL).

**Trace.** Every ACP session writes an inspectable JSONL file automatically: `~/.harness/logs/acp/acp-<UTC timestamp>-<session id>.jsonl` (override the directory with `HARNESS_LOG_DIR`). Appended per event and flushed, it records `session_new` (cwd, model catalog, limits, shell, client fs flags, MCP server names/commands/args — never env values), `prompt` (task text, content blocks, history size), `llm_request` (step, model, full transcript messages), `llm_response` (duration, content, reasoning, tokens, cost, raw provider payload), `exec` (code, stdout, value, error, duration), `tool` (name, args, full result, duration), `final` (stop reason, value, trajectory, totals), plus `error`/`cancel`/`session_close`. The path is logged at session start (`session trace: …`). Secrets are redacted before writing (`AI_GATEWAY_API_KEY`, `Authorization: Bearer …`, `sk-…`), a single record is capped at 200k chars, and the trace never raises. The full data lives here; what goes over ACP is only the capped summary T3 renders.

**Limitations.** Model *thoughts* stream per step, but the final answer and each REPL execution are still delivered once per step (there is no streaming of the final answer text or of tool output). Cancellation is cooperative between steps for non-streaming model calls; during a streamed call the next chunk aborts promptly, but the request itself cannot be interrupted mid-token. `session/resume` is supported so T3 can reopen a thread after a server restart — prior turns are persisted under `~/.harness/sessions` (or `HARNESS_SESSION_DIR`). `session/load` is implemented (it replays the persisted user/final-answer turns as `session/update`s) but **not advertised** (`loadSession=false`): T3 reopens with `session/resume`, and our history keeps only user + final text, not the full turn transcript. Image prompts are supported: base64 ACP `image` blocks and T3 `[Attached image "…" is saved at: …]` placeholders are attached to the first user message (PNG/JPEG/GIF/WebP, ≤10 MiB each, ≤8 images and ≤32 MiB total per prompt; placeholder paths must resolve inside the session `cwd` or `T3_USERDATA_DIR/attachments`, are magic-byte sniffed and deduplicated). Audio prompts are still unsupported. MCP beyond stdio tools is not implemented (no prompts/resources/sampling, HTTP/SSE/ACP transports unsupported). `session/new` additional workspace roots and system prompts are not applied; initial model/max-steps config is honored.

ACP sessions use the same `invoke` loop and hooks as the library; for finer control, keep calling `configure(...)` and `invoke(...)` from your own Python code.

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

Requires `AI_GATEWAY_API_KEY`. See `examples/gateway_terra.py`, `examples/complex_gateway.py`, and `examples/nextjs_fullstack_sonnet.py` (Claude Sonnet 5.5 builds a Next.js App Router task board with filesystem tools and optional `npm run build`).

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
  acp/           # ACP stdio server for T3 Code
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
