# Changelog

## 0.3.1

- Automatic per-session JSONL traces (`~/.harness/logs/acp`, `HARNESS_LOG_DIR`) with full model transcripts, raw responses, tool calls and results; secrets redacted
- ACP payload caps (thoughts, tool inputs/outputs) so large sessions stay responsive in T3; the trace keeps the full data
- Reasoning-only model replies are promoted to content, with one automatic retry for empty responses
- `run_command` uses a POSIX-capable shell (Git Bash / PowerShell / `cmd`, `HARNESS_SHELL` override) and temp-file output

## 0.3.0

- ACP (Agent Client Protocol) v1 stdio server: `harness-acp` / `python -m harness.acp`
- T3 Code "Custom ACP" provider support
- Session config for model selection and `max_steps`
- Built-in tools `read_file`, `write_file`, `list_dir`, `run_command`: reads/listings are reported as read tool calls, writes and commands ask for permission, and paths are validated inside the session `cwd`
- MCP tool source: T3 Code's stdio MCP servers are connected at session start and every MCP tool is bound into the REPL as `mcp_<server>_<tool>`
- `run_command` hardening: closed child stdin (never consumes the JSON-RPC stream), project `.venv` on `PATH`, polled cancellation that kills the process tree, and timeout cleanup
- `session/resume` for T3 restart/reopen, with conversation history persisted under `~/.harness/sessions` (or `HARNESS_SESSION_DIR`)
- Streaming model output: Gateway SSE streaming, Pydantic AI streaming, per-step heartbeat thoughts, coalesced `agent_thought_chunk` updates, and mid-stream `session/cancel`
- Automatic per-session JSONL traces (`~/.harness/logs/acp`, `HARNESS_LOG_DIR`) with full model transcripts, raw responses, tool calls and results; secrets redacted
- ACP payload caps (thoughts, tool inputs/outputs) so large sessions stay responsive in T3; the trace keeps the full data
- Reasoning-only model replies are promoted to content, with one automatic retry for empty responses
- `run_command` uses a POSIX-capable shell (Git Bash / PowerShell / `cmd`, `HARNESS_SHELL` override) and temp-file output
- ACP protocol tests

## 0.2.1

- Loosen CodeOnly system prompt: no required step size or mandatory nested `invoke`s
- Next.js fullstack live example (`examples/nextjs_fullstack_sonnet.py`) against Claude Sonnet 5.5 via Vercel AI Gateway

## 0.2.0

- Sync-first recursive `invoke`, trajectories, richer hooks
- Vercel AI Gateway HTTP client (`vercel_model`)
- Complex gateway live scenario
