"""Complex live test: build a Next.js fullstack app with Claude Sonnet 5.5."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from harness import configure, invoke, scope, vercel_model
from harness.hooks import (
    FileLogger,
    IterationLimit,
    PrintLogger,
    RecursionLimit,
    ReturnType,
    TrajectoryRecorder,
    ValidateReturn,
)

ROOT = Path(__file__).resolve().parent / "_nextjs_fullstack"
LOG_PATH = Path(__file__).resolve().parent / "_nextjs_fullstack.jsonl"
MODEL = "anthropic/claude-sonnet-5.5"

REQUIRED_FILES = [
    "package.json",
    "tsconfig.json",
    "next.config.ts",
    "next-env.d.ts",
    "app/layout.tsx",
    "app/page.tsx",
    "app/globals.css",
    "app/api/tasks/route.ts",
    "lib/store.ts",
    "lib/types.ts",
    "components/TaskForm.tsx",
    "components/TaskList.tsx",
]


def _safe(rel: str) -> Path:
    rel = rel.replace("\\", "/").lstrip("/")
    if not rel or ".." in Path(rel).parts:
        raise ValueError(f"unsafe path: {rel!r}")
    path = (ROOT / rel).resolve()
    if not str(path).startswith(str(ROOT.resolve())):
        raise ValueError(f"path escapes project root: {rel!r}")
    return path


def write_file(path: str, content: str) -> str:
    """Write UTF-8 text to a project-relative path. Creates parent dirs."""
    target = _safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return f"wrote {path} ({len(content)} bytes)"


def read_file(path: str) -> str:
    """Read UTF-8 text from a project-relative path."""
    return _safe(path).read_text(encoding="utf-8")


def list_files(path: str = ".") -> list[str]:
    """List files under a project-relative directory (recursive)."""
    base = _safe(path) if path not in {".", ""} else ROOT
    if not base.exists():
        return []
    out: list[str] = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and "node_modules" not in p.parts and ".next" not in p.parts:
            out.append(p.relative_to(ROOT).as_posix())
    return out


def file_exists(path: str) -> bool:
    """Return True if a project-relative path exists."""
    return _safe(path).exists()


def run(cmd: str, timeout_sec: int = 180) -> dict:
    """Run a shell command in the project root. Prefer npm scripts."""
    if not re.fullmatch(r"[A-Za-z0-9_./\\: =\"'`@{}()\[\]|&;,-]+", cmd):
        raise ValueError(f"disallowed characters in cmd: {cmd!r}")
    blocked = ("rm -rf /", "format ", "shutdown", "del /s", "rd /s")
    lower = cmd.lower()
    if any(b in lower for b in blocked):
        raise ValueError(f"blocked command: {cmd!r}")
    ROOT.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        cmd,
        shell=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env={**os.environ, "CI": "1"},
    )
    return {
        "cmd": cmd,
        "returncode": completed.returncode,
        "stdout": (completed.stdout or "")[-4000:],
        "stderr": (completed.stderr or "")[-4000:],
    }


def reset_project() -> str:
    """Delete and recreate the empty project root."""
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True, exist_ok=True)
    return f"reset {ROOT}"


def valid_build_report(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("ok") is not True:
        return False
    files = value.get("files")
    if not isinstance(files, list):
        return False
    missing = [f for f in REQUIRED_FILES if f not in files and not (ROOT / f).exists()]
    if missing:
        return False
    pkg = ROOT / "package.json"
    if not pkg.exists():
        return False
    try:
        data = json.loads(pkg.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    deps = {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})}
    for need in ("next", "react", "react-dom"):
        if need not in deps:
            return False
    route = (ROOT / "app/api/tasks/route.ts").read_text(encoding="utf-8")
    if "GET" not in route or "POST" not in route:
        return False
    page = (ROOT / "app/page.tsx").read_text(encoding="utf-8")
    if "Task" not in page and "task" not in page:
        return False
    return True


def main() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    reset_project()

    configure(model=vercel_model(MODEL), max_steps=40)

    recorder = TrajectoryRecorder()
    task = f"""
Build a minimal but complete Next.js (App Router) fullstack Task Board in this
empty project root. Use TypeScript. Do NOT invent files that fail validation.

Product:
- Users can list tasks, create a task (title + optional notes), and toggle done.
- Persist tasks in a JSON file under data/tasks.json via lib/store.ts.
- Expose REST handlers in app/api/tasks/route.ts:
  - GET -> {{ tasks: Task[] }}
  - POST body {{ title, notes? }} -> created Task
  - PATCH body {{ id, done }} -> updated Task
- Frontend: app/page.tsx plus components/TaskForm.tsx and components/TaskList.tsx.
  Client components may fetch the API. Keep styling simple in app/globals.css.
- Also create package.json (next/react/react-dom + typescript types), tsconfig.json,
  next.config.ts, next-env.d.ts, app/layout.tsx, lib/types.ts.

Required relative paths that MUST exist when you finish:
{chr(10).join('- ' + f for f in REQUIRED_FILES)}

Workflow requirements:
1. Call reset_project() once at the start (already empty is fine).
2. Use at least TWO nested invoke(...) subagents:
   - one focused on backend (types, store, API route)
   - one focused on frontend (layout, page, components, css)
   Pass write_file/read_file/list_files/file_exists into those sub-invokes.
3. Parent agent should create package.json / tsconfig / next config, then
   coordinate the sub-invokes, then verify with list_files / read_file.
4. Optionally run `npm install` and `npm run build` via run(...). If build fails,
   fix files and retry once. If npm is too slow, you may skip install/build but
   still return files that would build.
5. Final return MUST be a dict:
   {{
     "ok": true,
     "app": "task-board",
     "files": [<relative paths you created>],
     "notes": "<short summary>",
     "build": {{"attempted": bool, "ok": bool | null, "detail": str}}
   }}

Prefer small, correct files over large ones. Use write_file for every file.
""".strip()

    with (
        scope(
            write_file=write_file,
            read_file=read_file,
            list_files=list_files,
            file_exists=file_exists,
            run=run,
            reset_project=reset_project,
            project_root=str(ROOT),
            required_files=list(REQUIRED_FILES),
        ),
        PrintLogger(verbose=True),
        FileLogger(LOG_PATH),
        RecursionLimit(max_depth=4),
    ):
        result = invoke(
            ReturnType(dict),
            ValidateReturn(valid_build_report, reason="Next.js task board incomplete"),
            IterationLimit(max_steps=36),
            recorder,
            task=task,
            return_result=True,
        )

    print("\n=== RESULT ===")
    print(json.dumps(result.value, indent=2, sort_keys=True))
    print(
        f"\ntrajectory steps={len(result.trajectory.steps)} "
        f"tokens={result.trajectory.total_tokens} "
        f"cost=${result.trajectory.total_cost_usd:.6f}"
    )
    print(f"project: {ROOT}")
    print(f"file log: {LOG_PATH}")

    # Independent verification: install + build if the model skipped it.
    build = result.value.get("build") if isinstance(result.value, dict) else None
    need_build = not (isinstance(build, dict) and build.get("ok") is True)
    if need_build:
        print("\n=== VERIFY npm install + build ===")
        install = run("npm install", timeout_sec=300)
        print("npm install rc=", install["returncode"])
        if install["returncode"] != 0:
            print(install["stderr"] or install["stdout"])
            raise SystemExit(2)
        built = run("npm run build", timeout_sec=300)
        print("npm run build rc=", built["returncode"])
        if built["returncode"] != 0:
            print(built["stderr"] or built["stdout"])
            raise SystemExit(3)
        print("build OK")

    if not valid_build_report(result.value):
        print("validation failed unexpectedly", file=sys.stderr)
        raise SystemExit(1)

    print("OK")


if __name__ == "__main__":
    main()
