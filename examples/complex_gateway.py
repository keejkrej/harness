"""Complex live test: tools + scope + sub-invoke + validation on GPT 6.1 Terra."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from harness import configure, invoke, scope, vercel_model
from harness.hooks import (
    FileLogger,
    IterationLimit,
    PrintLogger,
    ReturnType,
    TrajectoryRecorder,
    ValidateReturn,
)

EMPLOYEES = {
    "alice": {"team": "search", "projects": ["orb", "lens"]},
    "bob": {"team": "infra", "projects": ["pipe", "mesh"]},
    "cara": {"team": "search", "projects": ["orb"]},
}

BUDGETS = {"orb": 40_000, "lens": 25_000, "pipe": 90_000, "mesh": 12_500}
OWNERS = {"orb": "alice", "lens": "alice", "pipe": "bob", "mesh": "bob"}


def lookup_employee(name: str) -> dict:
    """Return an employee record. ``name`` is case-insensitive."""
    key = name.strip().lower()
    if key not in EMPLOYEES:
        raise KeyError(f"unknown employee: {name}")
    return dict(EMPLOYEES[key])


def list_team(team: str) -> list[str]:
    """Return employee names on a team."""
    team = team.strip().lower()
    return sorted(n for n, row in EMPLOYEES.items() if row["team"] == team)


def project_budget(project: str) -> int:
    """Return integer budget USD for a project id."""
    project = project.strip().lower()
    if project not in BUDGETS:
        raise KeyError(f"unknown project: {project}")
    return BUDGETS[project]


def project_owner(project: str) -> str:
    """Return the owning employee name for a project."""
    project = project.strip().lower()
    if project not in OWNERS:
        raise KeyError(f"unknown project: {project}")
    return OWNERS[project]


def valid_report(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    required = {"team", "members", "projects", "total_budget", "by_member"}
    if set(value) < required:
        return False
    if value.get("team") != "search":
        return False
    if sorted(value.get("members", [])) != ["alice", "cara"]:
        return False
    if int(value.get("total_budget", -1)) != 65_000:
        return False
    by_member = value.get("by_member")
    if not isinstance(by_member, dict):
        return False
    return int(by_member.get("alice", -1)) == 65_000 and int(by_member.get("cara", -1)) == 40_000


def main() -> None:
    log_path = Path(__file__).resolve().parent / "_complex_gateway.jsonl"
    configure(model=vercel_model("openai/gpt-6.1-terra"), max_steps=20)

    recorder = TrajectoryRecorder()
    task = """
You are analyzing company project budgets for the search team.

Requirements:
1. Use list_team('search') to get members.
2. For each member, lookup_employee and collect their projects.
3. Use at least one sub-invoke (invoke(...)) to compute that member's total
   project_budget sum. Pass project_budget into the sub-invoke inputs or rely on scope.
4. Build by_member: mapping employee -> their total budget.
5. Deduplicate the union of all projects.
6. total_budget must be the sum of unique project budgets on the team
   (not double-counting shared projects). Hint: unique projects for search are orb+lens=65000.
7. Return a dict with keys: team, members, projects, total_budget, by_member.

Do not invent numbers — call the tools.
""".strip()

    with (
        scope(
            lookup_employee=lookup_employee,
            list_team=list_team,
            project_budget=project_budget,
            project_owner=project_owner,
        ),
        PrintLogger(),
        FileLogger(log_path),
    ):
        result = invoke(
            ReturnType(dict),
            ValidateReturn(valid_report, reason="report failed schema/value checks"),
            IterationLimit(max_steps=18),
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
    print(f"file log: {log_path}")

    if not valid_report(result.value):
        print("validation failed unexpectedly", file=sys.stderr)
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
