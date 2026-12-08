"""Multi-step scripted scenarios exercising tools, scope, sub-invokes, validation."""

from __future__ import annotations

from harness import configure, invoke, scope
from harness.hooks import (
    RecursionLimit,
    ReturnType,
    TrajectoryRecorder,
    ValidateReturn,
)
from harness.llm import ScriptedModel


DB = {
    "alice": {"team": "search", "projects": ["orb", "lens"]},
    "bob": {"team": "infra", "projects": ["pipe"]},
}

BUDGETS = {"orb": 40, "lens": 25, "pipe": 90}


def lookup_employee(name: str) -> dict:
    """Return employee record by lowercase name."""
    return DB[name.lower()]


def project_budget(project: str) -> int:
    """Return budget for a project id."""
    return BUDGETS[project]


def test_tools_scope_and_subinvoke_with_validation():
    # Parent: look up alice, then sub-invoke to sum project budgets, return report dict.
    configure(
        model=ScriptedModel(
            responses=[
                # depth 0
                "emp = lookup_employee('alice')\nprint(emp)\nemp",
                (
                    "projects = emp['projects']\n"
                    "total = invoke(task='sum budgets', projects=projects)\n"
                    "report = {'employee': 'alice', 'team': emp['team'], "
                    "'projects': projects, 'total_budget': total}\n"
                    "return report"
                ),
                # depth 1 sub-invoke
                "return sum(project_budget(p) for p in projects)",
            ]
        ),
        max_steps=10,
    )

    def valid(report: object) -> bool:
        return (
            isinstance(report, dict)
            and report.get("employee") == "alice"
            and report.get("total_budget") == 65
            and report.get("projects") == ["orb", "lens"]
        )

    recorder = TrajectoryRecorder()
    with scope(lookup_employee=lookup_employee, project_budget=project_budget):
        result = invoke(
            ReturnType(dict),
            ValidateReturn(valid, reason="report shape/value mismatch"),
            recorder,
            task=(
                "Find alice via lookup_employee. Then use a sub-invoke to sum "
                "project_budget for each of her projects. Return a dict with "
                "employee, team, projects, total_budget."
            ),
            return_result=True,
        )

    assert result.value["total_budget"] == 65
    assert result.trajectory.total_tokens > 0
    assert len(result.trajectory.steps) >= 2


def test_recursion_limit_blocks_nested_invoke():
    configure(
        model=ScriptedModel(
            responses=[
                "return invoke(task='nested')",
            ]
        )
    )
    # Positional hooks are local; RecursionLimit must be scoped to affect sub-invokes.
    try:
        with RecursionLimit(max_depth=0):
            invoke(task="top")
        assert False, "expected recursion error"
    except RuntimeError as exc:
        msg = str(exc).lower()
        assert "recursion" in msg or "exceeded" in msg
