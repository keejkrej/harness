import harness
from harness import configure, invoke, scope
from harness.hooks import IterationLimit, ReturnType
from harness.llm import ScriptedModel


def setup_function():
    configure(model=ScriptedModel(responses=["return 42"]), max_steps=5)


def test_basic_invoke():
    configure(model=ScriptedModel(responses=["return 1 + 2"]))
    assert invoke(task="add") == 3


def test_inputs_are_variables():
    configure(
        model=ScriptedModel(
            responses=[
                "total = sum(numbers)\nreturn total",
            ]
        )
    )
    assert invoke(task="sum", numbers=[1, 2, 3, 4]) == 10


def test_return_type_hook_rejects_then_accepts():
    configure(
        model=ScriptedModel(
            responses=[
                "return 'nope'",
                "return 7",
            ]
        )
    )
    assert invoke(ReturnType(int), task="int please") == 7


def test_iteration_limit():
    configure(
        model=ScriptedModel(responses=["x = 1", "x = 2", "x = 3", "return x"]),
        max_steps=10,
    )
    try:
        invoke(IterationLimit(max_steps=2), task="loop")
        raised = False
    except RuntimeError as exc:
        raised = "iteration" in str(exc)
    assert raised


def test_scope_propagates():
    calls: list[dict] = []

    def capture_tool(q: str) -> str:
        calls.append({"q": q})
        return f"hit:{q}"

    configure(
        model=ScriptedModel(
            responses=[
                "return search('papers')",
            ]
        )
    )
    with scope(search=capture_tool):
        assert invoke(task="use tool") == "hit:papers"
    assert calls == [{"q": "papers"}]


def test_explicit_kwargs_shadow_scope():
    configure(model=ScriptedModel(responses=["return tool('x')"]))

    def a(q: str) -> str:
        return f"a:{q}"

    def b(q: str) -> str:
        return f"b:{q}"

    with scope(tool=a):
        assert invoke(task="shadow", tool=b) == "b:x"


def test_history_variable():
    configure(
        model=ScriptedModel(
            responses=[
                "a = 1",
                "return len(__history__)",
            ]
        )
    )
    # After first step history has 1 entry; second step returns len before appending? 
    # len is evaluated during second exec, after first entry exists → 1, then second appends.
    # Actually during second exec, history already has step1, so len==1, then return.
    assert invoke(task="hist") == 1


def test_version_export():
    assert harness.__version__ == "0.2.0"
