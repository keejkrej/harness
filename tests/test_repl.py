from harness.repl import PythonREPL


def test_return_and_history():
    repl = PythonREPL(inputs={"x": 3}, recursion_enabled=False)
    r1 = repl.exec("y = x * 2\ny")
    assert r1.returned is False
    assert r1.value == 6
    r2 = repl.exec("return y + 1")
    assert r2.returned is True
    assert r2.value == 7
    assert len(repl.history) == 2
    assert repl.globals["__history__"] is repl.history


def test_error_captured():
    repl = PythonREPL(inputs={}, recursion_enabled=False)
    r = repl.exec("raise ValueError('boom')")
    assert r.error is not None
    assert "boom" in str(r.error)
