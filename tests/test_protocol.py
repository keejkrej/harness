from harness.protocol import CodeOnlyProtocol


def test_extract_fenced_code():
    p = CodeOnlyProtocol()
    code = p.extract_code("Sure.\n```python\nreturn 1\n```\n")
    assert code == "return 1"


def test_user_prompt_lists_inputs():
    p = CodeOnlyProtocol()
    text = p.user_prompt({"task": "hi", "n": 3})
    assert "task =" in text
    assert "n =" in text
