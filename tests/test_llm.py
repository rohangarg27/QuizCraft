import pytest
from langchain_core.runnables import RunnableLambda

from backend import llm as llm_module
from backend.llm import FailoverLLM


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda _: None)


class Model:
    def __init__(self, reply=None, error="503 overloaded", failures=99):
        self.reply, self.error, self.failures, self.calls = reply, error, failures, 0

    def with_structured_output(self, schema):
        def call(_):
            self.calls += 1
            if self.reply is None or (self.failures < 99 and self.calls <= self.failures):
                raise RuntimeError(self.error)
            return self.reply

        return RunnableLambda(call)


def test_overloaded_model_is_tried_once_then_skipped():
    main, light = Model(), Model("ok")
    llm = FailoverLLM(main, light)
    assert [llm.structured(dict).invoke("x") for _ in range(3)] == ["ok"] * 3
    assert main.calls == 1


def test_light_steps_do_not_use_the_main_model():
    main, light = Model("main"), Model("light")
    assert FailoverLLM(main, light).structured(dict, light=True).invoke("x") == "light"
    assert main.calls == 0


def test_error_surfaces_when_every_model_fails():
    llm = FailoverLLM(Model(), Model())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="503"):
            llm.structured(dict).invoke("x")


def test_brief_overload_of_both_models_is_ridden_out():
    light = Model("ok", failures=2)
    assert FailoverLLM(Model(), light).structured(dict).invoke("x") == "ok"
    assert light.calls == 3


def test_bad_key_is_not_retried():
    light = Model(error="400 API key not valid")
    with pytest.raises(RuntimeError, match="API key"):
        FailoverLLM(Model(error="400 API key not valid"), light).structured(dict).invoke("x")
    assert light.calls == 1
