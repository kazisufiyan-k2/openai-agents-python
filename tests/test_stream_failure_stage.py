from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    InputGuardrailTripwireTriggered,
    MaxTurnsExceeded,
    OutputGuardrail,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    RunContextWrapper,
    Runner,
)
from agents.items import TResponseInputItem
from agents.result import RunResultStreaming
from agents.testing import ModelStep, ScriptedModel
from tests.test_responses import get_function_tool, get_function_tool_call, get_text_message


def _input_guardrail(
    check: Callable[[], Awaitable[GuardrailFunctionOutput]], *, run_in_parallel: bool
) -> InputGuardrail[Any]:
    async def guardrail(
        ctx: RunContextWrapper[Any], agent: Agent[Any], input: str | list[TResponseInputItem]
    ) -> GuardrailFunctionOutput:
        return await check()

    return InputGuardrail(guardrail_function=guardrail, run_in_parallel=run_in_parallel)


def _output_guardrail(
    check: Callable[[], Awaitable[GuardrailFunctionOutput]],
) -> OutputGuardrail[Any]:
    async def guardrail(
        ctx: RunContextWrapper[Any], agent: Agent[Any], output: Any
    ) -> GuardrailFunctionOutput:
        return await check()

    return OutputGuardrail(guardrail_function=guardrail)


async def _timeout() -> GuardrailFunctionOutput:
    raise TimeoutError("deadline")


async def _pass() -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


async def _trip() -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)


async def _consume(result: RunResultStreaming) -> BaseException | None:
    try:
        async for _ in result.stream_events():
            pass
    except BaseException as error:
        return error
    return None


def _run(agent: Agent[Any]) -> RunResultStreaming:
    return Runner.run_streamed(agent, "hi", run_config=RunConfig(tracing_disabled=True))


@pytest.mark.asyncio
async def test_failure_stage_is_none_for_successful_run() -> None:
    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])
    result = _run(Agent(name="test", model=model))

    assert await _consume(result) is None
    assert result.failure_stage is None


@pytest.mark.asyncio
async def test_failure_stage_identifies_model_error() -> None:
    model = ScriptedModel([ModelStep(error=TimeoutError("deadline"))])
    result = _run(Agent(name="test", model=model))

    error = await _consume(result)

    assert isinstance(error, TimeoutError)
    assert result.failure_stage == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize("run_in_parallel", [False, True])
async def test_failure_stage_identifies_input_guardrail_error_before_model_call(
    run_in_parallel: bool,
) -> None:
    model = ScriptedModel([ModelStep(error=TimeoutError("model deadline"))])
    guardrail = _input_guardrail(_timeout, run_in_parallel=run_in_parallel)
    agent = Agent(name="test", model=model, input_guardrails=[guardrail])
    result = _run(agent)

    error = await _consume(result)

    assert isinstance(error, TimeoutError)
    assert str(error) == "deadline"
    assert result.failure_stage == "input_guardrail"


@pytest.mark.asyncio
async def test_failure_stage_identifies_parallel_input_guardrail_error_after_model_starts() -> None:
    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])

    async def fail_after_model_starts() -> GuardrailFunctionOutput:
        while not model.calls:
            await asyncio.sleep(0)
        raise TimeoutError("deadline")

    guardrail = _input_guardrail(fail_after_model_starts, run_in_parallel=True)
    result = _run(Agent(name="test", model=model, input_guardrails=[guardrail]))

    error = await _consume(result)

    assert isinstance(error, TimeoutError)
    assert len(model.calls) == 1
    assert result.failure_stage == "input_guardrail"


@pytest.mark.asyncio
async def test_failure_stage_identifies_output_guardrail_error() -> None:
    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])
    agent = Agent(name="test", model=model, output_guardrails=[_output_guardrail(_timeout)])
    result = _run(agent)

    error = await _consume(result)

    assert isinstance(error, TimeoutError)
    assert result.failure_stage == "output_guardrail"


@pytest.mark.asyncio
async def test_failure_stage_is_none_for_guardrail_tripwires() -> None:
    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])
    input_agent = Agent(
        name="input",
        model=model,
        input_guardrails=[_input_guardrail(_trip, run_in_parallel=False)],
    )
    input_result = _run(input_agent)

    assert isinstance(await _consume(input_result), InputGuardrailTripwireTriggered)
    assert input_result.failure_stage is None

    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])
    output_agent = Agent(name="output", model=model, output_guardrails=[_output_guardrail(_trip)])
    output_result = _run(output_agent)

    assert isinstance(await _consume(output_result), OutputGuardrailTripwireTriggered)
    assert output_result.failure_stage is None


@pytest.mark.asyncio
async def test_failure_stage_identifies_output_guardrail_error_after_input_guardrail_passes() -> (
    None
):
    model = ScriptedModel([ModelStep(output=[get_text_message("done")])])
    guardrail = _input_guardrail(_pass, run_in_parallel=False)
    output_guardrail = _output_guardrail(_timeout)
    agent = Agent(
        name="test",
        model=model,
        input_guardrails=[guardrail],
        output_guardrails=[output_guardrail],
    )
    result = _run(agent)

    error = await _consume(result)

    assert result.run_loop_exception is error
    assert result.failure_stage == "output_guardrail"


@pytest.mark.asyncio
async def test_failure_stage_is_none_for_failures_outside_model_and_guardrails() -> None:
    model = ScriptedModel([ModelStep(output=[get_function_tool_call("tool", "{}")])])
    agent = Agent(name="test", model=model, tools=[get_function_tool("tool", "result")])
    result = Runner.run_streamed(
        agent, "hi", max_turns=1, run_config=RunConfig(tracing_disabled=True)
    )

    assert isinstance(await _consume(result), MaxTurnsExceeded)
    assert result.failure_stage is None
