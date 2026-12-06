from dataclasses import asdict
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def tool_turn():
    from nonebot_plugin_deepseek.schemas.message import Function, Message, ToolCalls
    from nonebot_plugin_deepseek.utils import DeepSeekHandler

    handler = DeepSeekHandler.__new__(DeepSeekHandler)
    handler.context = [{"role": "user", "content": "look up two items"}]
    message = Message(
        role="assistant",
        tool_calls=[
            ToolCalls(i, call_id, "function", Function("lookup", "{}")) for i, call_id in enumerate(("a", "b"))
        ],
    )
    handler.context.append(asdict(message))
    return handler, message


@pytest.mark.parametrize("second_fails", [False, True])
async def test_tool_calls(tool_turn, monkeypatch, second_fails):
    from nonebot_plugin_deepseek.utils import registry

    handler, message = tool_turn
    execute = AsyncMock(side_effect=["first", ValueError() if second_fails else "second"])
    monkeypatch.setattr(registry, "execute_tool_call", execute)

    assert await handler._handle_tool_calls(message) == (not second_fails)
    assert execute.await_count == 2
    if second_fails:
        assert handler.context == [{"role": "user", "content": "look up two items"}]
    else:
        assert handler.context[-2:] == [
            {"role": "tool", "tool_call_id": "a", "content": "first"},
            {"role": "tool", "tool_call_id": "b", "content": "second"},
        ]


@pytest.mark.parametrize("by_error", [False, True])
async def test_rollback_tool_turn(tool_turn, monkeypatch, by_error):
    from nonebot_plugin_deepseek.utils import UniMessage

    handler, _ = tool_turn
    previous = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello"}]
    handler.context[:0] = previous
    handler.context.extend({"role": "tool", "tool_call_id": call_id, "content": "ok"} for call_id in ("a", "b"))
    if not by_error:
        handler.context.append({"role": "assistant", "content": "done"})
    handler.message_id = "1"
    monkeypatch.setattr(UniMessage, "send", AsyncMock())

    await handler._handle_rollback(by_error=by_error)

    assert handler.context == previous
