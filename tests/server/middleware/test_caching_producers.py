"""Cached responses follow the selected component across mounted servers."""

import asyncio
from collections import Counter
from typing import Any, Literal

import pytest
from key_value.aio.stores.memory import MemoryStore
from mcp_types import TextContent, TextResourceContents

from fastmcp import Client, FastMCP
from fastmcp.prompts.base import Prompt
from fastmcp.resources.base import Resource
from fastmcp.resources.template import ResourceTemplate
from fastmcp.resources.types import TextResource
from fastmcp.server.middleware.caching import ResponseCachingMiddleware
from fastmcp.server.transforms import ToolTransform
from fastmcp.tools.base import Tool, ToolResult
from fastmcp.tools.tool_transform import ToolTransformConfig
from fastmcp.utilities.components import _track_provider_path

ComponentKind = Literal["tool", "resource", "template", "prompt"]


def _register_components(
    server: FastMCP, label: str, version: str | None, calls: Counter[str]
) -> None:
    def answer(kind: str) -> str:
        calls[f"{label} {kind}"] += 1
        return f"{label} {kind}"

    @server.tool(name="answer", tags={label}, version=version)
    def tool() -> str:
        return answer("tool")

    @server.resource("data://config", tags={label}, version=version)
    def resource() -> str:
        return answer("resource")

    @server.resource("data://items/{item}", tags={label}, version=version)
    def template(item: str) -> str:
        return answer("template")

    @server.prompt(name="answer", tags={label}, version=version)
    def prompt() -> str:
        return answer("prompt")


async def _read_component(client: Client, kind: ComponentKind) -> str:
    if kind == "tool":
        tool_result = await client.call_tool("answer", {})
        content = tool_result.content[0]
        assert isinstance(content, TextContent)
        return content.text
    if kind == "prompt":
        prompt_result = await client.get_prompt("answer")
        content = prompt_result.messages[0].content
        assert isinstance(content, TextContent)
        return content.text
    uri = "data://config" if kind == "resource" else "data://items/one"
    contents = await client.read_resource(uri)
    assert isinstance(contents[0], TextResourceContents)
    return contents[0].text


@pytest.mark.parametrize(
    ("kind", "transformed"),
    [
        ("tool", False),
        ("tool", True),
        ("resource", False),
        ("template", False),
        ("prompt", False),
    ],
)
@pytest.mark.parametrize("version", [None, "1.0"])
@pytest.mark.parametrize("mount_depth", [0, 1, 2])
async def test_cache_follows_same_key_component_after_disable(
    kind: ComponentKind, transformed: bool, version: str | None, mount_depth: int
) -> None:
    calls: Counter[str] = Counter()
    parent = FastMCP("Parent")
    child = FastMCP("Child")
    _register_components(parent, "parent", version, calls)
    _register_components(child, "child", version, calls)
    parent.mount(child)

    root = parent
    for depth in range(mount_depth):
        outer = FastMCP(f"Outer {depth}")
        outer.mount(root)
        root = outer
    if transformed:
        transformed_root = FastMCP("Transformed")
        transformed_root.mount(root)
        transformed_root.add_transform(
            ToolTransform({"answer": ToolTransformConfig(description="An answer")})
        )
        root = transformed_root
    root.add_middleware(ResponseCachingMiddleware())

    async with Client(root) as client:
        for _ in range(2):
            assert await _read_component(client, kind) == f"parent {kind}"
        assert calls[f"parent {kind}"] == 1

        parent.disable(tags={"parent"})
        for _ in range(2):
            assert await _read_component(client, kind) == f"child {kind}"
        assert calls[f"child {kind}"] == 1

        parent.enable(tags={"parent"})
        for _ in range(2):
            assert await _read_component(client, kind) == f"parent {kind}"
        assert calls[f"parent {kind}"] == 2


@pytest.mark.parametrize("kind", ["tool", "resource", "template", "prompt"])
async def test_equivalent_provider_trees_share_cached_results(
    kind: ComponentKind,
) -> None:
    storage = MemoryStore()
    calls: Counter[str] = Counter()
    for _ in range(2):
        root = FastMCP("Root")
        child = FastMCP("Child")
        _register_components(child, "child", None, calls)
        root.mount(child)
        root.add_middleware(ResponseCachingMiddleware(cache_storage=storage))
        async with Client(root) as client:
            assert await _read_component(client, kind) == f"child {kind}"

    assert calls[f"child {kind}"] == 1


class _StatefulTool(Tool):
    calls: int = 0

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(content=str(self.calls))


class _StatefulResource(Resource):
    calls: int = 0

    async def read(self) -> str:
        self.calls += 1
        return str(self.calls)


class _StatefulTemplate(ResourceTemplate):
    calls: int = 0

    async def create_resource(self, uri: str, params: dict[str, Any]) -> Resource:
        self.calls += 1
        return TextResource(uri=uri, text=str(self.calls))


class _StatefulPrompt(Prompt):
    calls: int = 0

    async def render(self, arguments: dict[str, Any] | None = None) -> str:
        self.calls += 1
        return str(self.calls)


@pytest.mark.parametrize("kind", ["tool", "resource", "template", "prompt"])
@pytest.mark.parametrize("caching", [False, True])
@pytest.mark.parametrize("mount_depth", [0, 1])
async def test_dispatch_preserves_custom_component_state(
    kind: ComponentKind, caching: bool, mount_depth: int
) -> None:
    server = FastMCP("Stateful")
    tool = _StatefulTool(name="answer", parameters={"type": "object"})
    resource = _StatefulResource(uri="data://config")
    template = _StatefulTemplate(
        name="items",
        uri_template="data://items/{item}",
        parameters={"type": "object", "properties": {"item": {"type": "string"}}},
    )
    prompt = _StatefulPrompt(name="answer")
    server.add_tool(tool)
    server.add_resource(resource)
    server.add_template(template)
    server.add_prompt(prompt)
    components = {
        "tool": tool,
        "resource": resource,
        "template": template,
        "prompt": prompt,
    }
    root = server
    for depth in range(mount_depth):
        outer = FastMCP(f"Outer {depth}")
        outer.mount(root)
        root = outer
    if mount_depth == 0:
        assert await server.get_tool("answer") is tool
        assert await server.get_resource("data://config") is resource
        assert await server.get_resource_template("data://items/one") is template
        assert await server.get_prompt("answer") is prompt
    storage = MemoryStore()
    if caching:
        root.add_middleware(ResponseCachingMiddleware(cache_storage=storage))

    async with Client(root) as client:
        for expected in [1, 2]:
            for collection in await storage.collections():
                await storage.delete_many(
                    await storage.keys(collection), collection=collection
                )
            assert await _read_component(client, kind) == str(expected)
            assert components[kind].calls == expected


async def test_provider_path_tracking_resets_after_exception() -> None:
    server = FastMCP("Scoped")

    def answer() -> str:
        return "answer"

    tool = server.add_tool(answer)
    with pytest.raises(LookupError, match="stop tracking"):
        with _track_provider_path():
            tracked = await server.get_tool("answer")
            assert tracked is not None
            assert tracked is not tool
            assert tracked._provider_path == (0,)
            assert tool._provider_path == ()
            raise LookupError("stop tracking")

    assert await server.get_tool("answer") is tool
    assert tool._provider_path == ()


async def test_provider_path_tracking_expires_in_inherited_task() -> None:
    server = FastMCP("Scoped")

    def answer() -> str:
        return "answer"

    tool = server.add_tool(answer)
    release = asyncio.Event()

    async def lookup_after_scope() -> Tool | None:
        await release.wait()
        return await server.get_tool("answer")

    with _track_provider_path():
        task = asyncio.create_task(lookup_after_scope())

    release.set()
    assert await task is tool
    assert tool._provider_path == ()
