# -*- coding: utf-8 -*-
"""
真实 MCP stdio 协议工具调用桥接脚本 (mcp_call.py)
专为 Windows PowerShell 5.1 零引号陷阱设计：支持 --kv key=value、--text-file 与 --args-file。
"""

import argparse
import asyncio
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ln_engine import DEFAULT_DATA_ROOT


def _parse_val(v: str):
    vl = v.lower()
    if vl == "true":
        return True
    if vl == "false":
        return False
    if vl == "null" or vl == "none":
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


async def _call(tool_name: str, args: dict, data_root: str) -> str:
    params = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(_HERE, "ln_mcp_server.py"), "--data-root", data_root],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(tool_name, args)
            return "\n".join(getattr(c, "text", "") for c in res.content if getattr(c, "text", None))


def main() -> None:
    parser = argparse.ArgumentParser(description="通过真实 MCP stdio 协议调用 lightnovel-mcp 工具")
    parser.add_argument("tool_name", help="MCP Tool 名称")
    parser.add_argument("--kv", action="append", default=[], help="键值对参数 key=value（可重复传入）")
    parser.add_argument("--args-file", default=None, help="JSON 参数文件路径")
    parser.add_argument("--text-file", default=None, help="将指定 UTF-8 文件内容注入 args['text']")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ns = parser.parse_args()

    args = {}
    if ns.args_file:
        with open(ns.args_file, encoding="utf-8") as f:
            args.update(json.load(f))
    for item in ns.kv:
        if "=" in item:
            k, v = item.split("=", 1)
            args[k.strip()] = _parse_val(v.strip())
    if ns.text_file:
        with open(ns.text_file, encoding="utf-8") as f:
            args["text"] = f.read()

    out = asyncio.run(_call(ns.tool_name, args, ns.data_root))
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
