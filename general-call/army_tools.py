"""The General's tools for Claude: a local MCP server (stdio) that Claude starts for a session opened
in this folder. What they do is in army.py.
"""
from mcp.server.fastmcp import FastMCP

from army import army_plays, battle_report, commander_plays, give_order, new_plan, start_army

server = FastMCP("army")
for tool in (start_army, give_order, battle_report, new_plan, commander_plays, army_plays):
    server.tool()(tool)


if __name__ == "__main__":
    server.run()
