# The General, as a voice call in Claude

Open this folder in the Claude app (Code tab, new session, Local) and press "Talk to Claude".
Step by step: [START-HERE.md](../START-HERE.md), part 2.

He passes orders to the army and tells you how the match is going. He can only answer: a call can't
start talking by itself, so the army window calls out attacks and the like.

- `army_tools.py`, `army.py`: his tools. They reach the army on this PC only.
- `.claude/output-styles/general.md`: how he talks and what counts as an order. `AGENTS.md` is the same for
  other assistants, which run `army.py` as a command.
- `.claude/settings.json`: allows only those tools; files, shell, web and email are off.
- `.mcp.json`: written by the installer, because it holds this PC's folder.
- `players.json`: names and colours, written by the setup window.
- `practice_game.py [port]`: the pretend army.
