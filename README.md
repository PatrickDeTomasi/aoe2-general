# AoE2 General

**Talk to your general, and an AI plays your civilization in Age of Empires II: Definitive Edition.**

I wanted to play Age of Empires with my dad and my brother. Dad has never played a strategy game:
moving troops and building villagers with a mouse is too much to learn at once. So here he doesn't
have to. He says "build more farms" or "attack the red player" out loud, and an AI does it, playing
*his own* civilization against ours in a normal multiplayer match. He commands, chats and hears
trash talk back. When he feels like it, he presses F9 and plays himself for a bit.

**New here? Follow [START-HERE.md](START-HERE.md).** It assumes no computer knowledge.

![The setup window](docs/setup-window.png)

## What it does

- Plays a whole match by itself: economy, buildings, walls, army, defence, moving up the ages.
- Takes orders at any time by voice, through the Claude app. It changes its plan in 10 to 20 seconds.
- Shows a small window with resources, scores, civilizations and what it is doing, and calls out attacks aloud.
- Hands over the mouse and keyboard with F9 and takes over again from however you left the game.
- Reviews each match and writes down lessons for the next one.

It only looks at the screen and uses the mouse and keyboard, like a person. It doesn't read the
game's memory, change its files, or need anything on the other players' PCs.

## How good is it?

A beginner, not a champion. In tests it runs an economy and reaches the later ages, but it has **not yet
beaten two Hard computer players at once**, which is the goal. Expect odd choices. The list of what
works and what doesn't is in [the backlog](aoe2-agent/improvements/backlog.md).

## What you need

| | |
|---|---|
| PC | Windows 10 or 11, 64-bit. **Windows only**, because the game, the mouse control and the window are. |
| Graphics | Anything that runs the game with DirectX 12, laptops included. Tested on one AMD laptop. |
| Screen | 1920 x 1080 is what it was tested on. Others may work. |
| Game | Age of Empires II: Definitive Edition from Steam, in English |
| Brain | A paid Claude subscription (tested on Pro). No API key and no pay-per-use. Matches count toward the subscription's usage limits. |

While it plays it uses that PC's mouse and keyboard, so the PC can't do anything else.

## Install

1. Download **aoe2-general.zip** from the [latest release](../../releases/latest).
2. Right-click it, **Extract All**, to a folder such as `Documents`.
3. Double-click **Install.bat**, and follow the window that opens.

## Play fair

Use this in private matches where everybody knows and agrees. **Don't use it in ranked or public
games**: it is automated play, which is unfair to strangers and may break the game's rules and cost
you your account. You use it at your own risk.

## How it works

```
your voice -> Claude app (general-call/) --order--> the army (aoe2-agent/) --mouse + keyboard--> the game
              the General                <-report--      ^
                                        the army window (army-window/) starts and stops it
```

| Folder | What it is |
|---|---|
| `aoe2-agent/` | The player. A detector (YOLO) and number readers look at the screen; fixed rules do the routine work in fractions of a second; a Claude session sets the goals. |
| `army-window/` | The window during a match: status, F9, spoken warnings. |
| `general-call/` | The voice call: who the General is, and the few tools he may use. He can't touch files or anything else on the PC. |
| `setup/` | The installer and the setup window. |

Everything runs on your PC except the thinking: a text description of the match and your orders go to
Claude. Logs and screenshots of matches stay in `aoe2-agent/logs` (they grow; delete them whenever you like).

### For developers

```
powershell -ExecutionPolicy Bypass -File setup\install.ps1 -Quiet -Dev
cd aoe2-agent
.venv\Scripts\python -m pytest -q
```

Don't run `uv sync`: it replaces the graphics-card version of onnxruntime with the slow one.
Any program can give orders: `POST http://127.0.0.1:8765/order`, and `GET /status` to read the match.

## Credits and licence

- The player is built on **[aoe2-agent](https://github.com/dobosmarton/aoe2-agent) by Marton Dobos** (MIT), at
  commit `9cf2b82`, and changed a lot since. His dashboard and website are left out here.
- The [recognition model](https://huggingface.co/martondobos/aoe2-entity-detector) is his too. The installer
  downloads it from his page; it has its own terms.
- The code here is under the [MIT licence](LICENSE).

Age of Empires II: Definitive Edition © Microsoft Corporation. This project was created under Microsoft's
"[Game Content Usage Rules](https://www.xbox.com/en-US/developers/rules)" using assets from Age of Empires II,
and it is not endorsed by or affiliated with Microsoft. Not affiliated with Anthropic either.
