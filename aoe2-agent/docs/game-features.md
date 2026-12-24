# Game features and what the agent does with them

Every part of Age of Empires II: DE that matters for a match, checked against the code on
2026-12-22. **Yes** means the code does it, not that a game has proven it: see
[live-tests.md](../improvements/live-tests.md) for that. **No** items worth building are in
[backlog.md](../improvements/backlog.md).

## Before and at the start of a match

| Feature | Covered | How |
|---|---|---|
| Game settings | Yes | `startup_check.py` reads the game's files before every start. `Check game settings.bat --all` lists every stored setting with why it matters or doesn't. A setting it doesn't know is reported. It never changes a setting. |
| Hotkeys | Yes | Every key the agent presses is compared with the game's hotkey file. A moved key stops the start (`--skip-checks` overrides). |
| Mods | Partly | Names that suggest changed trees, plants, terrain or interface are reported. |
| Menu or popup open | Yes | Waits up to 60 s for it to close, then gives up without clicking. |
| Clock and speed (F11) | Yes | Turned on if missing. Waits follow the game's speed. |
| Scores (Alt+S) | Yes | Turned on if missing. Gives the players, colours, scores and teams. |
| Minimap mode (Alt+N) | Yes | Set to normal, so units and buildings both show. |
| Own civilization | Yes | Read from the Town Center's panel. Costs and missing technologies follow it. |
| Own colour | Partly | Blue is expected. Otherwise friend-or-foe colours (Alt+G) are turned on, and enemies can't be told apart. |
| Zoom | Yes | Zoomed in a fixed number of steps. |
| Pause, slow or lost players | Yes | The clock standing still stops all input within about 3 s, and the text on screen says why. Play goes on when the clock runs, and the pause doesn't count as lost time. |
| Desync, dropped from the game | Partly | Waits up to 30 min for the host to restore the save, without touching the menus, then reads the players again and goes on. The player joins the restored game. |
| Another window over the game | Yes | No clock to see, so no input. |
| Chat, taunts, flares | No | Not used. Teammates' flares are not seen. |

## Several players

| Feature | Covered | How |
|---|---|---|
| Up to 8 players, all 8 colours | Yes | Only the colours on the score panel are looked for. |
| Teammates | Partly | Known by an equal team score, so not in the first minutes while scores are equal. Set `AOE2_ALLIES=name,name` to be sure. They are never attacked. |
| Several enemies | Yes | One at a time: the last one attacked until 10% of it is left, then the nearest and smallest. |
| Attack on the base | Yes | An enemy group near the base on the minimap, looked for with every resource reading, or 3 enemy soldiers in view. Idle soldiers go there, soldiers get trained, the economy goes on. |
| Enemy ages and army types | No | Scores are read; ages and unit types are not used to choose counters. |
| Tribute, diplomacy changes | No | |
| Defeated or resigned player | Partly | An enemy with nothing left on the minimap is no target. What the score panel then shows is a live test. |
| Victory or defeat screen | Partly | Ends the run if the clock stops with it. If the clock runs on, as when watching after a defeat, it isn't seen. |

## Economy

| Feature | Covered | How |
|---|---|---|
| Villagers, houses, idle villagers | Yes | |
| Build order | Yes | Fixed until the Castle Age is paid, the player's orders first: 6 villagers on food, 4 on wood, then berries or farms, Feudal from 20 villagers. Not yet seen in a game. |
| Sheep, berries, deer, boar, fish near the shore | Partly | Villagers are sent to food in view. No boar luring, no deer pushing, no sheep scouting by plan. Sheep seen far from the Town Center are brought to it, also those the scout found out of view (not yet seen in a game). |
| Wood, gold, stone, moving villagers between them | Yes | Only to resources in view. |
| Farms | Partly | Placed by the agent, several with Shift held in quick succession; reseeding is the game's setting, which is checked. |
| Mill, lumber camp, mining camp | Partly | One of each kind. New camps are not built when a forest or mine runs out. |
| Extra Town Centers | No | The biggest gap from the Castle Age on. |
| Gather points | Yes | Town Centers: the resource that lacks villagers most, among those in view there; set again when that changes, and every 4 minutes. Military buildings: open ground towards the nearest enemy. Not yet seen working in a game. |
| Loom, wheelbarrow, horse collar, double-bit axe, gold mining | Yes | |
| Hand cart, heavy plow, crop rotation, bow saw, two-man saw, stone mining, shaft mining | No | Missing from the action list. |
| Market: buying and selling | Yes | Sells what piles up for the gold, or buys the food or wood, that the next age or everyday orders lack. The first trade shows the price, the rest is computed. Not yet seen working in a game. |
| Trade carts, relics, fishing ships | No | |

## Buildings and defence

| Feature | Covered | How |
|---|---|---|
| Where buildings stand | Yes | By a plan on the map's tiles: farms edge to edge around the Town Center and mills, camps at their resource, houses and military as a wall towards the nearest enemy. Not yet seen in a game. |
| Military buildings | Yes | Up to 3 of barracks, range and stable when wood piles up. |
| Blacksmith, university, monastery, siege workshop, castle | Yes | |
| Walls | Yes | A ring 13 tiles around the Town Center from the Feudal Age (`walls.py`), with a gate in each palisade side so that the cutters get out |
| Towers | After the ring | |
| Town bell, garrisoning | No | On purpose for the bell: it once stopped the whole economy for one spearman. |
| Repairing, deleting | No | |
| Docks, wonders | No | |

## Army

| Feature | Covered | How |
|---|---|---|
| Replacing a lost army | Yes | A round of orders at all military buildings, up to 24 soldiers, as far as the bank and the houses allow. Not yet seen in a game. |
| Militia, spear, archer, skirmisher, scout and knight lines, rams, mangonels, scorpions, petards, trebuchets, unique unit | Yes | With their upgrades. |
| Camels, elephants, eagles, steppe lancers, cavalry archers, hand cannons, bombard cannons, monks, ships, siege towers | No | Civilizations built around these play below their strength. |
| Attack-move of all idle soldiers | Yes | |
| Scout exploring | Yes | Auto Scout, once at the start. |
| Trebuchets unpacking, siege protection, retreating, healing | No | |
| Control groups | Yes | The agent's army is on 0, 9, 8 and 7; 1 and 2 are the player's. |
| Formations, stances, patrol | No | The game's defaults. |

## Modes and maps

| Feature | Covered | How |
|---|---|---|
| Random map on land, standard resources | Yes | The only kind played so far. |
| Conquest victory | Yes | |
| Water and island maps | No | No ships at all: avoid them. |
| Nomad starts | No | The agent can't build the first Town Center. |
| An enemy's Wonder or relic victory countdown | Yes | Reads the pennant under the top bar at the right (whose, and how many years), sends the army at that enemy, tells the strategist. Read right on 28 saved frames; then orders it at the monastery or Wonder itself; the answer to it is not yet seen in a game. |
| Regicide, King of the Hill, Wonder Race, Relic victory, Battle Royale | No | Avoid them. |
| Death Match, Empire Wars, high resources | Partly | Starts from whatever is there; never tried. |
| Treaty | Partly | Not known to the agent: an army may be sent early and turn back. |
| Population limit | Partly | Assumed 200. |
| Locked teams, locked speed | Yes | Recommended for the lobby. |
