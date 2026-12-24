"""Check every game setting, hotkey and mod before a game. Reads files only.

    uv run --no-sync --package gameplay-agent python -m gameplay_agent.startup_check [--all]

Every setting the game stores is accounted for: `RULES` lists those the agent depends
on, `NO_EFFECT` those it doesn't. A name in neither is reported, which is how a game
update that adds a setting gets noticed.

"must" settings stop the agent; "should" ones are printed and it plays on. The numbers
were read from the PC the agent has played on. Where a menu's order was used to guess
what a number means, the reason says so.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Literal

import structlog

from .game_files import (
    Hotkey,
    enabled_mods,
    profile_folder,
    read_hotkeys,
    read_options,
)
from .policy.catalog import SPECS
from .select_all import SELECT_ALL_MODIFIERS

log = structlog.stdlib.get_logger()
Level = Literal["must", "should"]


@dataclass(frozen=True, slots=True)
class Rule:
    level: Level
    wanted: tuple[int, ...]
    why: str
    fix: str


@dataclass(frozen=True, slots=True)
class Finding:
    level: Level
    name: str
    detail: str
    fix: str


def _rule(level: Level, wanted: int | tuple[int, ...], why: str, fix: str) -> Rule:
    return Rule(level, (wanted,) if isinstance(wanted, int) else wanted, why, fix)


_LOOK = "the picture recognition has only been tried with this picture setting"
RULES: dict[str, Rule] = {
    # Without these the agent's input or reading goes wrong.
    "GameLanguage": _rule("must", 2, "the agent reads English text", "Options > Interface > Game Language: English"),
    "Mouse Two Button": _rule("must", 1, "orders are given with the right button", "Options > Interface > Two Button Mouse: on"),
    "Input Mode": _rule("must", 0, "the agent plays with mouse and keyboard", "Set the input mode to mouse and keyboard"),
    "InterfaceType": _rule("must", 0, "the controller layout moves everything on screen", "Use the mouse and keyboard interface"),
    # Reading the screen.
    "Mode Display": _rule("should", 2, "only Full desktop has been played with", "Options > Graphics > Display Mode: Full desktop"),
    "UI Scale": _rule("should", 100, "numbers and buttons are found at this size", "Options > Interface > In-game HUD Scale: 100%"),
    "Game Render Scale": _rule("should", 100, _LOOK, "Options > Graphics > Resolution scale: 100%"),
    "Color Blind Option": _rule("should", 0, "it changes the player colours", "Options > Interface > Color Blind Mode: off"),
    "UniquePlayerColors": _rule("should", 1, "players are told apart by colour", "Options > Interface > Unique Player Colors: on"),
    "UseSansSerifFont": _rule("should", 0, "the number reader learned the normal font", "Options > Interface > Sans Serif Font: off"),
    "UseSmoothSerifFont": _rule("should", 0, "the number reader learned the normal font", "Options > Interface > Smooth Serif Font: off"),
    "ReadabilityPanels": _rule("should", 1, "the dark box behind the scores makes them readable", "Options > Interface > Readability Panels: on"),
    "Rollover Text": _rule("should", 1, "prices are read from the help panel", "Options > Interface > Tooltip Position: on"),
    "HelpRollover": _rule("should", 1, "prices are read from the help panel", "Options > Interface > Tooltip Position: as before"),
    "SmallTrees": _rule("should", 0, "the recognition learned normal trees, so wood may be missed", "Options > Graphics > Small Trees: off"),
    "Terrain Grid": _rule("should", 0, "grid lines are drawn over everything", "Options > Graphics > Terrain Grid Display: off"),
    "BuildingRangeIndicator": _rule("should", 2, "range circles are drawn over the map", "Options > Graphics > Range Indicator: Never Show"),
    "Glow Highlights": _rule("should", 0, _LOOK, "Options > Game > Object Highlights: as on the tested PC"),
    "Graphics 2x": _rule("should", 0, _LOOK, "Options > Graphics > Enhanced Graphics (UHD): off"),
    "EdgeBlur": _rule("should", 0, "blur hides small units", "Options > Graphics > Depth of Field: off"),
    "Vignette": _rule("should", 0, _LOOK, "Options > Graphics > Vignette: off"),
    "Gamma Setting": _rule("should", 0, _LOOK, "Options > Graphics > Gamma Intensity: default"),
    # Playing.
    "Old RMB Scroll": _rule("should", 0, "right clicks could move the view instead of giving orders", "Options > Game > Old RMB Scrolling: off"),
    "VillagerDoubleClick": _rule("should", 2, "two quick clicks on one villager would grab them all (2 = Disabled, from the menu's order)", "Options > Game > Villager Double-Click: Disabled"),
    "AutomaticFarmReseed": _rule("should", 1, "farms must replant themselves", "In a game: Mill > Automatically Reseed Farms: on"),
    "Offensive Posture": _rule("should", 1, "soldiers must defend themselves", "Options > Game > Offensive posture: on"),
    "Deleting Objects Warnings": _rule("should", 1, "guards against deleting units by mistake", "Options > Interface > Safe Delete: on"),
    "FrameLimit": _rule("should", tuple(range(1, 61)), "game and recognition share the graphics chip: detection took 0.47 s in a game against 0.14 s alone", "Options > Graphics > frame rate limit: 60 or less"),
}

_NO_EFFECT_GROUPS: dict[str, str] = {
    "sound, voice and chat": "Audio Taunts|Audio Volume Music|Audio Volume Sound|Audio Volume Voice|Audio Volume Narrator|Soundtrack Playlist|New Taunt|TauntText|Taunt Combo Inline|Mute on Focus Lost|PreviousChatSpeechToText|PreviousChatTextToSpeech|PreviousGameSpeechSynthesis|VoiceChatToText|VoiceChat|VoiceChatSelfEnabled|VoiceChatMigrated|SpeechToText|TextToSpeech|TextToSpeechVoice|TextVoicePreference|SpeechToTextDisplayNumItems|SpeechToTextDisplayTime|SpeechToTextDisplayTextSize|SpeechToTextDisplayBackgroundTransparency",
    "narration": "Accessibility Menus|Accessibility Game|Accessibility Chat|Accessibility Tooltip Game|Accessibility Tooltip Menu|AccessibilityScenarioSlideshow|AccessibilityUnitName|AccessibilityResourceName",
    "controller only": "RadialHoldMode|Magnetism|MagnetismStrength|MagnetismSnap|Alternative controls Bumpers|Alt controls Split/Select|LooseCursorMode|MarqueeSize|MarqueeSpeed|GamepadCursorScale|GamepadCursorTransparency|GamepadAllowRumble|GamepadReticleSize|Gamepad Scroll Speed|Gamepad Camera Accel|AutoNavPoints|AutoNavTownCenter|AutoNavWonder|AutoNavRelicTemple|AutoNavCastle|MinimapReticleSpeed|MinimapInertia|MinimapCameraLock|BuildModeBehaviour|XGameStreamingOnscreenKeyboard|QuickFindActiveVillagers|QuickFindIdleMilitary|QuickFindNavalUnits|QuickFindPressBehaviour|QuickFindSnapBehaviour|ZoomToReticle|VillagerDoublePress|VillagerJobDoublePress|RightStickMode|ControlGroupFlickSelection|DirectControlGroupShortcut|ControlGroupCount|FindMenuPages|TVMarginSafeZone|UnitSelectedUnitTargeted|UnitSelectedBuildingTargeted|WallPlacementBehaviour|BuildingPlacementGridSnap|EasySelectVillager",
    "menus, accounts and bookkeeping": "Mod Verify Autoclose|Old Files Relocated|Record Campaign Games|Last Selected Campaign|DatasetIM|PublishedIM|MyMods|SubscribedBM|DatasetBM|PublishedMM|DatasetMM|PreviousSteamLanguage|PreviousOSLanguage|PlayedTutorial|Played3KIntro|ScenarioSlideShowSlabText|IsClanMember|LastHotkeyDefaultSelected|MultiplayerTab|DisableUGCWarning|DisableCAWarning|LinkedXBLAccount|RatingAndReviewCount2|Tech Tree Preview|Timed Event ID|Timed Event End Time|MultiplayerPopup|NewToPerth|FTPRecommendedStage|CrossplayEnabled|MSALoginRequested|MultiplayerEulaRequired|SelfAssessmentTier|CutsceneSubtitlesDisabled|Overflow Text Scrolling Speed|CheckNumberOfOptions|FreshStart|StartupGame|Flight News|Last Option Panel|PC Rating|Show Advanced Graphics Options|Min Spec Message Skip|LastRunBuildVersion|EnableFriendRequests|MoreContentLastSeenDLC",
    "view and mouse: the agent sets the zoom and never scrolls by mouse": "Scroll Speed|Mouse Clamp|Click Drag Scroll Button|Camera Accel|ZoomToCursor|Default Zoom|MaximumZoom|Mouse Cursor Size",
    "ways to play the agent doesn't use": "Mode Garrisoning|RightClickGarrison|Instant Waypoints|Easy Drag Military|Selection Modifiers|ShiftAppendGroups|Control Group Icons|Mode Advanced Buttons|EscMenu|AutoBuildFarms",
    "extra marks and texts, seen in the games played so far": "Green Health Bars|Health Bars|Health Bar Visibility|HealthBarScale|OldHealthBars|GlobalQueueOption|DisplayFutureItems|Notifications/Tooltips|ExtendNotificationDuration|ExtendedUnitStats|RemainingPopulationAlert|HoverInfo|Resource Gauge|TooltipSize|BuildingRangeIndicatorColor|Terrain Grid Behavior|Terrain Grid Color|IdlePointers|PathingLine|SelectionIcon",
    "read from the screen during the game": "Game Speed|ResolutionX|ResolutionY|Windowed X Pos|Windowed Y Pos|Windowed Width|Windowed Height|Display Id",
    "small picture effects": "AntiAlias|AntiAlias UI|AntiAlias Text|Fog|Fog Intensity|Fog Border|Fog Border Intensity|Bloom|Bloom Intensity|Cool Destructions|Particles|Disable Render Scale Adjust|Render Vsync|Render 3D Water|Edge Blur Intensity|Color Correction|Color Correction Intensity|Distance Fog|Distance Fog Intensity|Vignette Intensity|Unsharp|Unsharp Intensity|Beach Waves|Blood|Graphics Preset|Fps Max v4.8|Frame Limit",
}
NO_EFFECT: dict[str, str] = {
    name: group for group, names in _NO_EFFECT_GROUPS.items() for name in names.split("|")
}

# Mods that redraw what the recognition looks at.
_PICTURE_MOD = re.compile(r"tree|plant|bamboo|remover|terrain|grid|sprite|skin|texture|ui\b|hud", re.I)

# The game's text ID of each command the agent presses a key for.
_GOTO_IDS = {
    ("", "h"): 19026, ("ctrl", "b"): 19269, ("ctrl", "a"): 19270, ("ctrl", "l"): 19271,
    ("ctrl", "k"): 19272, ("ctrl", "s"): 19275, ("ctrl", "i"): 19276, ("ctrl", "u"): 19277,
    ("ctrl", "v"): 19290, ("ctrl", "g"): 19291, ("ctrl", "z"): 19292,
}
# "Select all" of the same buildings: the same letter with Ctrl and Shift.
_SELECT_ALL_IDS = {
    "h": 19021, "b": 19014, "a": 19015, "l": 19016, "k": 19017, "v": 19018, "s": 19132,
    "u": 19133, "i": 19155, "g": 19156, "z": 19157,
}
_COMMAND_IDS: dict[int, str] = {
    19213: "build_house", 19236: "build_mill", 19283: "build_lumber_camp",
    19288: "build_mining_camp", 19200: "build_farm", 19064: "build_barracks",
    19062: "build_archery_range", 19206: "build_stable", 19063: "build_blacksmith",
    19237: "build_market", 19205: "build_siege_workshop", 19065: "build_monastery",
    19208: "build_university", 19066: "build_castle", 19201: "build_tower",
    19238: "build_town_center",
    19054: "queue_villager", 19035: "train_militia", 19034: "train_spearman",
    19038: "train_archer", 19043: "train_skirmisher", 19030: "train_knight",
    19056: "train_battering_ram", 19285: "train_mangonel", 19049: "train_scorpion",
    19321: "train_trebuchet", 19069: "train_petard", 19322: "train_unique_unit",
    19336: "advance_to_feudal advance_to_castle advance_to_imperial",
    19333: "research_loom", 19334: "research_wheelbarrow research_hand_cart",
    19451: "research_man_at_arms research_long_swordsman research_two_handed_swordsman research_champion",
    19452: "research_pikeman research_halberdier", 19456: "research_arson",
    19458: "research_crossbowman research_arbalester", 19459: "research_elite_skirmisher",
    19461: "research_thumb_ring", 19464: "research_light_cavalry research_hussar",
    19465: "research_cavalier research_paladin", 19468: "research_bloodlines",
    19469: "research_husbandry", 19475: "research_capped_ram research_siege_ram",
    19476: "research_onager research_siege_onager", 19477: "research_heavy_scorpion",
    19080: "research_elite_unique_unit", 19083: "research_hoardings",
    19084: "research_sappers", 19085: "research_conscription",
    19337: "research_horse_collar research_heavy_plow research_crop_rotation", 19060: "train_scout_cavalry",
    19338: "research_gold_mining research_gold_shaft_mining", 19340: "research_double_bit_axe research_bow_saw research_two_man_saw",
    19470: "research_forging research_iron_casting research_blast_furnace",
    19473: "research_fletching research_bodkin_arrow research_bracer",
    19471: "research_scale_mail_armor research_chain_mail_armor research_plate_mail_armor",
    19472: "research_scale_barding_armor research_chain_barding_armor research_plate_barding_armor",
    19474: "research_padded_archer_armor research_leather_archer_armor research_ring_archer_armor",
    19488: "research_masonry research_architecture", 19489: "research_treadmill_crane",
    19490: "research_heated_shot", 19491: "research_ballistics", 19492: "research_chemistry",
    19493: "research_siege_engineers", 19495: "research_murder_holes",
}
_ID_BY_ACTION = {action: text for text, actions in _COMMAND_IDS.items() for action in actions.split()}
# Keys pressed outside the action catalog: what for, text ID, key, modifiers.
_FIXED_KEYS: tuple[tuple[str, int, str, tuple[str, ...]], ...] = (
    ("open economic buildings", 19214, "q", ()),
    ("open military buildings", 19215, "w", ()),
    ("select the next idle villager", 19023, ".", ()),
    ("select all idle villagers", 19077, ".", ("shift",)),
    ("select the scout", 19068, ",", ()),
    ("scout by itself", 19350, "g", ()),
    ("select all military buildings", 19003, "space", ("ctrl", "shift")),
    ("go to the market", 19027, "m", ("ctrl",)),
    ("select every market", 19131, "m", ("ctrl", "shift")),
    ("sell food", 19102, "d", ()), ("sell wood", 19103, "s", ()), ("sell stone", 19104, "f", ()),
    ("buy food", 19111, "c", ()), ("buy wood", 19112, "x", ()), ("buy stone", 19113, "v", ()),
    ("select idle soldiers", 19140, ",", ("ctrl",)),
    ("select all soldiers", 19076, ",", ("shift",)),
    *(
        entry
        for key, make, add, select in (
            ("0", 181037, 181088, 181048), ("9", 19252, 181087, 19262),
            ("8", 19251, 181086, 19261), ("7", 19250, 181085, 19260),
        )
        for entry in (
            (f"make army group {key}", make, key, ("ctrl",)),
            (f"add to army group {key}", add, key, ("shift",)),
            (f"select army group {key}", select, key, ()),
        )
    ),
    ("ring the town bell", 19319, "b", ()),
    ("all villagers back to work", 400018, "v", ()),
    ("end the town bell", 19324, "f", ()),
    ("attack-move", 200008, "r", ()),
    ("reset the zoom", 19120, "backspace", ("ctrl",)),
    ("show the clock", 19010, "f11", ()),
    ("show the scores", 19268, "s", ("alt",)),
    ("normal minimap", 19295, "n", ("alt",)),
    ("friend or foe colours", 19327, "g", ("alt",)),
)


def check_settings(options: dict[str, int]) -> list[Finding]:
    findings = []
    for name, rule in RULES.items():
        if name not in options:
            findings.append(Finding("should", name, "the game has not stored it", rule.fix))
        elif options[name] not in rule.wanted:
            findings.append(Finding(rule.level, name, f"is {options[name]}: {rule.why}", rule.fix))
    unknown = sorted(options.keys() - RULES.keys() - NO_EFFECT.keys())
    findings += [
        Finding("should", name, f"is {options[name]}: a setting this check doesn't know yet",
                "Add it to startup_check.py")
        for name in unknown
    ]
    return findings


def _chord(key: str, modifiers: tuple[str, ...] | frozenset[str]) -> str:
    return "+".join((*sorted(modifiers), key)).upper()


def needed_hotkeys() -> list[tuple[str, int | None, str, tuple[str, ...]]]:
    """Every key the agent presses: what for, the game's text ID, the key, the modifiers."""
    needed = [(spec.id, _ID_BY_ACTION.get(spec.id), spec.key, ()) for spec in SPECS if spec.key]
    goto = {(spec.goto_modifiers, spec.goto_key) for spec in SPECS if spec.goto_key}
    needed += [
        (f"go to a building with {_chord(key, held)}", _GOTO_IDS.get(("".join(held), key)), key, held)
        for held, key in sorted(goto)
    ]
    needed += [
        (f"select a building with {_chord(key, SELECT_ALL_MODIFIERS)}", _SELECT_ALL_IDS.get(key),
         key, SELECT_ALL_MODIFIERS)
        for key in sorted({key for _held, key in goto})
    ]
    return [*needed, *_FIXED_KEYS]


def check_hotkeys(hotkeys: list[Hotkey]) -> list[Finding]:
    bound: dict[int, set[tuple[str, frozenset[str]]]] = {}
    for hotkey in hotkeys:
        bound.setdefault(hotkey.text_id, set()).add((hotkey.key, hotkey.modifiers))
    findings = []
    for purpose, text_id, key, modifiers in needed_hotkeys():
        if text_id is None:
            findings.append(Finding("should", purpose, "its hotkey is not in this check", "Add its ID"))
        elif (key, frozenset(modifiers)) not in bound.get(text_id, set()):
            now = ", ".join(sorted(_chord(*b) for b in bound.get(text_id, ()))) or "nothing"
            findings.append(Finding(
                "must", purpose, f"the agent presses {_chord(key, modifiers)}, the game has {now}",
                "Options > Hotkeys: set it to that key",
            ))
    return findings


def check_mods(mods: list[str]) -> list[Finding]:
    changing = [mod for mod in mods if _PICTURE_MOD.search(mod)]
    return [] if not changing else [Finding(
        "should", "Mods", f"may change what things look like: {', '.join(changing)}",
        "Mods > turn them off while the agent plays",
    )]


def check_game() -> list[Finding]:
    """All checks on this PC's files."""
    profile = profile_folder()
    if profile is None:
        return [Finding("should", "Game profile", "no settings found on this PC, so none checked",
                        "Start the game once on this Windows account")]
    findings = []
    for name, check in (
        ("Settings", lambda: check_settings(read_options(profile))),
        ("Hotkeys", lambda: check_hotkeys(read_hotkeys(profile))),
        ("Mods", lambda: check_mods(enabled_mods(profile))),
    ):
        try:
            findings += check()
        except Exception as error:  # A game update can change a file's format.
            findings.append(Finding("should", name, f"could not be read: {error!r}", "Check them by hand"))
    return sorted(findings, key=lambda finding: finding.level)


def report(findings: list[Finding]) -> str:
    if not findings:
        return "Game settings, hotkeys and mods: all as needed."
    marks = {"must": "MUST FIX", "should": "better to fix"}
    return "\n".join(
        f"[{marks[f.level]}] {f.name}: {f.detail}\n    -> {f.fix}" for f in findings
    )


def ready_to_play() -> bool:
    """Print and log the checks. False when a "must" is wrong."""
    findings = check_game()
    print(report(findings))
    blocked = [f.name for f in findings if f.level == "must"]
    log.info("startup_check", must=blocked, should=[f.name for f in findings if f.level == "should"])
    return not blocked


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the game's settings, hotkeys and mods")
    parser.add_argument("--all", action="store_true", help="also list every setting and its value")
    args = parser.parse_args()
    if args.all and (profile := profile_folder()) is not None:
        for name, value in sorted(read_options(profile).items()):
            rule = RULES.get(name)
            print(f"{name} = {value}  ({rule.why if rule else NO_EFFECT.get(name, 'UNKNOWN')})")
        print()
    raise SystemExit(0 if ready_to_play() else 1)


if __name__ == "__main__":
    main()
