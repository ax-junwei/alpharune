#!/usr/bin/env python3
"""Import fetched RiftDecks decklists into internal/tournament-data."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(
    "/home/ubuntu/.cursor/projects/agent-repos-alpharune/uploads/"
    "riftdecks-fetched-decks_532e.json"
)
OUT = ROOT / "internal" / "tournament-data"

# Events to import (fully fetched post-Nov-23)
TARGET_IDS = {"20013", "19971", "19852", "19851", "20024"}

REGION_BY_COUNTRY = {
    "AT": "EU",
    "IT": "EU",
    "MY": "APAC",
    "CN": "APAC",
}

# RiftDecks → Alpharune engine names
NAME_MAP = {
    "Jarvaniv, Exemplar of Demacia": "Jarvan IV, Exemplar of Demacia",
    "Reksai, Void Burrower": "Rek'Sai, Void Burrower",
    "Reksai, Breacher": "Rek'Sai, Breacher",
    "Reksai, Swarm Queen": "Rek'Sai, Swarm Queen",
    "Ksante, Pride of Nazumah": "K'Sante, Pride of Nazumah",
    "Ksante, Dauntless": "K'Sante, Dauntless",
    "Ksante, Courageous": "K'Sante, Courageous",
    "Kai'sa, Daughter of the Void": "Kai'Sa, Daughter of the Void",
    "Kai'sa, Survivor": "Kai'Sa, Survivor",
    "Kai'sa, Evolutionary": "Kai'Sa, Evolutionary",
    "Kai'sa, Rebel": "Kai'Sa, Rebel",
}

# Cards with multiple printings — first printing loads without #id.
# Document in header; only pin #id when existing convention requires it.
MULTI_PRINT_NOTES = {
    "Pouty Poro": "RiftDecks does not name a printing; Pouty Poro loads #13 (also #776)",
    "Lonely Poro": "RiftDecks does not name a printing; Lonely Poro loads #359 (also #777)",
    "Seal of Discord": "RiftDecks does not name a printing; Seal of Discord loads #204 (also #545)",
}

# Cards banned from 2026-11-23 (Radiance banlist)
BANNED_FROM_20261123 = {
    "Nocturne, Horrifying",
    "Rhasa the Sunderer",
    "Riven, Broken Blade",
    "Stellacorn Herder",
    "Zhonya's Hourglass",
    "Emperor's Dais",
    "Star Spring",
    "Dazzling Aurora",
    "Baited Hook",
    "Brynhir, Thundersong",
}

EVENT_SLUGS = {
    "20013": "tcgdealers-radiance-skirmish-i-2026-11-28",
    "19971": "saturday-afternoon-summoner-skirmish-november-2026-11-28",
    "19852": "ka-alliance-points-tournament-fat-pack-showdown-2026-11-26",
    "19851": "destined-legends-challenge-autowin-t1-gift-box-showdown-2026-11-26",
    "20024": "shuffle-radiance-nexus-night-4-2026-11-28",
}

DATE_DISPLAY = {
    "2026-11-28": "November 28, 2026",
    "2026-11-26": "November 26, 2026",
}


# Homoglyphs RiftDecks sometimes uses in player names (Cyrillic → Latin).
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ї": "i", "ё": "e", "А": "A", "Е": "E", "О": "O", "Р": "P",
    "С": "C", "У": "Y", "Х": "X", "І": "I",
})


def slugify_player(name: str) -> str:
    # Map common Cyrillic lookalikes, then NFKD-strip combining marks.
    mapped = name.translate(_HOMOGLYPHS)
    nfkd = unicodedata.normalize("NFKD", mapped)
    ascii_ish = "".join(c for c in nfkd if not unicodedata.combining(c))
    out = []
    for c in ascii_ish:
        if c.isascii() and (c.isalnum() or c in " -_."):
            out.append(c.lower() if c.isalnum() or c in "._" else "-")
        elif not c.isascii():
            # Keep CJK as-is for filename (UTF-8 ok in repo)
            if "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf" or "\u3040" <= c <= "\u30ff":
                out.append(c)
            else:
                out.append("-")
        else:
            out.append("-")
    s = "".join(out)
    s = re.sub(r"[-_.]+", "-", s).strip("-")
    return s or "player"


def map_name(name: str) -> tuple[str, str | None]:
    """Return (engine_name, optional note)."""
    if name in NAME_MAP:
        mapped = NAME_MAP[name]
        note = f"source spells this card {name}; written as {mapped}"
        return mapped, note
    return name, None


def count_entries(items) -> int:
    total = 0
    for c in items or []:
        if isinstance(c, dict):
            total += int(c.get("count", 1))
        else:
            total += 1
    return total


def placement_label(rank) -> str:
    if rank is None:
        return "unranked"
    s = str(rank).strip()
    if s.endswith(("st", "nd", "rd", "th")):
        return f"{s} place"
    try:
        n = int(s)
    except ValueError:
        return s
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf} place"


def placement_num(rank) -> int:
    s = str(rank)
    m = re.match(r"(\d+)", s)
    return int(m.group(1)) if m else 0


def format_section_lines(items, notes: list[str]) -> list[str]:
    lines = []
    for c in items or []:
        if isinstance(c, dict):
            count = int(c.get("count", 1))
            raw = c["name"]
        else:
            count = 1
            raw = c
        name, note = map_name(raw)
        if note:
            notes.append(note)
        if name in MULTI_PRINT_NOTES:
            notes.append(MULTI_PRINT_NOTES[name])
        lines.append(f"{count} {name}")
    return lines


def all_card_names(deck: dict) -> list[str]:
    names = []
    if deck.get("legend"):
        names.append(map_name(deck["legend"])[0])
    if deck.get("champion"):
        names.append(map_name(deck["champion"])[0])
    for sec in ("main_deck", "runes", "sideboard"):
        for c in deck.get(sec) or []:
            raw = c["name"] if isinstance(c, dict) else c
            names.append(map_name(raw)[0])
    for bf in deck.get("battlefields") or []:
        raw = bf["name"] if isinstance(bf, dict) else bf
        names.append(map_name(raw)[0])
    return names


def legal_line(deck: dict) -> tuple[str, list[str]]:
    """Return (# legal: text, extra header notes)."""
    extras = []
    banned = sorted({n for n in all_card_names(deck) if n in BANNED_FROM_20261123})
    incomplete = bool(deck.get("incomplete_on_source"))
    sb = count_entries(deck.get("sideboard"))
    main = count_entries(deck.get("main_deck"))
    runes = count_entries(deck.get("runes"))
    bf = len(deck.get("battlefields") or [])
    reported = deck.get("reported_card_count")

    if incomplete:
        extras.append(
            f"incomplete_on_source: RiftDecks reports {reported} cards "
            f"(main={main}, battlefields={bf}, runes={runes}, sideboard={sb})"
        )
        if sb == 0:
            extras.append("sideboard empty on source")
        elif sb < 10:
            extras.append(f"sideboard short on source ({sb} cards)")

    if banned:
        legal = (
            "Not legal in Standard Constructed on 2026-11-23. "
            + "Banned: "
            + "; ".join(banned)
        )
        extras.append("banned in this list from 2026-11-23: " + "; ".join(banned))
    elif incomplete and (main + 1 != 40 or runes != 12 or bf != 3):
        # Constructed shape broken beyond short sideboard
        legal = (
            f"Incomplete on source (reported {reported} cards); "
            "constructed shape may fail DeckValidator"
        )
    elif incomplete:
        legal = (
            f"Legal constructed shape aside from incomplete sideboard on source "
            f"(reported {reported} cards, sideboard {sb})"
        )
    else:
        legal = "Legal in Standard Constructed (pending DeckValidator 2026-11-23)"

    return legal, extras


def write_deck(event: dict, deck: dict, dest_dir: Path) -> Path:
    notes: list[str] = []
    place_n = placement_num(deck.get("rank"))
    player = deck.get("player") or "unknown"
    player_slug = slugify_player(player)
    fname = f"{place_n:03d}-{player_slug}.txt"
    path = dest_dir / fname

    country = event.get("country") or ""
    region = REGION_BY_COUNTRY.get(country, country or "unknown")
    date = event["date"]
    date_disp = DATE_DISPLAY.get(date, date)
    record = deck.get("record") or "not stated"

    legal, extra_notes = legal_line(deck)
    notes.extend(extra_notes)

    legend_raw = deck.get("legend") or ""
    champ_raw = deck.get("champion") or ""
    legend, lnote = map_name(legend_raw)
    champ, cnote = map_name(champ_raw)
    if lnote:
        notes.append(lnote)
    if cnote:
        notes.append(cnote)

    main_lines = format_section_lines(deck.get("main_deck"), notes)
    bf_items = deck.get("battlefields") or []
    bf_as_dicts = [
        {"count": 1, "name": (b if isinstance(b, str) else b["name"])} for b in bf_items
    ]
    bf_lines = format_section_lines(bf_as_dicts, notes)
    rune_lines = format_section_lines(deck.get("runes"), notes)
    sb_lines = format_section_lines(deck.get("sideboard"), notes)

    # Deduplicate notes while preserving order
    seen = set()
    uniq_notes = []
    for n in notes:
        if n not in seen:
            seen.add(n)
            uniq_notes.append(n)

    header = [
        f"# event: {event['name']}",
        f"# date: {date_disp}",
        f"# placement: {placement_label(deck.get('rank'))}",
        f"# player: {player}",
        f"# record: {record}",
        f"# region: {region}",
        f"# country: {country}",
    ]
    if deck.get("deck_name"):
        header.append(f"# deck name: {deck['deck_name']}")
    header.extend(
        [
            f"# source: {deck.get('deck_url')}",
            f"# results: {event['url']}",
            f"# pulled: {SOURCE.get('fetched_at', '2026-11-29')}",
            f"# organizer: {event.get('organizer') or 'not stated'}",
            f"# players: {event.get('players')}",
            f"# legal: {legal}",
        ]
    )
    for n in uniq_notes:
        header.append(f"# note: {n}")

    body = [
        "",
        "Legend:",
        f"1 {legend}",
        "",
        "Champion:",
        f"1 {champ}",
        "",
        "MainDeck:",
        *main_lines,
        "",
        "Battlefields:",
        *bf_lines,
        "",
        "Runes:",
        *rune_lines,
        "",
        "Sideboard:",
        *sb_lines,
        "",
    ]

    path.write_text("\n".join(header + body), encoding="utf-8")
    return path


SOURCE = {}


def main() -> None:
    global SOURCE
    data = json.loads(SRC.read_text(encoding="utf-8"))
    SOURCE = data
    written = []
    for event in data["events"]:
        eid = str(event["event_id"])
        if eid not in TARGET_IDS:
            continue
        slug = EVENT_SLUGS[eid]
        dest = OUT / slug
        if dest.exists():
            raise SystemExit(f"Refusing to overwrite existing directory: {dest}")
        dest.mkdir(parents=True)
        decks = event.get("decks") or []
        if len(decks) != event.get("decks_with_full_lists"):
            print(f"WARN {eid}: decks={len(decks)} vs decks_with_full_lists={event.get('decks_with_full_lists')}")
        for deck in decks:
            path = write_deck(event, deck, dest)
            written.append(path)
            print(f"wrote {path.relative_to(ROOT)}")
    print(f"\nWrote {len(written)} decks across {len(TARGET_IDS)} events")
    # Save a compact index for the validator step
    index = {
        "events": [
            {
                "event_id": eid,
                "slug": EVENT_SLUGS[eid],
                "dir": str(OUT / EVENT_SLUGS[eid]),
            }
            for eid in sorted(TARGET_IDS)
        ],
        "files": [str(p) for p in written],
    }
    (OUT / "_import_index_2026-11-29.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
