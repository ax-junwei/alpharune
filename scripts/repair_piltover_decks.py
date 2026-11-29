#!/usr/bin/env python3
"""
Repair Piltover Archive imports for Alpharune DeckValidator compatibility:
- Add Neeko: section from API additionalLegends
- Remap known PA card names to Alpharune printed names
- Import Riven decks (missed due to API query glitch)
- Re-validate via riftbound_tests logic is separate; this only rewrites files

Also backfills legends that lose decks after repair by fetching next most-viewed.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

API = "https://piltoverarchive.com/api/external/v1"
HEADERS = {
    "Origin": "https://piltoverarchive.com",
    "Referer": "https://piltoverarchive.com/",
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
}
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "decks" / "piltover-archive"
DELAY = 0.25

# Piltover Archive display name → Alpharune CardDef name
NAME_REMAP = {
    "Master Yi, Honed": "Yi, Honed",
    "Master Yi, Meditative": "Yi, Meditative",
    "Stagazer": "Stargazer",
}


def api(endpoint: str, method: str = "GET", data: dict | None = None) -> dict:
    req = Request(f"{API}{endpoint}", method=method)
    for k, v in HEADERS.items():
        req.add_header(k, v)
    if data is not None:
        req.data = json.dumps(data).encode()
    with urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\s-]", "", name.lower())
    return re.sub(r"\s+", "_", slug.strip())[:50]


def resolve_variants(variant_ids: list[str]) -> dict[str, dict]:
    if not variant_ids:
        return {}
    time.sleep(DELAY)
    data = api("/cards/batch", method="POST", data={"ids": variant_ids})
    out = {}
    for card in data.get("data", []):
        name = card["card"]["name"]
        name = NAME_REMAP.get(name, name)
        out[card["id"]] = {
            "name": name,
            "variant_number": card.get("variantNumber", ""),
            "type": card["card"].get("type", ""),
        }
    return out


def cards_from_section(entries: list, card_info: dict, qty_key: str = "quantity") -> list[tuple[int, str]]:
    result = []
    for e in entries:
        info = card_info.get(e["variantId"])
        if not info:
            continue
        qty = e.get(qty_key, 1) if qty_key else 1
        if qty_key is None:
            qty = 1
        result.append((qty if qty else 1, info["name"]))
    return result


def convert_deck(detail: dict, legend_name: str) -> str | None:
    """Convert API deck detail to Alpharune text. Returns None if structurally invalid."""
    variant_ids = []
    for section in ("champions", "battlefields", "runes", "maindeck", "sideboard"):
        for e in detail.get(section, []) or []:
            variant_ids.append(e["variantId"])
    # additionalLegends may already include resolved card names
    card_info = resolve_variants(variant_ids)

    champions = cards_from_section(detail.get("champions", []) or [], card_info)
    if not champions:
        return None
    battlefields = cards_from_section(detail.get("battlefields", []) or [], card_info, qty_key=None)
    runes = cards_from_section(detail.get("runes", []) or [], card_info)
    main = cards_from_section(detail.get("maindeck", []) or [], card_info)
    side = cards_from_section(detail.get("sideboard", []) or [], card_info)

    main_count = sum(q for q, _ in main) + 1  # champion
    rune_count = sum(q for q, _ in runes)
    if main_count != 40 or rune_count != 12 or len(battlefields) != 3:
        return None

    # Detect unresolved cards (variant missing from batch)
    expected = (
        len(detail.get("champions", []) or [])
        + len(detail.get("battlefields", []) or [])
        + len(detail.get("runes", []) or [])
        + len(detail.get("maindeck", []) or [])
        + len(detail.get("sideboard", []) or [])
    )
    got = len(champions) + len(battlefields) + len(runes) + len(main) + len(side)
    if got < expected:
        return None

    lines = [
        "Legend:",
        f"1 {legend_name}",
        "",
        "Champion:",
        f"1 {champions[0][1]}",
        "",
        "MainDeck:",
    ]
    for q, n in sorted(main, key=lambda x: (-x[0], x[1])):
        lines.append(f"{q} {n}")
    lines.append("")
    lines.append("Battlefields:")
    for _, n in battlefields:
        lines.append(f"1 {n}")
    lines.append("")
    lines.append("Runes:")
    for q, n in sorted(runes, key=lambda x: (-x[0], x[1])):
        lines.append(f"{q} {n}")

    if side:
        lines.append("")
        lines.append("Sideboard:")
        for q, n in sorted(side, key=lambda x: (-x[0], x[1])):
            lines.append(f"{q} {n}")

    # Neeko additional legends
    add = detail.get("additionalLegends") or []
    has_neeko = any(n == "Neeko, Blending In" for _, n in main + side)
    if has_neeko:
        neeko_names = []
        for entry in add:
            # Already-resolved form from detail endpoint
            if "card" in entry and entry["card"].get("name"):
                neeko_names.append(entry["card"]["name"])
            elif "variantId" in entry:
                # Should not happen on detail; resolve if needed
                pass
        if len(neeko_names) != 3:
            return None  # Neeko deck without 3 legends — skip
        lines.append("")
        lines.append("Neeko:")
        for name in neeko_names:
            lines.append(f"1 {name}")

    return "\n".join(lines)


def rewrite_text_remaps(path: Path) -> bool:
    text = path.read_text()
    new = text
    for old, new_name in NAME_REMAP.items():
        new = new.replace(old, new_name)
    if new != text:
        path.write_text(new)
        return True
    return False


def fetch_legend_decks(legend_name: str, limit: int = 40) -> list[dict]:
    time.sleep(DELAY)
    # Prefer short query term (champion first word) — full legend name can 500
    q = legend_name.split(",")[0].strip()
    params = urlencode(
        {"q": q, "isLegal": "true", "sort": "views", "dir": "desc", "limit": limit}
    )
    data = api(f"/decks?{params}")
    return [
        d
        for d in data.get("data", [])
        if d.get("legend", {}).get("name") == legend_name
    ]


def import_for_legend(legend_name: str, need: int = 10) -> dict:
    legend_slug = slugify(legend_name)
    legend_dir = OUT / legend_slug
    legend_dir.mkdir(parents=True, exist_ok=True)

    # Clear existing so numbering is clean for re-import of this legend
    for f in legend_dir.glob("*.txt"):
        f.unlink()

    decks = fetch_legend_decks(legend_name, limit=40)
    imported = []
    skipped = []
    for summary in decks:
        if len(imported) >= need:
            break
        try:
            time.sleep(DELAY)
            detail = api(f"/decks/{summary['id']}")
        except HTTPError as e:
            skipped.append({"name": summary.get("name"), "reason": f"fetch {e.code}"})
            continue
        text = convert_deck(detail, legend_name)
        if text is None:
            skipped.append({"name": summary.get("name"), "reason": "structure/neeko/resolve"})
            continue
        idx = len(imported) + 1
        fname = f"{idx:03d}_{slugify(summary.get('name', 'deck'))}.txt"
        (legend_dir / fname).write_text(text)
        imported.append(
            {
                "file": fname,
                "id": summary["id"],
                "name": summary.get("name"),
                "views": summary.get("views"),
            }
        )
        print(f"  ✓ {summary.get('name', '')[:55]} ({summary.get('views')} views)")
    return {
        "legend": legend_name,
        "imported": len(imported),
        "skipped": skipped,
        "files": imported,
    }


def patch_neeko_files() -> list[str]:
    """Re-fetch Neeko decks that lack a Neeko: section and rewrite them."""
    fixed = []
    for path in OUT.rglob("*.txt"):
        text = path.read_text()
        if "Neeko, Blending In" not in text:
            continue
        if re.search(r"^Neeko:", text, re.M):
            continue
        # Find deck by searching PA with legend + file stem is unreliable;
        # re-import whole legend directory for legends with broken Neeko decks.
        fixed.append(str(path.relative_to(OUT)))
    return fixed


def main() -> int:
    report_path = OUT / "import_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    print("Applying local name remaps...")
    remap_count = 0
    for path in OUT.rglob("*.txt"):
        if rewrite_text_remaps(path):
            remap_count += 1
    print(f"  remapped {remap_count} files")

    # Re-import legends that need Neeko fix, Riven, and Master Yi Wuju Master
    # Also re-import legends that had parse failures after remaps may still fail
    # (Stagazer remap handles one; Master Yi remaps handle others)
    legends_to_refresh = [
        "Riven, The Exile",
        "Master Yi, Wuju Master",
        # Neeko-containing decks that failed validation
        "Ahri, Nine-Tailed Fox",
        "K'Sante, Pride of Nazumah",
        "Leona, Radiant Dawn",
        "Fiora, Grand Duelist",
        "Jayce, Defender of Tomorrow",
        "Pyke, Bloodharbor Ripper",
        # Unknown-card legends after remap may still need backfill
        "Master Yi, Wuju Bladesman",
        "Zed, Master of Shadows",
        "Ambessa, Matriarch of War",
    ]

    refresh_results = []
    for legend in legends_to_refresh:
        print(f"\nRe-importing {legend}...")
        try:
            result = import_for_legend(legend, need=10)
            refresh_results.append(result)
            # Update report
            report.setdefault("legends", {})[legend] = {
                "imported": result["imported"],
                "skipped": len(result["skipped"]),
            }
            if result["imported"] < 10:
                report["legends"][legend]["note"] = f"Only {result['imported']} legal decks found"
        except Exception as e:
            print(f"  ERROR: {e}")
            report.setdefault("legends", {})[legend] = {
                "imported": 0,
                "skipped": 0,
                "error": str(e),
            }

    # Recount totals
    total_imported = sum(1 for _ in OUT.rglob("*.txt"))
    report["total_imported"] = total_imported
    report["total_legends"] = len([p for p in OUT.iterdir() if p.is_dir()])
    report["repair"] = {
        "remapped_files": remap_count,
        "refreshed_legends": refresh_results,
        "name_remaps": NAME_REMAP,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nDone. {total_imported} deck files on disk. Report updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
