#!/usr/bin/env python3
"""Backfill `# region: <CODE>` headers across internal/tournament-data.

Preserves every historical list except adding / confirming region metadata.
Files that already carry a usable `# region:` header are left unchanged.
Also writes a sibling event.json when missing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "internal" / "tournament-data"

# Exact mapping from the Phase 2 brief (directory slug → region).
REGION_BY_DIR = {
    # NA
    "sacramento-showdown-2026-10-24": "NA",
    "ccs-50-000-riftbound-invitational-event-lcqs-2026-11-14": "NA",
    "ldxp-sacramento-nexus-night-constructed-2026-10-23": "NA",
    "ldxp-sacramento-radiance-win-a-case-2026-10-23": "NA",
    "ldxp-sacramento-radiance-win-a-case-2026-10-24": "NA",
    "ldxp-sacramento-radiance-win-a-case-2026-10-25": "NA",
    "ldxp-sacramento-riftbound-challenge-2026-10-25": "NA",
    "chaotic-goods-2k-chaos-cup-2026-10-31": "NA",
    "orlando-showdown-2026-10-31": "NA",
    "gen-g-los-angeles-showdown-2026-11-21": "NA",
    "open-the-vault-riftbound-5k-2026-11-21": "NA",
    "mfg-riftbound-2k-2026-11-22": "NA",
    # EU
    "stuttgart-regional-championship-2026-11-06": "EU",
    "demacia-league-bologna-2026-11-21": "EU",
    "tcgdealers-radiance-skirmish-i-2026-11-28": "EU",
    "saturday-afternoon-summoner-skirmish-november-2026-11-28": "EU",
    "budapest-showdown-2026-11-28": "EU",
    "rnc-finals-bologna-2026-11-22": "EU",
    # APAC
    "s5-shanghai-city-challenge-2026-11-15": "APAC",
    "s5-shanghai-city-challenge-2026-11-28": "APAC",
    "shuffle-radiance-nexus-night-4-2026-11-28": "APAC",
    "ka-alliance-points-tournament-fat-pack-showdown-2026-11-26": "APAC",
    "destined-legends-challenge-autowin-t1-gift-box-showdown-2026-11-26": "APAC",
    "manila-showdown-2026-11-27": "APAC",
    # AU
    "melbourne-showdown-2026-10-24": "AU",
    # ONLINE
    "convergence-iv-2026-10-31": "ONLINE",
}

CANONICAL = {"NA", "EU", "APAC", "AU", "ONLINE", "UNKNOWN"}
REGION_RE = re.compile(r"^#\s*region\s*:", re.IGNORECASE)


def existing_region(lines: list[str]) -> str | None:
    for line in lines:
        if not REGION_RE.match(line.strip()):
            continue
        body = line.split(":", 1)[1].strip()
        codes = []
        for tok in re.split(r"[,|/;]", body):
            t = tok.strip().upper()
            if t in CANONICAL:
                codes.append(t)
        if codes:
            return codes[0]
        return None  # unusable header → treat as missing
    return None


def insert_region(lines: list[str], region: str) -> list[str]:
    """Insert `# region: X` after `# record:` when present, else after `# player:`,
    else after the last leading `#` header line before the first blank/section."""
    out: list[str] = []
    inserted = False
    for i, line in enumerate(lines):
        out.append(line)
        if inserted:
            continue
        stripped = line.strip()
        if stripped.lower().startswith("# record:"):
            out.append(f"# region: {region}")
            inserted = True
        elif stripped.lower().startswith("# player:") and not any(
            l.strip().lower().startswith("# record:") for l in lines
        ):
            out.append(f"# region: {region}")
            inserted = True
    if not inserted:
        # After the last consecutive leading comment block.
        j = 0
        while j < len(out) and (out[j].strip().startswith("#") or out[j].strip() == ""):
            if out[j].strip().startswith("#"):
                last_hash = j
            j += 1
        out.insert(last_hash + 1, f"# region: {region}")
    return out


def ensure_event_json(dir_path: Path, region: str) -> bool:
    path = dir_path / "event.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        if str(data.get("region", "")).upper() == region:
            return False
        data["region"] = region
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return True
    # Minimal event.json from the directory name / a sample deck header.
    name = dir_path.name
    sample = next(iter(sorted(dir_path.glob("*.txt"))), None)
    event_name = name
    date = None
    if sample:
        for line in sample.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("# event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.lower().startswith("# date:"):
                date = line.split(":", 1)[1].strip()
    payload = {
        "name": event_name,
        "date": date,
        "region": region,
        "slug": name,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return True


def main() -> None:
    counts = {c: 0 for c in sorted(CANONICAL)}
    updated = 0
    already = 0
    event_json_writes = 0
    unknown_dirs = []

    for dir_path in sorted(p for p in OUT.iterdir() if p.is_dir()):
        region = REGION_BY_DIR.get(dir_path.name)
        if not region:
            unknown_dirs.append(dir_path.name)
            continue
        if ensure_event_json(dir_path, region):
            event_json_writes += 1
        for path in sorted(dir_path.glob("*.txt")):
            if path.name == "matchups.txt":
                continue
            text = path.read_text(encoding="utf-8")
            lines = text.splitlines()
            # Preserve trailing newline behaviour
            had_trailing = text.endswith("\n")
            existing = existing_region(lines)
            if existing == region:
                already += 1
                counts[region] += 1
                continue
            if existing is not None and existing != region:
                raise SystemExit(
                    f"region mismatch in {path}: header={existing} expected={region}"
                )
            # Missing or unusable header → insert
            # Drop unusable `# region:` lines first
            cleaned = [ln for ln in lines if not REGION_RE.match(ln.strip())]
            new_lines = insert_region(cleaned, region)
            new_text = "\n".join(new_lines)
            if had_trailing:
                new_text += "\n"
            path.write_text(new_text, encoding="utf-8")
            updated += 1
            counts[region] += 1

    print("backfill summary")
    print(f"  headers inserted/fixed: {updated}")
    print(f"  headers already correct: {already}")
    print(f"  event.json writes/updates: {event_json_writes}")
    print("  lists by region:")
    for code, n in counts.items():
        if n:
            print(f"    {code}: {n}")
    if unknown_dirs:
        print("  UNKNOWN directories (no mapping):")
        for d in unknown_dirs:
            print(f"    {d}")
            raise SystemExit("unmapped tournament directories present")


if __name__ == "__main__":
    main()
