#!/usr/bin/env python3
"""
Fetch top 10 most-viewed Standard-legal decklists for every Riftbound legend
from Piltover Archive (https://piltoverarchive.com).

This script:
1. Fetches all legends from the Piltover Archive API
2. For each legend, fetches top 10+ most-viewed Standard-legal decks
3. Resolves card variant IDs to names using batch API
4. Converts decks to Alpharune's deck list format
5. Saves decks to decks/piltover-archive/{legend_slug}/ directory

Output:
- decks/piltover-archive/{legend_slug}/001_{deck_name_slug}.txt ... 010_*.txt
- decks/piltover-archive/import_report.json (summary of imported/skipped decks)
"""

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

API_BASE = "https://piltoverarchive.com/api/external/v1"
HEADERS = {
    "Origin": "https://piltoverarchive.com",
    "Referer": "https://piltoverarchive.com/",
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}
DECKS_PER_LEGEND = 10
REQUEST_DELAY = 0.3  # seconds between API requests to be respectful

# Piltover Archive display name → Alpharune CardDef name
NAME_REMAP = {
    "Master Yi, Honed": "Yi, Honed",
    "Master Yi, Meditative": "Yi, Meditative",
    "Stagazer": "Stargazer",
}


@dataclass
class DeckCard:
    name: str
    quantity: int
    variant_number: str = ""


@dataclass
class ImportedDeck:
    legend_name: str
    legend_slug: str
    deck_id: str
    deck_name: str
    author: str
    views: int
    likes: int
    champion: Optional[DeckCard] = None
    main_deck: list[DeckCard] = field(default_factory=list)
    battlefields: list[DeckCard] = field(default_factory=list)
    runes: list[DeckCard] = field(default_factory=list)
    sideboard: list[DeckCard] = field(default_factory=list)
    neeko_legends: list[DeckCard] = field(default_factory=list)


@dataclass
class SkippedDeck:
    legend_name: str
    deck_id: str
    deck_name: str
    reason: str


def api_request(endpoint: str, method: str = "GET", data: Optional[dict] = None) -> dict:
    """Make an API request to Piltover Archive."""
    url = f"{API_BASE}{endpoint}"
    req = Request(url, method=method)
    
    # Add all headers
    for key, value in HEADERS.items():
        req.add_header(key, value)
    
    if data:
        req.data = json.dumps(data).encode('utf-8')
    
    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except HTTPError as e:
        print(f"HTTP Error {e.code}: {e.reason} for {url}", file=sys.stderr)
        raise
    except URLError as e:
        print(f"URL Error: {e.reason} for {url}", file=sys.stderr)
        raise


def fetch_all_legends() -> list[dict]:
    """Fetch all unique legend cards from the API."""
    legends = {}
    page = 1
    while True:
        time.sleep(REQUEST_DELAY)
        data = api_request(f"/cards?types=Legend&limit=100&page={page}")
        
        for card in data.get('data', []):
            if 'Legend' in card['card']['types']:
                name = card['card']['name']
                if name not in legends:
                    legends[name] = {
                        'name': name,
                        'card_id': card['card']['id'],
                        'variant_id': card['id'],
                    }
        
        pagination = data.get('pagination', {})
        if not pagination.get('hasNext', False):
            break
        page += 1
    
    return list(legends.values())


def fetch_legal_decks_for_legend(legend_name: str, limit: int = 20) -> list[dict]:
    """Fetch most-viewed legal decks for a specific legend."""
    time.sleep(REQUEST_DELAY)
    # Prefer the champion prefix: full "Riven, The Exile" can 500 the API.
    q = legend_name.split(",")[0].strip()
    params = urlencode({
        'q': q,
        'isLegal': 'true',
        'sort': 'views',
        'dir': 'desc',
        'limit': limit,
    })
    data = api_request(f"/decks?{params}")
    
    # Filter to only decks with this exact legend
    matching = []
    for deck in data.get('data', []):
        legend = deck.get('legend') or {}
        deck_legend = legend.get('name', '')
        if deck_legend == legend_name:
            matching.append(deck)
    
    return matching


def fetch_deck_detail(deck_id: str) -> dict:
    """Fetch full deck details including card lists."""
    time.sleep(REQUEST_DELAY)
    return api_request(f"/decks/{deck_id}")


def resolve_card_variants(variant_ids: list[str]) -> dict[str, dict]:
    """Batch resolve variant IDs to card info."""
    if not variant_ids:
        return {}
    
    time.sleep(REQUEST_DELAY)
    data = api_request("/cards/batch", method="POST", data={"ids": variant_ids})
    
    result = {}
    for card in data.get('data', []):
        name = card['card']['name']
        name = NAME_REMAP.get(name, name)
        result[card['id']] = {
            'name': name,
            'variant_number': card.get('variantNumber', ''),
            'type': card['card'].get('type', ''),
            'super': card['card'].get('super', ''),
        }
    
    return result


def slugify(name: str) -> str:
    """Convert a name to a filesystem-safe slug."""
    # Remove special characters and convert to lowercase
    slug = re.sub(r'[^a-zA-Z0-9\s-]', '', name.lower())
    slug = re.sub(r'\s+', '_', slug.strip())
    return slug[:50]  # Limit length


def convert_to_alpharune_format(deck: ImportedDeck) -> str:
    """Convert a deck to Alpharune's deck list text format."""
    lines = []
    
    # Legend section
    lines.append("Legend:")
    lines.append(f"1 {deck.legend_name}")
    lines.append("")
    
    # Champion section
    lines.append("Champion:")
    if deck.champion:
        lines.append(f"1 {deck.champion.name}")
    lines.append("")
    
    # Main Deck section
    lines.append("MainDeck:")
    for card in sorted(deck.main_deck, key=lambda c: (-c.quantity, c.name)):
        lines.append(f"{card.quantity} {card.name}")
    lines.append("")
    
    # Battlefields section
    lines.append("Battlefields:")
    for card in deck.battlefields:
        lines.append(f"1 {card.name}")
    lines.append("")
    
    # Runes section
    lines.append("Runes:")
    for card in sorted(deck.runes, key=lambda c: (-c.quantity, c.name)):
        lines.append(f"{card.quantity} {card.name}")
    
    # Sideboard section (if any)
    if deck.sideboard:
        lines.append("")
        lines.append("Sideboard:")
        for card in sorted(deck.sideboard, key=lambda c: (-c.quantity, c.name)):
            lines.append(f"{card.quantity} {card.name}")

    # Neeko additional legends (exactly 3 when Neeko, Blending In is present)
    if deck.neeko_legends:
        lines.append("")
        lines.append("Neeko:")
        for card in deck.neeko_legends:
            lines.append(f"1 {card.name}")
    
    return "\n".join(lines)


def process_deck(deck_summary: dict, legend_name: str, legend_slug: str) -> tuple[Optional[ImportedDeck], Optional[SkippedDeck]]:
    """Process a single deck: fetch details, resolve cards, build ImportedDeck."""
    deck_id = deck_summary['id']
    deck_name = deck_summary.get('name', 'Unknown')
    
    try:
        detail = fetch_deck_detail(deck_id)
    except Exception as e:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Failed to fetch deck detail: {e}"
        )
    
    # Collect all variant IDs
    variant_ids = []
    
    # Champion
    for c in detail.get('champions', []):
        variant_ids.append(c['variantId'])
    
    # Battlefields
    for c in detail.get('battlefields', []):
        variant_ids.append(c['variantId'])
    
    # Runes
    for c in detail.get('runes', []):
        variant_ids.append(c['variantId'])
    
    # Main deck
    for c in detail.get('maindeck', []):
        variant_ids.append(c['variantId'])
    
    # Sideboard
    for c in detail.get('sideboard', []):
        variant_ids.append(c['variantId'])
    
    # Resolve all cards
    try:
        card_info = resolve_card_variants(variant_ids)
    except Exception as e:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Failed to resolve card variants: {e}"
        )
    
    # Build the deck
    imported = ImportedDeck(
        legend_name=legend_name,
        legend_slug=legend_slug,
        deck_id=deck_id,
        deck_name=deck_name,
        author=deck_summary.get('authorName', 'Unknown'),
        views=deck_summary.get('views', 0),
        likes=deck_summary.get('likes', 0),
    )
    
    # Process champion
    for c in detail.get('champions', []):
        info = card_info.get(c['variantId'])
        if info:
            imported.champion = DeckCard(
                name=info['name'],
                quantity=c.get('quantity', 1),
                variant_number=info.get('variant_number', '')
            )
    
    # Process battlefields
    for c in detail.get('battlefields', []):
        info = card_info.get(c['variantId'])
        if info:
            imported.battlefields.append(DeckCard(
                name=info['name'],
                quantity=1,
                variant_number=info.get('variant_number', '')
            ))
    
    # Process runes
    for c in detail.get('runes', []):
        info = card_info.get(c['variantId'])
        if info:
            imported.runes.append(DeckCard(
                name=info['name'],
                quantity=c.get('quantity', 1),
                variant_number=info.get('variant_number', '')
            ))
    
    # Process main deck
    for c in detail.get('maindeck', []):
        info = card_info.get(c['variantId'])
        if info:
            imported.main_deck.append(DeckCard(
                name=info['name'],
                quantity=c.get('quantity', 1),
                variant_number=info.get('variant_number', '')
            ))
    
    # Process sideboard
    for c in detail.get('sideboard', []):
        info = card_info.get(c['variantId'])
        if info:
            imported.sideboard.append(DeckCard(
                name=info['name'],
                quantity=c.get('quantity', 1),
                variant_number=info.get('variant_number', '')
            ))

    # Neeko additional legends (already resolved on the detail payload)
    has_neeko = any(c.name == "Neeko, Blending In" for c in imported.main_deck) or \
                any(c.name == "Neeko, Blending In" for c in imported.sideboard)
    for entry in detail.get('additionalLegends') or []:
        card = entry.get('card') or {}
        name = card.get('name')
        if name:
            imported.neeko_legends.append(DeckCard(name=name, quantity=1))
    
    # Validation checks
    if not imported.champion:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason="Missing champion"
        )
    
    main_deck_count = sum(c.quantity for c in imported.main_deck) + 1  # +1 for champion
    if main_deck_count != 40:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Invalid main deck size: {main_deck_count} (expected 40)"
        )
    
    rune_count = sum(c.quantity for c in imported.runes)
    if rune_count != 12:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Invalid rune count: {rune_count} (expected 12)"
        )
    
    if len(imported.battlefields) != 3:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Invalid battlefield count: {len(imported.battlefields)} (expected 3)"
        )

    if has_neeko and len(imported.neeko_legends) != 3:
        return None, SkippedDeck(
            legend_name=legend_name,
            deck_id=deck_id,
            deck_name=deck_name,
            reason=f"Neeko deck missing 3 additional legends (got {len(imported.neeko_legends)})"
        )
    
    return imported, None


def main():
    # Determine output directory
    script_dir = Path(__file__).parent.parent
    output_dir = script_dir / "decks" / "piltover-archive"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Fetching all legends from Piltover Archive...")
    legends = fetch_all_legends()
    print(f"Found {len(legends)} unique legends")
    
    all_imported = []
    all_skipped = []
    legend_summary = {}
    
    for i, legend in enumerate(legends, 1):
        legend_name = legend['name']
        legend_slug = slugify(legend_name)
        
        print(f"\n[{i}/{len(legends)}] Processing {legend_name}...")
        
        # Fetch decks for this legend
        try:
            decks = fetch_legal_decks_for_legend(legend_name, limit=30)
        except Exception as e:
            print(f"  Error fetching decks: {e}")
            legend_summary[legend_name] = {
                'imported': 0,
                'skipped': 0,
                'error': str(e)
            }
            continue
        
        print(f"  Found {len(decks)} legal decks")
        
        legend_imported = []
        legend_skipped = []
        
        for deck_summary in decks:
            if len(legend_imported) >= DECKS_PER_LEGEND:
                break
            
            imported, skipped = process_deck(deck_summary, legend_name, legend_slug)
            
            if imported:
                legend_imported.append(imported)
                print(f"    ✓ {imported.deck_name[:50]} ({imported.views} views)")
            elif skipped:
                legend_skipped.append(skipped)
                print(f"    ✗ {skipped.deck_name[:50]}: {skipped.reason}")
        
        # Save decks for this legend
        if legend_imported:
            legend_dir = output_dir / legend_slug
            legend_dir.mkdir(exist_ok=True)
            
            for idx, deck in enumerate(legend_imported, 1):
                filename = f"{idx:03d}_{slugify(deck.deck_name)}.txt"
                filepath = legend_dir / filename
                
                content = convert_to_alpharune_format(deck)
                filepath.write_text(content)
        
        all_imported.extend(legend_imported)
        all_skipped.extend(legend_skipped)
        
        legend_summary[legend_name] = {
            'imported': len(legend_imported),
            'skipped': len(legend_skipped),
        }
        
        if len(legend_imported) < DECKS_PER_LEGEND:
            legend_summary[legend_name]['note'] = f"Only {len(legend_imported)} legal decks found"
    
    # Write summary report
    report = {
        'total_legends': len(legends),
        'total_imported': len(all_imported),
        'total_skipped': len(all_skipped),
        'legends': legend_summary,
        'skipped_decks': [
            {
                'legend': s.legend_name,
                'deck_id': s.deck_id,
                'deck_name': s.deck_name,
                'reason': s.reason,
            }
            for s in all_skipped
        ]
    }
    
    report_path = output_dir / "import_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    
    print(f"\n{'='*60}")
    print(f"Import complete!")
    print(f"  Total legends: {len(legends)}")
    print(f"  Total decks imported: {len(all_imported)}")
    print(f"  Total decks skipped: {len(all_skipped)}")
    print(f"  Output directory: {output_dir}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
