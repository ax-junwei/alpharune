# Tournament lists

2,548 constructed deck lists from 26 completed events.

1,283 are from [Riftwatch](https://riftwatch.gg/tournaments/), pulled at
12:28 PM ET on November 19, 2026. 64 more are from
[RiftDecks](https://riftdecks.com/riftbound-tournaments/s5-shanghai-city-challenge-tournament-decks-19014),
the published lists for the S5 Shanghai City Challenge, pulled at 2:54 PM ET
the same day. A second Riftwatch pull at 1:34 AM ET on November 29, 2026
added 11 lists from two events played November 21–22: Gen.G Los Angeles
Showdown (3 published lists) and Demacia League Bologna (8 published lists).

## November 29, 2026 import (Radiance banlist) — Phase 1

A full RiftDecks audit of **72 events** dated **2026-11-21 through 2026-11-29**
catalogued 5,261 players, 3,383 standing rows, and 2,418 published deck URLs.
Individual `/riftbound-metagame/deck-*` pages are Cloudflare-blocked from cloud
IPs; 51 full lists across **5 complete post-Nov-23 events** were obtained via a
non-blocked WebFetch route and imported here:

| Event | Date | Region | Lists | DeckValidator 2026-11-23 |
| --- | --- | --- | ---: | --- |
| [TCGDealers Radiance Skirmish I](https://riftdecks.com/riftbound-tournaments/tcgdealers-radiance-skirmish-i-tournament-decks-20013) | 2026-11-28 | EU | 9 | 9 legal (1 incomplete sideboard on source) |
| [Saturday Afternoon Summoner Skirmish – November](https://riftdecks.com/riftbound-tournaments/saturday-afternoon-summoner-skirmish-november-tournament-decks-19971) | 2026-11-28 | EU | 9 | 9 legal |
| [Shuffle Radiance Nexus Night #4](https://riftdecks.com/riftbound-tournaments/shuffle-radiance-nexus-night-4-tournament-decks-20024) | 2026-11-28 | APAC | 1 | 1 legal |
| [KA Alliance Fat Pack Showdown](https://riftdecks.com/riftbound-tournaments/ka-alliance-points-tournament-fat-pack-showdown-tournament-decks-19852) | 2026-11-26 | APAC | 16 | 16 legal (4 incomplete sideboards on source) |
| [Destined Legends AuToWin T1 Gift Box](https://riftdecks.com/riftbound-tournaments/destined-legends-challenge-autowin-t1-gift-box-showdown-tournament-decks-19851) | 2026-11-26 | APAC | 16 | 16 legal (4 incomplete sideboards on source) |

## November 29–30, 2026 — Phase 2 (post-ban meta refresh)

1,139 additional complete lists across **6 events**, imported from the attached
Phase 2 Riftwatch / RiftDecks payload (no live riftdecks.com scrape). Gen.G
Showdown Series (19627) and Demacia League Bologna (19507) were present in the
payload and **not** re-imported (existing historical directories kept).

| Event | Date | Region | Lists | DeckValidator 2026-11-23 |
| --- | --- | --- | ---: | --- |
| [Budapest Showdown](https://riftwatch.gg/tournaments/budapest-showdown-2026-11-28/) | 2026-11-28 | EU | 533 | 533 legal (winner PoW Kapi, Ornn, 12-0-2) |
| [Manila Showdown](https://riftwatch.gg/tournaments/) | 2026-11-27 | APAC | 493 | 493 legal (winner Andre Ryan See, Evelynn, 12-1-1) |
| [S5 Shanghai City Challenge (20003)](https://riftdecks.com/riftbound-tournaments/) | 2026-11-28 | APAC | 32 | 32 legal (Top 32; distinct from Nov 15 event) |
| [Open the Vault $5k](https://riftdecks.com/riftbound-tournaments/) | 2026-11-21 | NA | 42 | 41 legal / 1 illegal (Neeko sideboard missing 3 legends) |
| [MFG $2k](https://riftdecks.com/riftbound-tournaments/) | 2026-11-22 | NA | 31 | 31 legal |
| [RNC Finals Bologna](https://riftdecks.com/riftbound-tournaments/) | 2026-11-22 | EU | 8 | 8 legal (Top 8) |

Every list under this tree now has a `# region: <NA|EU|APAC|AU|ONLINE>` header
(backfilled on historical pre-ban events). See `AUDIT-2026-11-29.md` for region
counts, validation details, and remaining catalogued follow-ups
(`Vilemaw's V Edition 19706` [61], `Online Series S5 W4 19301` [30],
`Open the Vault KDA Flight 1 19557` [13], `Ronin Skirmish 19473` [8],
`Shanghai 20003 ranks 33–128` [96]).

Each deck is one `.txt` file in the engine's deck format. A path works as
`--deck1`, `--deck2`, or `--deck-breakdown`. See the repository `README.md`
for those commands. `matchups.txt` is not a deck file. `--rank-cards`,
`--build-deck`, and `deck_explorer` accept `--region NA|EU|APAC|AU|ONLINE|ALL`
and filter on these headers (else a sibling `event.json`).

```
Legend:
Champion:
MainDeck:
Battlefields:
Runes:
Sideboard:
```

Lines that start with `#` are the event, the date, the place, the player, the
record, the region, and the source URL. The loader skips them. The sideboard
stays out of `MainDeck`. `Name #id` is used only when the first printing of that
name is a different card (`Pouty Poro #776` in 11 lists). A header that names a
promo code the engine does not have (`VEN-SP3`, `VEN-SP4`) kept the card under
the name the loader already resolves.

The November 19 files still contain cards banned on November 23, 2026, and
each of those files names the ones it contains. The two Los Angeles Kennen
lists also contain Nocturne, Horrifying and Rhasa the Sunderer. Riftwatch
marks those two lists not legal in Standard Constructed, and marks the Los
Angeles Vi list and all eight Bologna lists legal. Bologna's event page says
the event used the ban list announced on November 13, 2026, two days before
it took effect. On and after November 23 a game rejects the banned cards
unless you pass `--wild`. `--deck-breakdown` does not apply the ban check.

The 51 lists imported on November 29 (Phase 1) and 1,138 of 1,139 Phase 2 lists
were checked with DeckValidator on legality date `20261123`: legal. Nine Phase 1
lists have an incomplete sideboard on the RiftDecks source (empty or short);
that is noted in the file header. One Phase 2 Open the Vault list fails because
`Neeko, Blending In` is in the sideboard without three additional Neeko legends.

`Master Yi, Wuju Bladesman` is the engine's name for the Proving Grounds
starter. `Master Yi, Wuju Master` is the Unleashed legend.

No list in the November 19 pull was marked illegal by its source. Riftwatch
marks the two Los Angeles Kennen lists not legal on the November 29 pull.
Every saved list is the constructed shape: 1 legend, 1 champion, 39
main-deck cards, 3 battlefields, 12 runes, and a sideboard of at most 10. One
Orlando list (190th, cheeserdude) has no record on the page. Place numbers
that are missing were not published: Stuttgart has no 6th, and Melbourne has
no 3rd through 7th. Shanghai's pages do not state a win-loss record. One
Shanghai list (42nd, 懒狗) has the 8 sideboard cards the page published. The
36th-place legend is printed "Jarvaniv, Exemplar of Demacia" there and
written as Jarvan IV, Exemplar of Demacia. RiftDecks does not name a
printing, so a shared name loads the first one and the header says which id
that is.

## Events

| Event | Date | Region | Lists | Top cut |
| --- | --- | --- | ---: | --- |
| [Budapest Showdown](https://riftwatch.gg/tournaments/budapest-showdown-2026-11-28/) | 2026-11-28 | EU | 533 | not published as structured matchups |
| [TCGDealers Radiance Skirmish I](https://riftdecks.com/riftbound-tournaments/tcgdealers-radiance-skirmish-i-tournament-decks-20013) | 2026-11-28 | EU | 9 | not published |
| [Saturday Afternoon Summoner Skirmish – November](https://riftdecks.com/riftbound-tournaments/saturday-afternoon-summoner-skirmish-november-tournament-decks-19971) | 2026-11-28 | EU | 9 | not published |
| [Shuffle Radiance Nexus Night #4](https://riftdecks.com/riftbound-tournaments/shuffle-radiance-nexus-night-4-tournament-decks-20024) | 2026-11-28 | APAC | 1 | not published |
| [S5 Shanghai City Challenge (20003)](https://riftdecks.com/riftbound-tournaments/) | 2026-11-28 | APAC | 32 | Top 32 lists only |
| [Manila Showdown](https://riftwatch.gg/tournaments/) | 2026-11-27 | APAC | 493 | not published as structured matchups |
| [KA Alliance Fat Pack Showdown](https://riftdecks.com/riftbound-tournaments/ka-alliance-points-tournament-fat-pack-showdown-tournament-decks-19852) | 2026-11-26 | APAC | 16 | not published |
| [Destined Legends AuToWin T1 Gift Box](https://riftdecks.com/riftbound-tournaments/destined-legends-challenge-autowin-t1-gift-box-showdown-tournament-decks-19851) | 2026-11-26 | APAC | 16 | not published |
| [MFG $2k](https://riftdecks.com/riftbound-tournaments/) | 2026-11-22 | NA | 31 | not published |
| [RNC Finals Bologna](https://riftdecks.com/riftbound-tournaments/) | 2026-11-22 | EU | 8 | Top 8 |
| [Open the Vault $5k](https://riftdecks.com/riftbound-tournaments/) | 2026-11-21 | NA | 42 | not published |
| [Gen.G Los Angeles Showdown](https://riftwatch.gg/tournaments/gen-g-los-angeles-showdown-2026-11-21/) | 2026-11-21 | NA | 3 | `gen-g-los-angeles-showdown-2026-11-21/matchups.txt` (7 matches) |
| [Demacia League Bologna](https://riftwatch.gg/tournaments/demacia-league-bologna-2026-11-21/) | 2026-11-21 | EU | 8 | not published |
| [S5 Shanghai City Challenge](https://riftdecks.com/riftbound-tournaments/s5-shanghai-city-challenge-tournament-decks-19014) | 2026-11-15 | APAC | 64 | not published |
| [CCS $50,000 Invitational + LCQs](https://riftwatch.gg/tournaments/ccs-50-000-riftbound-invitational-event-lcqs-2026-11-14/) | 2026-11-14 | NA | 70 | not published |
| [Stuttgart Regional Championship](https://riftwatch.gg/tournaments/stuttgart-regional-championship-2026-11-06/) | 2026-11-06 | EU | 43 | `stuttgart-regional-championship-2026-11-06/matchups.txt` (7 matches) |
| [Convergence IV](https://riftwatch.gg/tournaments/convergence-iv-2026-10-31/) | 2026-10-31 | ONLINE | 232 | not published |
| [Chaotic Goods $2k Chaos Cup](https://riftwatch.gg/tournaments/chaotic-goods-2k-chaos-cup-2026-10-31/) | 2026-10-31 | NA | 26 | not published |
| [Orlando Showdown](https://riftwatch.gg/tournaments/orlando-showdown-2026-10-31/) | 2026-10-31 | NA | 20 | `orlando-showdown-2026-10-31/matchups.txt` (7 matches) |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-25/) | 2026-10-25 | NA | 34 | not published |
| [LDXP Sacramento Riftbound Challenge](https://riftwatch.gg/tournaments/ldxp-sacramento-riftbound-challenge-2026-10-25/) | 2026-10-25 | NA | 33 | not published |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-24/) | 2026-10-24 | NA | 13 | not published |
| [Sacramento Showdown](https://riftwatch.gg/tournaments/sacramento-showdown-2026-10-24/) | 2026-10-24 | NA | 717 | not published |
| [Melbourne Showdown](https://riftwatch.gg/tournaments/melbourne-showdown-2026-10-24/) | 2026-10-24 | AU | 19 | not published |
| [LDXP Sacramento Nexus Night Constructed](https://riftwatch.gg/tournaments/ldxp-sacramento-nexus-night-constructed-2026-10-23/) | 2026-10-23 | NA | 32 | not published |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-23/) | 2026-10-23 | NA | 44 | not published |

Sacramento's results card on the tournaments index says 64. The event page
credits 717 decklists for a 755-player 1v1 Constructed event, including
places past 32, and it still said 717 on November 29, 2026. Those lists are
included. They were not re-downloaded on the November 29 pull.

Stuttgart, Orlando, and Los Angeles are the events whose live payload
published a top cut (`/api/live?event=rc-europe-stuttgart`,
`showdown-orlando`, and `showdown-los-angeles-november`). Each file has the
quarterfinals, semifinals, and final: who beat whom, the score as winner's
games then opponent's games, and the deck path when that player published a
list. Swiss rounds are not in those payloads. The other Riftwatch events
publish standings and lists only. Shanghai's RiftDecks stats tab is a
legend-presence table. It does not say who beat whom, so that folder has no
`matchups.txt`. Bologna's page does not either. None of the five Nov 26–28
RiftDecks imports publish matchups. Budapest and Manila top-cut brackets were
not available as structured JSON in the Phase 2 payload.

Los Angeles published 3 of the Top 8 lists (1st, 5th, and 6th). Places 2, 3,
4, 7, and 8 have a legend on the standings page and no deck file. The live
payload names a legend for 29 of 721 players. Swiss rounds are not in it.
The top cut is in `gen-g-los-angeles-showdown-2026-11-21/matchups.txt`.
Bologna published 8 lists and no win-loss record. Places past 2nd are Top 4
or Top 8, so `003` and `004` are not 3rd and 4th. One Bologna list (M. Valdinosi, `006-m-valdinosi.txt`) has the 7 sideboard
cards the page published.
Riftwatch links a Runes League post as "Top 16 decklists"; the 8 files here
are the lists on the Riftwatch page.
