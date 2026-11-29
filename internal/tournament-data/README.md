# Tournament lists

1,358 constructed deck lists from 15 completed events.

1,283 are from [Riftwatch](https://riftwatch.gg/tournaments/), pulled at
12:28 PM ET on November 19, 2026. 64 more are from
[RiftDecks](https://riftdecks.com/riftbound-tournaments/s5-shanghai-city-challenge-tournament-decks-19014),
the published lists for the S5 Shanghai City Challenge, pulled at 2:54 PM ET
the same day. A second Riftwatch pull at 1:34 AM ET on November 29, 2026
added 11 lists from two events played November 21–22: Gen.G Los Angeles
Showdown (3 published lists) and Demacia League Bologna (8 published lists).
RiftDecks returned HTTP 403 on that pull, so Shanghai was not refreshed. The
Piltover Archive tournament page (`https://piltoverarchive.com/tournaments`)
still had column headers and no event rows. Showdown Budapest (November 28–29)
was on day 2 of 2, with no results page and no live payload
(`https://riftwatch.gg/api/live?event=showdown-budapest` returned 404).

## November 29, 2026 Audit Update

A comprehensive audit of RiftDecks on November 29, 2026 at ~07:00 UTC found
**20+ events** from November 25–28, 2026 that were played under the November 23
Radiance banlist. However, Cloudflare security blocks access to individual deck
pages from cloud/datacenter IPs, returning "Sorry, you have been blocked" errors.

**Key findings:**
- **Budapest Showdown Main Event** (Nov 28): Standings visible (9 pages), but
  no deck lists published yet on RiftDecks
- **Riftbound Showdown Manila 2026** (Nov 27): Standings visible, no deck lists
  published yet
- **~250+ deck links** found across smaller events (Saikou Weekly Cup, KA Alliance,
  TCGDealers Skirmish, etc.) but all individual deck pages are Cloudflare-blocked
- **S5 Shanghai (ID 20003)**: New tournament page (different from existing 19014),
  100+ deck links, all blocked

**To import these events:** Fetch from a desktop browser with residential IP,
or wait for Riftwatch to publish them. See `AUDIT-2026-11-29.md` for full
details and the exact schema for manual data entry.

The window is a start date on or after the Radiance release (2026-10-23)
through November 22, 2026 for existing data; events under the November 23
Radiance banlist remain unfetched due to Cloudflare blocking.

Each deck is one `.txt` file in the engine's deck format. A path works as
`--deck1`, `--deck2`, or `--deck-breakdown`. See the repository `README.md`
for those commands. `matchups.txt` is not a deck file.

```
Legend:
Champion:
MainDeck:
Battlefields:
Runes:
Sideboard:
```

Lines that start with `#` are the event, the date, the place, the player, the
record, and the source URL. The loader skips them. The sideboard stays out of
`MainDeck`. `Name #id` is used only when the first printing of that name is a
different card (`Pouty Poro #776` in 11 lists). A header that names a promo
code the engine does not have (`VEN-SP3`, `VEN-SP4`) kept the card under the
name the loader already resolves.

The November 19 files still contain cards banned on November 23, 2026, and
each of those files names the ones it contains. The two Los Angeles Kennen
lists also contain Nocturne, Horrifying and Rhasa the Sunderer. Riftwatch
marks those two lists not legal in Standard Constructed, and marks the Los
Angeles Vi list and all eight Bologna lists legal. Bologna's event page says
the event used the ban list announced on November 13, 2026, two days before
it took effect. On and after November 23 a game rejects the banned cards
unless you pass `--wild`. `--deck-breakdown` does not apply the ban check.

`Master Yi, Wuju Bladesman` is the engine's name for the Proving Grounds
starter. `Master Yi, Wuju Master` is the Unleashed legend.

No list in the November 19 pull was marked illegal by its source. Riftwatch
marks the two Los Angeles Kennen lists not legal on the November 29 pull.
Every saved list is the constructed shape: 1 legend, 1 champion, 39
main-deck cards, 3 battlefields, 12 runes, and a sideboard of at most 10. One Orlando list (190th, cheeserdude) has no record
on the page. Place numbers that are missing were not published: Stuttgart has
no 6th, and Melbourne has no 3rd through 7th. Shanghai's pages do not state a
win-loss record. One Shanghai list (42nd, 懒狗) has the 8 sideboard cards the
page published. The 36th-place legend is printed "Jarvaniv, Exemplar of
Demacia" there and written as Jarvan IV, Exemplar of Demacia. RiftDecks does
not name a printing, so a shared name loads the first one and the header says
which id that is.

## Events

| Event | Date | Lists | Top cut |
| --- | --- | --- | --- |
| [Gen.G Los Angeles Showdown](https://riftwatch.gg/tournaments/gen-g-los-angeles-showdown-2026-11-21/) | 2026-11-21 | 3 | `gen-g-los-angeles-showdown-2026-11-21/matchups.txt` (7 matches) |
| [Demacia League Bologna](https://riftwatch.gg/tournaments/demacia-league-bologna-2026-11-21/) | 2026-11-21 | 8 | not published |
| [S5 Shanghai City Challenge](https://riftdecks.com/riftbound-tournaments/s5-shanghai-city-challenge-tournament-decks-19014) | 2026-11-15 | 64 | not published |
| [CCS $50,000 Invitational + LCQs](https://riftwatch.gg/tournaments/ccs-50-000-riftbound-invitational-event-lcqs-2026-11-14/) | 2026-11-14 | 70 | not published |
| [Stuttgart Regional Championship](https://riftwatch.gg/tournaments/stuttgart-regional-championship-2026-11-06/) | 2026-11-06 | 43 | `stuttgart-regional-championship-2026-11-06/matchups.txt` (7 matches) |
| [Convergence IV](https://riftwatch.gg/tournaments/convergence-iv-2026-10-31/) | 2026-10-31 | 232 | not published |
| [Chaotic Goods $2k Chaos Cup](https://riftwatch.gg/tournaments/chaotic-goods-2k-chaos-cup-2026-10-31/) | 2026-10-31 | 26 | not published |
| [Orlando Showdown](https://riftwatch.gg/tournaments/orlando-showdown-2026-10-31/) | 2026-10-31 | 20 | `orlando-showdown-2026-10-31/matchups.txt` (7 matches) |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-25/) | 2026-10-25 | 34 | not published |
| [LDXP Sacramento Riftbound Challenge](https://riftwatch.gg/tournaments/ldxp-sacramento-riftbound-challenge-2026-10-25/) | 2026-10-25 | 33 | not published |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-24/) | 2026-10-24 | 13 | not published |
| [Sacramento Showdown](https://riftwatch.gg/tournaments/sacramento-showdown-2026-10-24/) | 2026-10-24 | 717 | not published |
| [Melbourne Showdown](https://riftwatch.gg/tournaments/melbourne-showdown-2026-10-24/) | 2026-10-24 | 19 | not published |
| [LDXP Sacramento Nexus Night Constructed](https://riftwatch.gg/tournaments/ldxp-sacramento-nexus-night-constructed-2026-10-23/) | 2026-10-23 | 32 | not published |
| [LDXP Sacramento Radiance-Win-A-Case](https://riftwatch.gg/tournaments/ldxp-sacramento-radiance-win-a-case-2026-10-23/) | 2026-10-23 | 44 | not published |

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
`matchups.txt`. Bologna's page does not either.

Los Angeles published 3 of the Top 8 lists (1st, 5th, and 6th). Places 2, 3,
4, 7, and 8 have a legend on the standings page and no deck file. The live
payload names a legend for 29 of 721 players. Swiss rounds are not in it.
The top cut is in `gen-g-los-angeles-showdown-2026-11-21/matchups.txt`.
Bologna published 8 lists and no win-loss record. Places past 2nd are Top 4
or Top 8, so `003` and `004` are not 3rd and 4th. One Bologna list (M. Valdinosi, `006-m-valdinosi.txt`) has the 7 sideboard
cards the page published.
Riftwatch links a Runes League post as "Top 16 decklists"; the 8 files here
are the lists on the Riftwatch page.
