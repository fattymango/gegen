# Roadmap

Gegen handles two kinds of footage, built differently, so the work is split into two tracks. Each track has a few
**epics**: hard goals reached by many small steps. Every step is its own issue, linked under its epic, small enough
for one pull request. Pick an open one, say in it that you're on it, and send a PR (see
[CONTRIBUTING.md](CONTRIBUTING.md)). Missing a step? Suggest it with the Idea template and name the epic.

## Single camera (Veo follow cam, fixed wide shot)
Milestone: [fully automatic](https://github.com/fattymango/gegen/milestone/1).

| Epic | Goal |
|---|---|
| Automatic pitch mapping (#19) | Every upload gets a correct pitch map with no clicks, any pitch size |
| Player identity without swaps (#26) | Names stay on the same player all match, without shirt numbers |
| Shot detection (#32) | Most real shots found; clearances and crosses not counted |
| Processing speed (#36) | A full match in well under its own length on a mid-range GPU |

## Panorama / two lenses
Milestone: [first release](https://github.com/fattymango/gegen/milestone/2).

| Epic | Goal |
|---|---|
| Panorama in automatic processing (#39) | Upload the two lens files and get a match |
| Lens model and pitch mapping (#43) | Undistort raw lenses; map the pitch once per rig |
| Processing speed (#46) | Well under 3.7x the match length (today) |
| Small far players (#50) | Players and ball found and steady on the far side |

## Other
- Upload checks and a recording guide in the app (#54)
- Ball path for non-Veo footage (#53, single camera)
- Install notes for Windows and RTX 50-series GPUs (#55)

## Not planned
Gegen is for footage from one spot (the camera may turn and zoom). Out of scope:
- Cameras that move along the line, TV-style operated cameras, edits with cuts and replays
- Fields with several pitches painted on them, and other sports' lines
- Identity from shirt numbers (most amateur teams don't wear them)
