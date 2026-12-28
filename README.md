<p align="center"><img src="web/public/favicon.svg" width="72" alt="Gegen logo"></p>
<h1 align="center">Gegen</h1>
<p align="center"><b>Free match analysis for Sunday-league football, straight from your Veo video.</b><br>
Runs on your own computer. Your footage never leaves it.</p>

<p align="center"><img src="docs/demo.gif" width="720" alt="Gegen: match video, tracking, tactical board, player heatmap and stats"></p>

Veo Go films and follows your match but gives you no analytics. Gegen takes the video you download and works out
the rest: who was where, who had the ball, every shot, and how each player played.

## What you get

- **Every player and the ball tracked**, teams split by kit, the referee recognised
- **A tactical board** that moves with the video
- **Player cards**: heatmap, passes, shots, distance and top speed
- **Team stats**: possession, passes, shots, progressive passes, ball lost, pressing
- **Match momentum and a shot list**: click any moment to jump to it in the video
- **Shot review**: confirm, fix or add shots in a click; the stats update as you go

| | |
|---|---|
| ![Tracking on the match video](docs/review.jpg) | ![Tactical board](docs/tactical.jpg) |
| ![Player card with heatmap](docs/player.jpg) | ![Team stats](docs/stats.jpg) |

## Quick start

**Windows:** download `gegen-setup.exe` from the [latest release](https://github.com/fattymango/gegen/releases/latest)
and run it. It installs everything Gegen needs (about 4 GB of downloads the first time), adds a Gegen shortcut to
your desktop and opens Gegen in your browser. It keeps itself up to date: each start checks for a new release.
Windows may warn that the app is unrecognised; click **More info**, then **Run anyway**. Uninstall it from
**Settings > Apps** (your analysed matches are kept unless you choose to delete them).

**From source** (Linux, Mac, or Windows for development): you need git, Python 3.12 (or [uv](https://docs.astral.sh/uv/)), and Node 20+. An NVIDIA GPU is strongly
recommended: on a CPU a full match takes hours, and automatic pitch mapping needs one.

```bash
git clone https://github.com/fattymango/gegen && cd gegen
./install.sh
.venv/bin/python -m gegen.api
```

On Windows from source, run `powershell -ExecutionPolicy Bypass -File install.ps1`, then `.venv\Scripts\python -m gegen.api`.

The install script sets everything up the way our test matches were run: the exact package versions
(`requirements.lock`), the [football detector](https://huggingface.co/fattymango/gegen-detector), and the
pitch mapper ([PnLCalib](https://github.com/mguti97/PnLCalib) with our
[amateur pitch model](https://huggingface.co/fattymango/gegen-pitch)). That's about 1 GB of downloads.

Open http://127.0.0.1:8000 and drop a match video on the **Matches** page. Gegen processes it in the background
and shows each step with a progress bar; the match appears in your list when it's done.

## Filming tips

The camera matters more than anything else.

- **High up** (6 m or more if you can), on the halfway line, a few metres behind the touchline.
- **The whole pitch in view**, both goals included.
- **One spot all match.** Turning to follow play is fine (Veo's tactical mode is ideal); walking along the line,
  cuts and replays are not.

## Status

Early, and built for amateur footage. It works end to end on Sunday-league matches. Known gaps:

- Finding the pitch isn't automatic on every setup yet. When it isn't, the app asks you to match 4 spots on one
  frame (about 2 minutes).
- Player identities can swap over a long match.

What's planned is in the [roadmap](ROADMAP.md) and the [issues](https://github.com/fattymango/gegen/issues).

## Contributing

Issues and pull requests are welcome. To find something to work on, see the [roadmap](ROADMAP.md) or issues
labelled [good first issue](https://github.com/fattymango/gegen/labels/good%20first%20issue) and
[help wanted](https://github.com/fattymango/gegen/labels/help%20wanted). Read [AGENTS.md](AGENTS.md) for how things
fit together and [CONTRIBUTING.md](CONTRIBUTING.md) for how to pick an issue and the contributor agreement. Please never commit match footage.

## License

[AGPL-3.0](LICENSE). Use it, change it and host it; if you run a modified version as a service, share its source.
