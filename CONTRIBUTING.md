# Contributing to Gegen

Thanks for helping. Gegen is open source under the **GNU Affero General Public License v3.0** (see `LICENSE`):
anyone can use, change and host it, and anyone who runs a changed version as a network service must offer its
source to that service's users.

## Picking an issue

1. Look at the [roadmap](ROADMAP.md). Hard goals are **epics** (label `epic`); the small steps under each epic are
   the issues to pick. `single-camera` or `panorama` says which footage it's for; `pitch`, `identity`, `shots`, ...
   say which part of Gegen it touches. `good first issue` is a small, well-defined start.
   Quick searches: [epics](https://github.com/fattymango/gegen/issues?q=is%3Aopen+label%3Aepic), [good first issues](https://github.com/fattymango/gegen/issues?q=is%3Aopen+label%3A%22good+first+issue%22),
   [help wanted](https://github.com/fattymango/gegen/issues?q=is%3Aopen+label%3A%22help+wanted%22), [single camera](https://github.com/fattymango/gegen/issues?q=is%3Aopen+label%3Asingle-camera), [panorama](https://github.com/fattymango/gegen/issues?q=is%3Aopen+label%3Apanorama).
   `research` means try ideas and measure before building; `needs-gpu` and `needs-footage` say what you need to test.
2. Comment on the issue that you're taking it, so two people don't do the same work. If nobody has said anything
   for two weeks, it's free again.
3. For anything bigger than a small fix, say in the issue how you plan to do it before writing a lot of code.
4. Open a pull request against `main` that says `Fixes #N`. Only the maintainer merges.

Ideas that aren't on the list are welcome: open an Idea and say which epic it belongs to. Some things are out of scope on purpose (see the roadmap's
"Not planned").

## Contributor licence agreement

The project is also offered as a hosted service and may be licensed commercially to organisations that cannot
use AGPL software. That is only possible if the project maintainer (the owner of this repository) can license
every part of the code. So before a contribution is merged, you agree to the following by adding the sign-off line
below to your pull request.

1. **You keep your copyright.** This is a licence, not a transfer of ownership.
2. **Licence to the maintainer.** You grant the project maintainer a perpetual, worldwide, non-exclusive,
   royalty-free, irrevocable licence to use, copy, modify, distribute and sublicense your contribution, under the
   AGPL-3.0 **or under any other licence, including proprietary ones**.
3. **Patent licence.** If your contribution is covered by patents you can license, you grant the same rights under
   them, for your contribution as submitted and combined with gegen.
4. **It is yours to give.** The contribution is your original work, or you have the right to submit it under these
   terms (for example, your employer allows it). You identify any third-party code it contains and that code's licence.
5. **The project stays open.** Every contribution you make will also remain available under the AGPL-3.0 in this
   repository.

Add this line to the description of your pull request:

```
I agree to the Gegen contributor licence agreement in CONTRIBUTING.md for this contribution.
```

Pull requests without it can't be merged.

## Third-party code and models

- Only bring in code under licences compatible with the AGPL-3.0 (MIT, BSD, Apache-2.0, LGPL, GPL-2.0-or-later,
  GPL-3.0, AGPL-3.0). Say which licence in the pull request; the maintainer cannot relicense it, so it may be kept
  out of the commercial edition.
- Do not add model weights trained on data whose terms forbid commercial use (for example SoccerNet videos, which
  are licensed for research only).
- Do not commit match footage: test videos are for local use only.

## Development

See the README for running the pipeline, the fast benchmark loop (`python -m gegen.iterate`), the tests in
`tests/`, and the web app in `web/`. Changes to detection or event rules should show their effect on both
test matches (see `AGENTS.md`), judged by their worst frames.

*This agreement is a plain-language draft; have it reviewed by a lawyer before relying on it commercially.*
