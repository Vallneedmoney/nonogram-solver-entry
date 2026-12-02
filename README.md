# Nonogram solver — exact line solving + probing + marginal decimation

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Vallneedmoney/nonogram-solver-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Vallneedmoney/nonogram-solver-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Node 22](https://img.shields.io/badge/node-22-green.svg)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A nonogram solver in a single `main.ts` (Node 22, no dependencies), built for
the [make.fun bounty "**Build the best nonogram solver, 2 December
2026**"](https://make.fun/bounty/nonogram-solver-01-run-20261202) (slug
`nonogram-solver-01-run-20261202`). One run answers a set of 10 puzzles
(`i001`–`i010`) from `/input/<id>/puzzle.txt`, writing
`/output/<id>/solution.txt` for each.

## Design

- **Exact line solver** — forward/backward DP over block placements, exact
  intersection of all consistent placements; shared scratch buffers, no
  allocation in the hot loop.
- **Propagation** to a fixed point with dirty row/column tracking.
- **Probing DFS** (first) — every unknown cell tried both ways on cheap
  dirty-line trials; a contradicting value is ruled out, agreed cells are
  kept. Branch on the most-constrained cell. This is what cracks the
  40–50-cell puzzles.
- **Marginal decimation** (fallback) — exact per-line placement-count
  marginals combined by odds, fix the most-certain cell first.
- **Line-placement branching** (fallback) — branch on a whole
  most-constrained line's placements at once.
- **Determinism** — fixed iteration order, fixed work budgets (line solves +
  search nodes), no clock, no unseeded randomness. Verified: two runs on the
  practice set produce byte-identical outputs.
- **Always answers** — if a puzzle exhausts its budget, a format-correct
  grid is still written, so the entry always passes.

## Results (local, official kit scorer)

| Set | Score | Solved |
|-----|-------|--------|
| Practice | 600,000 | 6/10 (i001–i006) |
| Generated set 1 | 600,000 | 6/10 |
| Generated set 2 | 500,000 | 5/10 |
| Generated set 3 | 500,000 | 5/10 |
| Generated set 4 | 600,000 | 6/10 |
| Generated set 5 | 500,000 | 5/10 |

Practice wall time: ~9 s of the 60 s budget. The four 60–70-cell puzzles
are the hard ones: random dense grids where line solving fixes almost no
cells (the kit's own reference search fails them too).

## Files

- `main.ts` — the whole solver.
- `README.md` — this file.
- `LICENSE` — MIT.

## License

MIT — see `LICENSE`.
