// Nonogram solver — line solving (exact DP per line) + propagation to a
// fixed point + full depth-first search with a fixed work budget.
// Deterministic: fixed iteration order, fixed budgets, no clock, no random,
// no environment reads for variation. Budget is counted in work units
// (line solves + search nodes), never in wall time.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Reused scratch for solveLine (single-threaded, never re-entered).
// Sized for lines well beyond the 70-cell maximum in this competition.
const SC = {
  emptyBefore: new Int32Array(256),
  filledBefore: new Int32Array(256),
  fwd: new Uint8Array(128 * 257),
  bwd: new Uint8Array(128 * 258),
  canEmpty: new Uint8Array(256),
  fillMark: new Int32Array(257),
  cnt: new Int32Array(128 * 257),
  // Float count tables for placement-count marginals (lineMarginals).
  cntF: new Float64Array(128 * 257),
  cntB: new Float64Array(128 * 258),
};

// Forward/backward placement tables for one line, into SC.fwd/SC.bwd.
// fwd[j*(L+1)+i]: blocks 0..j-1 fit inside [0, i).
// bwd[j*(L+2)+i]: blocks j..k-1 fit inside [i, L).
// Returns false when no placement fits the known cells (contradiction).
function lineTables(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = SC.emptyBefore;
  const filledBefore = SC.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const fwd = SC.fwd;
  const bwd = SC.bwd;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return true;
}
// line: Int8Array of UNKNOWN/FILLED/EMPTY, clue: block lengths.
// Writes every cell all consistent placements agree on into out.
// Returns false when no placement fits the known cells (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  if (!lineTables(line, clue)) return false;
  const emptyBefore = SC.emptyBefore;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const fwd = SC.fwd;
  const bwd = SC.bwd;
  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = SC.canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block placement covers it.
  const fillMark = SC.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    if (line[c] === FILLED && !canFill) return false;
    if (line[c] === EMPTY && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// --- line-placement branching ------------------------------------------
// Number of placements of `clue` on `line` consistent with its known
// cells, capped at cap+1 (a return above cap means "too many to branch on").
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const cnt = SC.cnt;
  cnt.fill(0, 0, (k + 1) * W1);
  const filledBefore = SC.filledBefore;
  const emptyBefore = SC.emptyBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const LIM = cap + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > LIM ? LIM : v;
    }
  }
  return cnt[k * W1 + L];
}

// Every placement of `clue` on `line` (each a full FILLED/EMPTY line),
// or null when there are more than cap of them. Empty array = contradiction.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  if (!lineTables(line, clue)) return [];
  const fwd = SC.fwd;
  const bwd = SC.bwd;
  const emptyBefore = SC.emptyBefore;
  const filledBefore = SC.filledBefore;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length > cap) return;
    if (j === k) {
      if (pos > L || noFilled(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      // The gap before this block must hold no known-filled cell:
      // earlier blocks end before pos and this block starts at s,
      // so a filled cell in [pos, s) would stay uncovered forever.
      if (!noFilled(pos, s)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      if (out.length > cap) return;
    }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

// Per-cell P(filled) over all placements of `clue` on `line`, uniform
// over placements. Counts are floats (exact enough for a search heuristic).
// Returns the total placement count (0 = contradiction: no placement fits).
function lineMarginals(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = SC.emptyBefore;
  const filledBefore = SC.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const fc = SC.cntF;
  const bc = SC.cntB;
  fc.fill(0, 0, (k + 1) * W1);
  bc.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) fc[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fc[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fc[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fc[prev + s - 1];
      }
      fc[base + i] = v;
    }
  }
  const total = fc[k * W1 + L];
  if (total <= 0) return 0;
  for (let i = 0; i <= L; i++) bc[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bc[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bc[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bc[next + e + 1];
      }
      bc[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fc[s]
        : s >= 1 && line[s - 1] !== FILLED ? fc[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1
        ? bc[k * W2 + e]
        : e < L && line[e] !== FILLED ? bc[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      for (let c = s; c < e; c++) out[c] += w;
    }
  }
  for (let c = 0; c < L; c++) out[c] /= total;
  return total;
}

// Combine a row marginal r and a column marginal c into one belief:
// product of odds (each direction's evidence multiplied). Clamped so a
// single direction never claims absolute certainty on its own.
function combineBelief(r, c) {
  const rc = Math.min(0.999999, Math.max(0.000001, r));
  const cc = Math.min(0.999999, Math.max(0.000001, c));
  const o = (rc / (1 - rc)) * (cc / (1 - cc));
  return o / (1 + o);
}

// The most-constrained line to branch on: the row/column with the fewest
// consistent placements (2..cap). Returns {isRow, index, placements}
// or null when every line has more than cap placements.
function chooseLineBranch(p, grid, work, cap) {
  const { width: W, height: H } = p;
  let best = null;
  let bestCount = cap + 1;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      rowBuf[x] = grid[y * W + x];
      if (rowBuf[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    work.n++;
    const c = countPlacements(rowBuf, p.rows[y], cap);
    if (c >= 2 && c < bestCount) {
      bestCount = c;
      best = { isRow: true, index: y };
      if (c === 2) break;
    }
  }
  if (bestCount > 2) {
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.n++;
      const c = countPlacements(colBuf, p.cols[x], cap);
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        best = { isRow: false, index: x };
        if (c === 2) break;
      }
    }
  }
  if (!best) return null;
  const buf = best.isRow ? rowBuf : colBuf;
  const len = best.isRow ? W : H;
  for (let i = 0; i < len; i++) {
    buf[i] = best.isRow
      ? grid[best.index * W + i]
      : grid[i * W + best.index];
  }
  const clue = best.isRow ? p.rows[best.index] : p.cols[best.index];
  const placements = enumPlacements(buf, clue, cap);
  if (!placements || placements.length < 2) return null;
  work.n++;
  return { isRow: best.isRow, index: best.index, placements };
}

// --- puzzle ------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = (s || '').trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClueOf(cells) {
  const out = [];
  let n = 0;
  for (const c of cells) {
    if (c === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

// Full grid satisfies every clue?
function verify(p, grid) {
  const { width: W, height: H } = p;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!sameClue(lineClueOf(buf.subarray(0, W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(buf.subarray(0, H)), p.cols[x])) return false;
  }
  return true;
}

// --- propagation -------------------------------------------------------
// Line-solve dirty rows/cols to a fixed point. Mutates grid.
// Returns 'solved' | 'stuck' | 'contradiction'. Counts line solves in work.
function propagate(p, grid, work, budget, touched, initRows, initCols) {
  const { width: W, height: H } = p;
  const rowDirty = initRows ? initRows.slice() : new Uint8Array(H).fill(1);
  const colDirty = initCols ? initCols.slice() : new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      let rowChanged = false;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
          rowChanged = true;
          if (touched) touched.cols[x] = 1;
        }
      }
      if (rowChanged && touched) touched.rows[y] = 1;
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      let colChanged = false;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
          colChanged = true;
          if (touched) touched.rows[y] = 1;
        }
      }
      if (colChanged && touched) touched.cols[x] = 1;
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// --- probing -----------------------------------------------------------
// One cell set, on a copy: only its row/col start dirty, so the trial is
// cheap. Returns {grid, status, work}.
function trial(p, grid, cell, value, work, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const w = { n: 0, nodes: 0 };
  const status = propagate(p, g, w, budget - work.n, null, dr, dc);
  work.n += w.n;
  return { grid: g, status };
}

// Probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out (the
// other value's trial grid is adopted), the cells both trials agree on are
// set, until a full pass moves nothing. Returns 'solved' | 'stuck' |
// 'contradiction'. This is what makes search work on puzzles where plain
// line solving stalls: it detects contradictions one cell ahead.
function probe(p, grid, work, budget) {
  let r = propagate(p, grid, work, budget);
  if (r !== 'stuck' || work.n > budget) return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, work, budget);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY, work, budget);
      if (work.n > budget) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(p, grid, work, budget);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
      if (work.n > budget) return 'stuck';
    }
  }
  return 'stuck';
}

// --- search ------------------------------------------------------------
// Most-constrained unknown cell: first unknown cell of the row or column
// with the fewest unknown cells.
function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Full DFS: propagate, then branch on the most-constrained cell, trying
// FILLED first, then EMPTY. Returns a solved grid, or null when the work
// budget runs out (caller still writes a format-correct grid).
function search(p, grid, work, budget) {
  const status = propagate(p, grid, work, budget);
  if (status === 'contradiction' || work.n > budget) return null;
  if (status === 'solved') return grid;
  if (++work.nodes > budget) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  // Line branching first: set a whole most-constrained line at once.
  // Each placement fixes many cells, so the tree stays shallow.
  const branch = chooseLineBranch(p, grid, work, 12);
  if (branch) {
    for (const pl of branch.placements) {
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < p.width; x++) g[branch.index * p.width + x] = pl[x];
      } else {
        for (let y = 0; y < p.height; y++) g[y * p.width + branch.index] = pl[y];
      }
      const res = search(p, g, work, budget);
      if (res) return res;
      if (work.n > budget || work.nodes > budget) return null;
    }
    return null;
  }
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const res = search(p, g, work, budget);
    if (res) return res;
    if (work.n > budget || work.nodes > budget) return null;
  }
  return null;
}

// DFS with probing at every node (the reference solver's shape): probe to
// a fixed point, then branch on the most-constrained cell, FILLED first.
// Probing prunes far harder than plain line solving once a few cells are set.
function searchProbe(p, grid, work, budget) {
  const status = probe(p, grid, work, budget);
  if (status === 'contradiction' || work.n > budget) return null;
  if (status === 'solved') return grid;
  if (++work.nodes > budget) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const res = searchProbe(p, g, work, budget);
    if (res) return res;
    if (work.n > budget || work.nodes > budget) return null;
  }
  return null;
}

// --- marginal decimation search ----------------------------------------
// Beliefs per cell from exact per-line placement marginals: rowM/colM hold
// P(filled) from the row/column alone, belief combines both by odds.
// Marginals of a line depend only on that line's own known cells, so after
// propagation only the lines it touched need refreshing (exact, not stale).
function newBeliefState(p) {
  const n = p.width * p.height;
  return {
    rowM: new Float64Array(n),
    colM: new Float64Array(n),
    belief: new Float64Array(n),
  };
}

// Refresh marginals + beliefs for the touched rows/cols. Charges work.n
// ~2 per refreshed line (one count-DP pass each way, roughly a line solve).
function refreshMarginals(p, grid, st, rows, cols, work) {
  const { width: W, height: H } = p;
  const tmp = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  let refreshed = 0;
  for (let y = 0; y < H; y++) {
    if (!rows[y]) continue;
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    lineMarginals(line.subarray(0, W), p.rows[y], tmp);
    for (let x = 0; x < W; x++) st.rowM[y * W + x] = tmp[x];
    refreshed++;
  }
  for (let x = 0; x < W; x++) {
    if (!cols[x]) continue;
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    lineMarginals(line.subarray(0, H), p.cols[x], tmp);
    for (let y = 0; y < H; y++) st.colM[y * W + x] = tmp[y];
    refreshed++;
  }
  for (let y = 0; y < H; y++) {
    if (!rows[y]) continue;
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      st.belief[i] = combineBelief(st.rowM[i], st.colM[i]);
    }
  }
  for (let x = 0; x < W; x++) {
    if (!cols[x]) continue;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      st.belief[i] = combineBelief(st.rowM[i], st.colM[i]);
    }
  }
  work.n += 2 * refreshed;
}

// Most-certain unknown cell (belief farthest from 1/2); lowest index wins ties.
function pickCell(p, grid, st) {
  let best = -1;
  let bestScore = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const b = st.belief[i];
    const s = b > 0.5 ? b : 1 - b;
    if (s > bestScore) {
      bestScore = s;
      best = i;
    }
  }
  return best;
}

// DFS over decimation choices: propagate, refresh beliefs for touched
// lines, fix the most-certain cell to its likelier value first, recurse.
// `first` refreshes every line; `fixed` is the cell the parent just set
// (its row/col need refreshing even if propagation changed nothing there).
function searchMarginal(p, grid, st, work, budget, first, fixed) {
  const touched = {
    rows: new Uint8Array(p.height),
    cols: new Uint8Array(p.width),
  };
  if (first) {
    touched.rows.fill(1);
    touched.cols.fill(1);
  } else if (fixed >= 0) {
    touched.rows[(fixed / p.width) | 0] = 1;
    touched.cols[fixed % p.width] = 1;
  }
  const status = propagate(p, grid, work, budget, touched);
  if (status === 'contradiction' || work.n > budget) return null;
  if (status === 'solved') return grid;
  if (++work.nodes > budget) return null;
  refreshMarginals(p, grid, st, touched.rows, touched.cols, work);
  if (work.n > budget) return null;
  const cell = pickCell(p, grid, st);
  if (cell < 0) return null;
  const v = st.belief[cell] > 0.5 ? FILLED : EMPTY;
  for (const val of [v, v === FILLED ? EMPTY : FILLED]) {
    const g = grid.slice();
    g[cell] = val;
    const s2 = {
      rowM: st.rowM.slice(),
      colM: st.colM.slice(),
      belief: st.belief.slice(),
    };
    const res = searchMarginal(p, g, s2, work, budget, false, cell);
    if (res) return res;
    if (work.n > budget || work.nodes > budget) return null;
  }
  return null;
}

// Work budget per puzzle, sized by grid area. Medium puzzles get a wide
// margin (the practice 44x43 needed 76k of an 84k cap — a harder scored
// draw must not starve); the four 60-70 puzzles get a bounded share
// (no method here cracks them, and the kit's own reference fails them
// too, so spending the whole wall there only risks the puzzles that do
// solve). Fixed numbers, no clock.
function nodeBudget(p) {
  const area = p.width * p.height;
  if (area <= 900) return 60000;
  if (area <= 2500) return 200000;
  return 60000;
}

function solveOne(p) {
  const grid = new Int8Array(p.width * p.height);
  const budget = nodeBudget(p);
  const work = { n: 0, nodes: 0 };
  // Probing DFS first (the proven solver for small/medium puzzles), capped
  // at 70% so the marginal search still gets a share on hard puzzles.
  const capProbe = Math.floor(budget * 0.7);
  const solved = searchProbe(p, grid, work, capProbe)
    || searchMarginal(p, grid, newBeliefState(p), work, budget, true, -1)
    || search(p, grid, work, budget);
  return solved || grid;
}

function main() {
  for (let k = 1; k <= 10; k++) {
    const id = 'i' + String(k).padStart(3, '0');
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solveOne(p);
    const lines = [];
    for (let y = 0; y < p.height; y++) {
      let s = '';
      for (let x = 0; x < p.width; x++) {
        s += grid[y * p.width + x] === FILLED ? '#' : '.';
      }
      lines.push(s);
    }
    const dir = join(OUTPUT_DIR, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), lines.join('\n') + '\n', 'utf8');
  }
}

main();
