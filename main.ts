// Nonogram solver, written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Method: exact line consistency by dynamic programming over block placements
// (a line is forced to a cell value only when every placement consistent with
// the known cells agrees on it), propagated to a fixed point over all rows and
// columns with a dirty-line queue, then depth-first search with propagation at
// every node. Fully deterministic: no clock, no randomness, no environment
// reads beyond the input/output directories; the search is bounded by a
// deterministic node budget, so two runs write byte-identical output.
//
// Usage (as the grader runs it): node /bot/main.ts
// Locally: MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget per puzzle (branch attempts). Reached only on
// pathological puzzles; the fallback then still writes a valid-format grid.
const NODE_BUDGET = 1500;

type Clue = number[];

interface Puzzle {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clueOf = (s: string): Clue => {
    const t = s.trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  for (let r = 0; r < h; r++) rows.push(clueOf(lines[1 + r] ?? '0'));
  const cols: Clue[] = [];
  for (let c = 0; c < w; c++) cols.push(clueOf(lines[1 + h + c] ?? '0'));
  return { w, h, rows, cols };
}

/**
 * Exact line solver. `cells` (length n, -1 unknown / 0 empty / 1 filled) is
 * solved in place: cells forced by every consistent placement are written.
 * Returns the number of newly forced cells, or -1 on contradiction.
 *
 * pref[i][j]: first i blocks fit in cells[0..j) with every non-block cell
 * there empty. suff[i][j]: last i blocks fit in cells[j..n) the same way.
 * A start of block i at s is valid when its cells can be filled and the
 * prefix/suffix around it are placeable. A cell is forced filled when no
 * valid placement leaves it empty, forced empty when no valid placement
 * covers it with a block.
 */
class LineSolver {
  private pref: Uint8Array;
  private suff: Uint8Array;
  private bad: Int32Array;
  private diff: Int32Array;
  private filledPoss: Uint8Array;
  private emptyPoss: Uint8Array;

  constructor(maxN: number, maxK: number) {
    const cells = (maxK + 1) * (maxN + 1);
    this.pref = new Uint8Array(cells);
    this.suff = new Uint8Array(cells);
    this.bad = new Int32Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.filledPoss = new Uint8Array(maxN);
    this.emptyPoss = new Uint8Array(maxN);
  }

  solve(cells: Int8Array, clue: Clue): number {
    const n = cells.length;
    const k = clue.length;
    const W = n + 1;
    const pref = this.pref;
    const suff = this.suff;
    const bad = this.bad;

    // bad[j] = number of known-empty cells in [0..j); range [s..e) can be
    // filled iff bad[e] - bad[s] == 0.
    bad[0] = 0;
    for (let j = 0; j < n; j++) bad[j + 1] = bad[j] + (cells[j] === 0 ? 1 : 0);
    const rangeFilled = (s: number, e: number): boolean => bad[e] - bad[s] === 0;
    const emptyOk = (j: number): boolean => cells[j] !== 1;

    // pref[0][j]: first j cells all empty-able.
    pref[0] = 1;
    for (let j = 1; j <= n; j++) pref[j] = pref[j - 1] && emptyOk(j - 1) ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const row = i * W;
      const prev = (i - 1) * W;
      pref[row] = 0;
      const len = clue[i - 1]!;
      for (let j = 1; j <= n; j++) {
        let v = 0;
        if (emptyOk(j - 1) && pref[row + j - 1]) {
          v = 1;
        } else {
          const s = j - len;
          if (s >= 0 && rangeFilled(s, j)) {
            if (i === 1) {
              if (pref[s]) v = 1;
            } else if (s >= 1 && emptyOk(s - 1) && pref[prev + s - 1]) {
              v = 1;
            }
          }
        }
        pref[row + j] = v;
      }
    }
    if (!pref[k * W + n]) return -1;

    // suff[0][j]: cells [j..n) all empty-able.
    suff[n] = 1;
    for (let j = n - 1; j >= 0; j--) suff[j] = suff[j + 1] && emptyOk(j) ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const row = i * W;
      const prev = (i - 1) * W;
      suff[row + n] = 0;
      const len = clue[k - i]!;
      for (let j = n - 1; j >= 0; j--) {
        let v = 0;
        if (emptyOk(j) && suff[row + j + 1]) {
          v = 1;
        } else {
          const e = j + len;
          if (e <= n && rangeFilled(j, e)) {
            if (i === 1) {
              if (suff[e]) v = 1;
            } else if (e < n && emptyOk(e) && suff[prev + e + 1]) {
              v = 1;
            }
          }
        }
        suff[row + j] = v;
      }
    }

    // Valid starts of each block -> coverage diff -> filledPossible.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let i = 0; i < k; i++) {
      const len = clue[i]!;
      for (let s = 0; s + len <= n; s++) {
        const e = s + len;
        if (!rangeFilled(s, e)) continue;
        if (i === 0) {
          if (!pref[s]) continue;
        } else if (!(s >= 1 && emptyOk(s - 1) && pref[i * W + s - 1])) {
          continue;
        }
        if (i === k - 1) {
          if (!suff[e]) continue;
        } else if (!(e < n && emptyOk(e) && suff[(k - i - 1) * W + e + 1])) {
          continue;
        }
        diff[s]++;
        diff[e]--;
      }
    }
    const filledPoss = this.filledPoss;
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      filledPoss[p] = run > 0 ? 1 : 0;
    }

    // emptyPossible[p]: some split of the blocks around an empty cell p.
    const emptyPoss = this.emptyPoss;
    for (let p = 0; p < n; p++) {
      let v = 0;
      if (emptyOk(p)) {
        for (let i = 0; i <= k; i++) {
          if (pref[i * W + p] && suff[(k - i) * W + p + 1]) {
            v = 1;
            break;
          }
        }
      }
      emptyPoss[p] = v;
    }

    let changed = 0;
    for (let p = 0; p < n; p++) {
      if (cells[p] !== -1) continue;
      if (!filledPoss[p]) {
        cells[p] = 0;
        changed++;
      } else if (!emptyPoss[p]) {
        cells[p] = 1;
        changed++;
      }
    }
    return changed;
  }
}

class PuzzleSolver {
  private p: Puzzle;
  private ls: LineSolver;
  private buf: Int8Array;
  private queue: number[];
  private inQueue: Uint8Array;
  private nodes = 0;

  constructor(p: Puzzle, maxK: number) {
    this.p = p;
    const maxN = Math.max(p.w, p.h);
    this.ls = new LineSolver(maxN, maxK);
    this.buf = new Int8Array(maxN);
    this.queue = [];
    this.inQueue = new Uint8Array(p.w + p.h);
  }

  /**
   * Propagate line consistency to a fixed point. Mutates grid. False on
   * contradiction. `seed` lists the lines to start dirty (null = all lines,
   * used once at the root); a DFS node seeds only the branched cell's row
   * and column, so each node costs a cascade, not a full sweep.
   */
  propagate(grid: Int8Array, seed: number[] | null = null): boolean {
    const { w, h, rows, cols } = this.p;
    const q = this.queue;
    const inQ = this.inQueue;
    let qh = 0;
    q.length = 0;
    inQ.fill(0);
    if (seed === null) {
      for (let id = 0; id < w + h; id++) {
        q.push(id);
        inQ[id] = 1;
      }
    } else {
      for (const id of seed) {
        if (!inQ[id]) {
          q.push(id);
          inQ[id] = 1;
        }
      }
    }
    while (qh < q.length) {
      const id = q[qh++]!;
      inQ[id] = 0;
      if (id < h) {
        // Row id.
        const base = id * w;
        this.buf.set(grid.subarray(base, base + w));
        const r = this.ls.solve(this.buf.subarray(0, w), rows[id]!);
        if (r < 0) return false;
        if (r > 0) {
          for (let c = 0; c < w; c++) {
            if (grid[base + c] === -1 && this.buf[c] !== -1) {
              grid[base + c] = this.buf[c]!;
              const cid = h + c;
              if (!inQ[cid]) {
                inQ[cid] = 1;
                q.push(cid);
              }
            }
          }
        }
      } else {
        // Column id - h.
        const c = id - h;
        for (let r2 = 0; r2 < h; r2++) this.buf[r2] = grid[r2 * w + c]!;
        const r = this.ls.solve(this.buf.subarray(0, h), cols[c]!);
        if (r < 0) return false;
        if (r > 0) {
          for (let r2 = 0; r2 < h; r2++) {
            if (grid[r2 * w + c] === -1 && this.buf[r2] !== -1) {
              grid[r2 * w + c] = this.buf[r2]!;
              if (!inQ[r2]) {
                inQ[r2] = 1;
                q.push(r2);
              }
            }
          }
        }
      }
    }
    return true;
  }

  private isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
    return true;
  }

  /**
   * Probing: for every unknown cell, try both values with propagation on a
   * copy; a value that contradicts forces the other value in the real grid.
   * Repeats passes until a pass forces nothing. Bounded by a deterministic
   * attempt budget. Returns false on contradiction.
   */
  private probe(grid: Int8Array): boolean {
    const { w, h } = this.p;
    // Probing cracks medium puzzles (i005 needed ~14.5k attempts) but barely
    // moves the 60-70 ones, so cap its work by puzzle size.
    const budget = w * h <= 2500 ? 16000 : 8000;
    let attempts = 0;
    for (;;) {
      let forced = 0;
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] !== -1) continue;
        const r = Math.floor(idx / w);
        const c = idx - r * w;
        let contradicted = -1;
        for (let v = 1; v >= 0; v--) {
          if (++attempts > budget) return true;
          const g = grid.slice();
          g[idx] = v;
          if (!this.propagate(g, [r, h + c])) {
            contradicted = v;
            break;
          }
        }
        if (contradicted >= 0) {
          grid[idx] = 1 - contradicted;
          if (!this.propagate(grid, [r, h + c])) return false;
          forced++;
        }
      }
      if (forced === 0) return true;
      if (this.isSolved(grid)) return true;
    }
  }

  /** Branch cell: first unknown cell of the row with the fewest unknowns. */
  private chooseCell(grid: Int8Array): number {
    const { w, h } = this.p;
    let bestRow = -1;
    let bestCount = Infinity;
    for (let r = 0; r < h; r++) {
      let count = 0;
      const base = r * w;
      for (let c = 0; c < w; c++) if (grid[base + c] === -1) count++;
      if (count > 0 && count < bestCount) {
        bestCount = count;
        bestRow = r;
        if (count === 1) break;
      }
    }
    if (bestRow < 0) return -1;
    const base = bestRow * w;
    for (let c = 0; c < w; c++) if (grid[base + c] === -1) return base + c;
    return -1;
  }

  /** Iterative DFS with propagation at every node. Returns a solved grid or null. */
  search(grid: Int8Array): Int8Array | null {
    this.nodes = 0;
    if (!this.propagate(grid)) return null;
    if (this.isSolved(grid)) return grid;
    // Single-cell probing cracks most of what plain propagation leaves;
    // only then fall back to depth-first search.
    if (!this.probe(grid)) return null;
    if (this.isSolved(grid)) return grid;
    interface Frame {
      grid: Int8Array;
      cell: number;
      next: number; // 1 -> try filled, 0 -> try empty, -1 -> exhausted
    }
    const stack: Frame[] = [];
    const first = this.chooseCell(grid);
    if (first < 0) return grid;
    stack.push({ grid, cell: first, next: 1 });
    while (stack.length > 0) {
      const f = stack[stack.length - 1]!;
      if (f.next < 0) {
        stack.pop();
        continue;
      }
      const val = f.next;
      f.next = val === 1 ? 0 : -1;
      if (++this.nodes > NODE_BUDGET) return null;
      const g = f.grid.slice();
      g[f.cell] = val;
      const r0 = Math.floor(f.cell / this.p.w);
      const c0 = f.cell - r0 * this.p.w;
      if (!this.propagate(g, [r0, this.p.h + c0])) continue;
      if (this.isSolved(g)) return g;
      const cell = this.chooseCell(g);
      if (cell < 0) return g;
      stack.push({ grid: g, cell, next: 1 });
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.p.w * this.p.h).fill(-1);
    const solved = this.search(grid);
    // Fallback: best-effort partial grid (unknowns become empty) so the
    // answer is always in the stated format.
    const out = solved ?? grid;
    for (let i = 0; i < out.length; i++) if (out[i] === -1) out[i] = 0;
    return out;
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  let maxK = 0;
  for (const c of p.rows) maxK = Math.max(maxK, c.length);
  for (const c of p.cols) maxK = Math.max(maxK, c.length);
  return new PuzzleSolver(p, maxK).solve();
}

function main(): void {
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    let grid: Int8Array;
    try {
      grid = solvePuzzle(p);
    } catch {
      grid = new Int8Array(p.w * p.h).fill(0);
    }
    const lines: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let s = '';
      const base = r * p.w;
      for (let c = 0; c < p.w; c++) s += grid[base + c] === 1 ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
