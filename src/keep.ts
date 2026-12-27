import { DATA, GROUP, HEAD, META, NOTE } from './convert.js';

/** Never drop a record on a guess. */
export function keepRecords(grid: string[][], labels: number[], confidence: number[]): number[] {
  // an unsure title, group or note row with 2+ filled cells stays data
  const y = labels.map((a, i) => (a === META || a === GROUP || a === NOTE) && confidence[i] < .65 && grid[i].filter(c => c.trim()).length > 1 ? DATA : a);
  // a group with nothing under it is not a group
  for (let i = y.length - 1, next = NOTE as number; i >= 0; i--) {
    if (y[i] === -1) continue;
    if (y[i] === GROUP && next === NOTE) y[i] = DATA;
    next = y[i];
  }
  return y;
}

/** No header anywhere, and an unsure first row made only of words: call it the header. */
export function findHeader(grid: string[][], y: number[], confidence: number[]): number[] {
  const i = y.findIndex(a => a !== -1);
  if (y.includes(HEAD) || i < 0 || y[i] !== DATA || confidence[i] >= .8 || !y.includes(DATA, i + 1)) return y;
  const c = grid[i].map(s => s.trim()).filter(Boolean);
  if (c.length < 2 || new Set(c).size < c.length || c.some(s => /[0-9]/.test(s))) return y;
  return y.map((a, k) => k === i ? HEAD : a);
}
