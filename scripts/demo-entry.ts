// Internals the demo page needs so people can correct a label and rebuild the JSON.
import { labelRows } from '../src/model.js';
import { findHeader, keepRecords } from '../src/keep.js';

export { convert } from '../src/convert.js';
export { LABELS, toGrid } from '../src/index.js';

export function label(grid: string[][]) {
  const { labels, confidence } = labelRows(grid);
  return { y: findHeader(grid, keepRecords(grid, labels, confidence), confidence), p: confidence };
}
