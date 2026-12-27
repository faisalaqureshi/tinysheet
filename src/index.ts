import { labelRows } from './model.js';
import { convert } from './convert.js';
import { findHeader, keepRecords } from './keep.js';
import { toGrid } from './csv.js';
import type { Options, Result, RowLabel, Value } from './types.js';

export type * from './types.js';
export { toGrid };

export const LABELS: readonly RowLabel[] = ['title', 'header', 'group', 'data', 'total', 'note'];

const text = (v: unknown): string =>
  v == null ? '' : v instanceof Date ? (Number.isNaN(+v) ? '' : v.toISOString().slice(0, 10)) : String(v);

/** Rows of cells in, clean JSON out. Works with the output of any spreadsheet reader. */
export function parseGrid<Row = Record<string, Value>>(rows: readonly (readonly unknown[])[], options: Options = {}): Result<Row> {
  const grid = rows.map(r => Array.from(r, text));
  if (!grid.length) return { title: [], tables: [], notes: [], unsure_rows: [] };
  const { labels, confidence: p } = labelRows(grid);
  const y = findHeader(grid, keepRecords(grid, labels, p), p);
  const out: Result = { ...convert(grid, y), unsure_rows: y.flatMap((a, i) => a >= 0 && p[i] < .6 ? [i + 1] : []) };
  if (options.explain) out.row_labels = y.map(a => a < 0 ? null : LABELS[a]);
  return out as Result<Row>;
}

/** CSV, TSV, pipe- or semicolon-separated text in, clean JSON out. */
export function parseText<Row = Record<string, Value>>(source: string, options?: Options): Result<Row> {
  return parseGrid<Row>(toGrid(source), options);
}
