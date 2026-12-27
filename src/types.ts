export type RowLabel = 'title' | 'header' | 'group' | 'data' | 'total' | 'note';
export type ColumnType = 'text' | 'integer' | 'number' | 'currency' | 'percent' | 'date' | 'boolean' | 'email' | 'phone' | 'url' | 'id' | 'empty';
export type Value = string | number | boolean | null;

export interface Column {
  name: string;
  type: ColumnType;
  /** Dates only: the format most of the column uses. Values come out as YYYY-MM-DD. */
  format?: string;
  /** Dates only: true when nothing in the column shows whether day or month comes first. */
  ambiguous_day_month?: boolean;
}

export interface CellIssue {
  /** Row in the original sheet, counting from 1. */
  row: number;
  column: string;
  value: string;
  problem: string;
}

export interface Table<Row = Record<string, Value>> {
  /** Rows the column names came from, counting from 1. */
  header_rows: number[];
  /** In sheet order. Use this, not object key order, when order matters. */
  columns: Column[];
  rows: Row[];
  totals: Record<string, Value>[];
  issues: CellIssue[];
}

export interface Result<Row = Record<string, Value>> {
  title: string[];
  tables: Table<Row>[];
  notes: string[];
  /** Rows the model was less than 60% sure about, counting from 1. */
  unsure_rows: number[];
  /** Present when you pass { explain: true }. null marks a blank row. */
  row_labels?: (RowLabel | null)[];
}

export interface Options {
  /** Include the label given to every row. */
  explain?: boolean;
}
