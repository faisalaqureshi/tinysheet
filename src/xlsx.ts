import readXlsxFile from 'read-excel-file/universal';
import { parseGrid } from './index.js';
import type { Options, Result } from './index.js';

/** Every sheet of an .xlsx workbook. Needs the optional `read-excel-file` package. */
export async function parseXlsx(file: ArrayBuffer | ArrayBufferView | Blob, options?: Options): Promise<{ sheet: string; result: Result }[]> {
  const sheets = await readXlsxFile(file);
  return sheets.map(s => ({ sheet: s.sheet, result: parseGrid(s.data, options) }));
}
