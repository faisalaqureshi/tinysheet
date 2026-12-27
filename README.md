# tinysheet

Turn messy spreadsheets into clean JSON with a 133 KB model. Runs offline in Node.js and browsers. No API key.

**[Try the demo](https://faisalaqureshi.github.io/tinysheet/)** · [GitHub](https://github.com/faisalaqureshi/tinysheet) · [Benchmarks](https://github.com/faisalaqureshi/tinysheet/blob/main/docs/benchmarks.md)

![A messy sales report being labelled row by row, then turned into JSON](https://raw.githubusercontent.com/faisalaqureshi/tinysheet/main/docs/assets/tinysheet.gif)

Real spreadsheets have titles, stacked headers, subtotals and footnotes wrapped around the data. tinysheet works out what each row is, then gives you typed records.

## Install

```sh
npm install tinysheet-csv-js
```

ES modules only, with TypeScript types included. Needs Node.js 20+ or a modern browser. The model is inside the package, so nothing is downloaded at runtime.

## Quick start

```ts
import { parseText } from 'tinysheet-csv-js';

const csv = `Regional Sales Summary,,,
,,,
Store,Opened,Units,Revenue
East,,,
Boston,03/14/2018,"1,204",$48160.00
Albany,11/02/2020,860,$34400.00
Hartford,06/21/2019,715,$28600.00
Salem,02/11/2022,640,$25600.00
Dover,08/30/2021,twelve,$19920.00
Total,,"3,419",$156680.00
,,,
Source: point-of-sale export,,,`;

const { title, tables, notes } = parseText(csv);

title;               // ['Regional Sales Summary']
tables[0].rows[0];   // { group: 'East', Store: 'Boston', Opened: '2018-03-14', Units: 1204, Revenue: 48160 }
tables[0].totals;    // [{ group: 'East', Store: 'Total', Units: 3419, Revenue: 156680 }]
tables[0].issues;    // [{ row: 9, column: 'Units', value: 'twelve', problem: 'expected a number' }]
notes;               // ['Source: point-of-sale export']
```

## More ways to use it

**Command line**

```sh
npx tinysheet-csv-js report.csv
npx tinysheet-csv-js report.csv -o report.json --explain
```

**Excel**, with one optional package (`npm install read-excel-file`)

```ts
import { parseXlsx } from 'tinysheet-csv-js/xlsx';

const sheets = await parseXlsx(await file.arrayBuffer());
sheets[0].result.tables;
```

**Rows you already have**, from Google Sheets, SheetJS or a database

```ts
import { parseGrid } from 'tinysheet-csv-js';

parseGrid([['Name', 'Team', 'Score'], ['Ana', 'Ops', 7], ['Bo', 'Eng', 9.5]]);
```

**Your own row type.** This helps your editor and isn't checked at runtime.

```ts
type Store = { Store: string; Opened: string | null };
const { tables } = parseText<Store>(csv);
```

## Output

| Field | What it holds |
|---|---|
| `title` | Lines above the table, such as a report name or run date |
| `tables[].columns` | Name, type and date format of each column, in sheet order |
| `tables[].rows` | The records. Numbers are numbers, dates are `YYYY-MM-DD`, "n/a" and "-" are `null` |
| `tables[].totals` | Total and subtotal rows, kept out of the records |
| `tables[].issues` | Values that don't fit their column, with the original row number |
| `notes` | Footnotes and source lines |
| `unsure_rows` | Rows the model was less than 60% sure about |

Stacked headers are joined, so "Q3 2025" over "Units" becomes `Q3 2025 Units`. Codes with leading zeros stay text.

## How it works

A small network (125,164 weights) looks along each cell's row and column, then labels every row as title, header, group, data, total or note. Plain code builds the JSON from those labels. The model never writes a value, so it can't invent one, but it can put a row in the wrong place.

## How accurate is it?

On 200 hand-labelled sheets from sites it never trained on, it scores **0.84** average F1 across the six row types. [Strudel](https://github.com/lanchiang/strudel), a research method built for these files, published 0.73. The two weren't run under identical conditions, and there is no comparison with large language models yet. [Full results and caveats](https://github.com/faisalaqureshi/tinysheet/blob/main/docs/benchmarks.md).

## Know before you rely on it

- **Check totals.** They are its weakest label, and a total can end up among the records.
- **Tiny tables** with two or three columns can lose their header.
- **Side-by-side tables** are read as one wide table.
- **Merged cells, colours and bold text** are ignored.
- **Dates like 03/04/2026** are read month first. The column is marked `ambiguous_day_month` when nothing settles it.

## Links

- [Python version](https://github.com/faisalaqureshi/tinysheet/blob/main/python/README.md), with the same model
- [Report a problem](https://github.com/faisalaqureshi/tinysheet/issues). Spreadsheets that break it are especially welcome. Please remove private data first.
- To build it yourself, clone the repo and run `npm install`, then `npm test`.

The code is MIT. The training data has [its own terms](https://github.com/faisalaqureshi/tinysheet/blob/main/THIRD_PARTY.md).
