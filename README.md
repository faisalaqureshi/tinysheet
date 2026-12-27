# tinysheet

Turn messy spreadsheets into clean JSON with a 133 KB model. Runs offline in Node.js and browsers. No API key.

[Try the demo](https://faisalaqureshi.github.io/tinysheet/) · [Output](#output) · [Benchmarks](#benchmarks) · [Limits](#limits)

![A messy sales report being labelled row by row, then turned into JSON](docs/assets/tinysheet.gif)

Real spreadsheets have titles, stacked headers, subtotals and footnotes wrapped around the data. Most CSV readers expect one header row and then records. tinysheet works out what each row is, then gives you the records.

## Install

```sh
npm install tinysheet-csv-js
```

Written in TypeScript, with types included and no required dependencies. Needs Node.js 20+ or a modern browser. The model is inside the package, so there is nothing to download at runtime.

## Use it

```ts
import { parseText } from 'tinysheet-csv-js';

const { tables } = parseText(csv);

tables[0].rows[0];
// { group: 'East', Store: 'Boston', Opened: '2018-03-14', 'Q3 2025 Units': 1204, ... }

tables[0].issues[0];
// { row: 14, column: 'Q4 2025 Units', value: 'twelve', problem: 'expected a number' }
```

Pass your own row type if you know the shape:

```ts
type Store = { Store: string; Opened: string | null };
const { tables } = parseText<Store>(csv);
```

The type is a convenience and is not checked at runtime.

**Rows from another library** (Google Sheets, SheetJS, a database):

```ts
import { parseGrid } from 'tinysheet-csv-js';
parseGrid([['Name', 'Score'], ['Ana', 7], ['Bo', 9.5]]);
```

**Excel**, with one optional package (`npm install read-excel-file`):

```ts
import { parseXlsx } from 'tinysheet-csv-js/xlsx';
const sheets = await parseXlsx(await file.arrayBuffer());
sheets[0].result.tables;
```

**Command line:**

```sh
npx tinysheet-csv-js report.csv
npx tinysheet-csv-js report.csv -o report.json --explain
```

**Python:** the same model and the same output live in [`python/`](python). It needs only numpy, plus openpyxl for Excel files.

## Output

| Field | What it holds |
|---|---|
| `title` | Lines above the table, such as a report name or run date |
| `tables[].columns` | Name, type and date format for each column, in sheet order |
| `tables[].rows` | The records. Numbers are numbers, dates are `YYYY-MM-DD`, "n/a" and "-" are `null` |
| `tables[].totals` | Total and subtotal rows, kept out of the records |
| `tables[].issues` | Values that don't fit the rest of their column, with the original row number |
| `notes` | Footnotes and source lines |
| `unsure_rows` | Rows the model was less than 60% sure about |

Stacked headers are joined ("Q3 2025" over "Units" becomes `Q3 2025 Units`). Group headings become a `group` field. Codes with leading zeros stay text.

## How it works

1. Each cell becomes 36 simple features (is it a number, how long is it, does it equal the sum above it) and a few hashed words.
2. A small network with 125,164 weights looks along each cell's row and column, then labels every row: title, header, group, data, total or note.
3. Plain code builds the JSON from those labels. The model never writes a value, so it can't invent one. It can still put a row in the wrong place.

## Benchmarks

Row labels, average F1 over the six types (1.0 is perfect):

| Test files | tinysheet | Strudel |
|---|---|---|
| Troy: 200 files from sites not used in training | **0.842** | 0.730 |
| SAUS: 223 US statistical tables | **0.954** | 0.899 |
| DeEx: 444 business spreadsheets | **0.768** | 0.710 |
| CIUS: 269 crime statistics tables | 0.963 | 0.960 |

[Strudel](https://github.com/lanchiang/strudel) is a research method built for these files. Its numbers are the ones its authors published (EDBT 2021).

Finding the column names in 503 everyday CSVs from FiveThirtyEight, none used in training:

| tinysheet | Always pick row 1 | DuckDB `sniff_csv` | Python `csv.Sniffer` |
|---|---|---|---|
| **99.4%** | 97.6% | 96.6% | 94.0% |

Speed: a median of 25 ms per sheet over 1,698 sheets, in Node.js on a 2-core cloud machine. Very wide or long sheets can take several seconds.

**Read these with care**

- This is not a controlled head-to-head. The splits differ from Strudel's, and tinysheet also trained on 9,000 generated sheets and on SAUS, CIUS and DeEx together.
- SAUS, CIUS and DeEx are 10-fold tests, with whole files held out. Troy uses the shipped model.
- The scores measure the model's row labels. They don't measure whether the final JSON is right end to end.
- In the FiveThirtyEight test, the answer key says row 1 unless a manual check showed otherwise.
- No comparison with large language models has been run yet.

## Limits

- **Totals are the weakest label** (F1 0.41 on Troy). Check them before relying on sums.
- **Business spreadsheets are hardest.** Every header row was right in 82% of DeEx files.
- **Very small tables** with two or three columns are harder. In cut-down test files with three columns and two records, the header was missed about 19% of the time. When such a table has no header at all, the first record is sometimes taken for one.
- **Side-by-side tables** are read as one wide table.
- **Merged cells, colours and bold text** are ignored.
- **Ambiguous dates** such as 03/04/2026 are read month first, and the column is marked `ambiguous_day_month`.
- **Mostly tested on English sheets.**

## Development

```sh
npm install       # needed once, before npm test or npm publish
npm test          # builds, then checks the output against the Python version
npm run demo      # rebuilds docs/tinysheet.js for the demo page
```

The scripts in [`training/`](training) show how the model was trained and scored. They have the original machine's paths and need the source datasets, so treat them as a reference and not a one-command rebuild.

## License

The code is MIT. See [THIRD_PARTY.md](THIRD_PARTY.md) for the training data and its terms.
