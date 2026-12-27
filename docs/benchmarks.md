# Benchmarks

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

## Known weak spots

- **Totals are the weakest label** (F1 0.41 on Troy). Check them before relying on sums.
- **Business spreadsheets are hardest.** Every header row was right in 82% of DeEx files.
- **Very small tables** with two or three columns are harder. In cut-down test files with three columns and two records, the header was missed about 19% of the time. When such a table has no header at all, the first record is sometimes taken for one.
- **Side-by-side tables** are read as one wide table.
- **Merged cells, colours and bold text** are ignored.
- **Ambiguous dates** such as 03/04/2026 are read month first, and the column is marked `ambiguous_day_month`.
- **Mostly tested on English sheets.**
