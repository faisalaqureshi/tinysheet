// Scores measured on public files. Strudel figures are the ones its authors published (EDBT 2021).
const RESULTS={
 note:'Strudel is a published research method built for these files. Its scores are its authors’ own, from different test splits. A score of 1.00 is perfect. For the three sets it trained on, each file was scored by a copy of the model that had not seen it.',
 sets:[
  {t:'Sheets from sites it never saw',d:'Troy benchmark, 200 hand-labelled files. Average F1 across all six row types.',b:[['Tinysheet',84],['Strudel',73]]},
  {t:'Header rows on the same files',d:'Troy benchmark. F1 for header rows only.',b:[['Tinysheet',95],['Strudel',80]]},
  {t:'US statistical tables',d:'SAUS, 223 files, 10-fold test. Average F1 across row types.',b:[['Tinysheet',95],['Strudel',90]]},
  {t:'Mixed business spreadsheets',d:'DeEx, 444 files, 10-fold test. The hardest set for both.',b:[['Tinysheet',77],['Strudel',71]]},
  {t:'Crime statistics',d:'CIUS, 269 files, 10-fold test. Effectively a tie.',b:[['Tinysheet',96],['Strudel',96]]},
  {t:'Finding the column names in everyday CSVs',d:'503 FiveThirtyEight files, none used in training. Most have a header on row 1, so this set is easier.',u:1,b:[['Tinysheet',99.4],['DuckDB',96.6],['csv.Sniffer',94]]}
 ],
 slips:['<b>Totals are its weakest label.</b> On unfamiliar sites it often calls a total row ordinary data, above all when the row doesn’t say “total”.',
  '<b>Real business files are the hardest.</b> On the mixed set, every header row was exactly right in 82% of files, against 96% or more on the two government sets.',
  '<b>Text-only tables without number columns</b> give it little to tell a header from the first record.',
  '<b>Tables placed side by side</b> on one sheet are read as one wide table.',
  '<b>Merged cells, colours and bold text are ignored.</b> It reads only the cell text.',
  '<b>Ambiguous dates</b> such as 03/04/2026 are read as month first, and the column is flagged.']
};
