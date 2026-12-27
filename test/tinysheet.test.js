import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { parseGrid, parseText } from '../dist/index.js';
import { parseXlsx } from '../dist/xlsx.js';

const at = f => new URL('./fixtures/' + f, import.meta.url);

for (const f of ['sales-report.csv', 'payroll-register.tsv', 'lab-results.csv', 'plain.csv', 'two-tables.csv'])
  test(`${f} matches the Python version`, () => {
    assert.deepEqual(parseText(readFileSync(at(f), 'utf8'), { explain: true }), JSON.parse(readFileSync(at(f + '.json'), 'utf8')));
  });

test('stacked headers, groups and bad values', () => {
  const [t] = parseText(readFileSync(at('sales-report.csv'), 'utf8')).tables;
  assert.deepEqual(t.rows[0], { group: 'East', Store: 'Boston', Opened: '2018-03-14', 'Q3 2025 Units': 1204, 'Q3 2025 Revenue': 48160, 'Q4 2025 Units': 1390, 'Q4 2025 Revenue': 55600 });
  assert.deepEqual(t.issues.map(i => i.value), ['sometime in 2017', 'twelve']);
});

test('leading zeros survive', () => {
  assert.equal(parseText(readFileSync(at('payroll-register.tsv'), 'utf8')).tables[0].rows[0]['Emp ID'], '00412');
});

test('grids may hold numbers, dates, nulls and short rows', () => {
  const r = parseGrid([['Name', 'Joined', 'Score'], ['Ana', new Date('2024-05-01'), 7], ['Bo', null, 9.5], ['Cy']]);
  assert.deepEqual(r.tables[0].rows, [{ Name: 'Ana', Joined: '2024-05-01', Score: 7 }, { Name: 'Bo', Joined: null, Score: 9.5 }, { Name: 'Cy', Joined: null, Score: null }]);
});

test('tiny two-column files keep their header', () => {
  const t = parseText('Store,Opened\nA,2024-01-02\nB,2024-02-03\n').tables[0];
  assert.deepEqual(t.rows, [{ Store: 'A', Opened: '2024-01-02' }, { Store: 'B', Opened: '2024-02-03' }]);
});

test('empty input', () => {
  assert.deepEqual(parseText(''), { title: [], tables: [], notes: [], unsure_rows: [] });
  assert.deepEqual(parseText('\n\n').tables, []);
});

test('a column named __proto__ is just a column', () => {
  const r = parseText('__proto__,amount\nx,1\ny,2\nz,3\n').tables[0].rows[0];
  assert.equal(Object.getPrototypeOf(r), Object.prototype);
  assert.equal(Object.hasOwn(r, '__proto__'), true);
});

test('Excel workbooks', async () => {
  const [a, b] = await parseXlsx(readFileSync(at('workbook.xlsx')));
  assert.equal(a.sheet, 'Headcount');
  assert.deepEqual(a.result.title, ['Q1 Headcount']);
  assert.deepEqual(a.result.tables[0].rows, [{ Team: 'Ops', Start: '2024-01-05', Count: 12 }, { Team: 'Eng', Start: '2024-02-09', Count: 30 }]);
  assert.deepEqual(a.result.tables[0].totals, [{ Team: 'Total', Count: 42 }]);
  assert.equal(b.result.tables[0].rows.length, 5);
});

test('command line', () => {
  const run = (args, input) => JSON.parse(execFileSync(process.execPath, [new URL('../dist/cli.js', import.meta.url).pathname, ...args], { input, encoding: 'utf8' }));
  assert.equal(run(['-'], readFileSync(at('plain.csv'))).tables[0].rows.length, 6);
  assert.equal(run([at('workbook.xlsx').pathname]).sheets.Plain.tables[0].rows.length, 5);
});
