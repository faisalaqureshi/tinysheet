#!/usr/bin/env node
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { parseText } from './index.js';

const usage = `Usage: tinysheet <file.csv|file.xlsx> [-o out.json] [--explain]
       cat file.csv | tinysheet -`;

async function main(): Promise<void> {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { out: { type: 'string', short: 'o' }, explain: { type: 'boolean' }, help: { type: 'boolean', short: 'h' } }
  });
  if (values.help || positionals.length !== 1) {
    console.error(usage);
    process.exitCode = values.help ? 0 : 1;
    return;
  }
  const [file] = positionals, options = { explain: values.explain ?? false };
  const bytes = readFileSync(file === '-' ? 0 : file);
  let result: unknown;
  if (/\.xls[xm]$/i.test(file)) {
    const { parseXlsx } = await import('./xlsx.js').catch(() => {
      throw new Error('Excel files need one more package: npm install read-excel-file');
    });
    result = { sheets: Object.fromEntries((await parseXlsx(bytes, options)).map(s => [s.sheet, s.result])) };
  } else {
    let s = new TextDecoder().decode(bytes);
    if (s.includes('\uFFFD')) s = new TextDecoder('windows-1252').decode(bytes);
    result = parseText(s, options);
  }
  const json = JSON.stringify(result, null, 2) + '\n';
  if (values.out) writeFileSync(values.out, json);
  else process.stdout.write(json);
}

main().catch((e: Error) => {
  console.error(`tinysheet: ${e.message}`);
  process.exitCode = 1;
});
