// Copy the trained weights into the TypeScript package after retraining.
import { readFileSync, writeFileSync } from 'node:fs';
const b = readFileSync(new URL('../python/tinysheet/model.bin', import.meta.url));
writeFileSync(new URL('../src/model-data.ts', import.meta.url),
  `// Generated from python/tinysheet/model.bin by scripts/embed-model.mjs. 8-bit weights, base64.\nexport const MODEL_BASE64: string =\n  "${b.toString('base64')}";\n`);
