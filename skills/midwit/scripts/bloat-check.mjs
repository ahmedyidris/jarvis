#!/usr/bin/env node
/**
 * bloat-check.mjs - the deterministic half of the midwit skill.
 *
 * Reads a draft and reports what judgment stops seeing: word count against the
 * mode ceiling, auto-cut vocabulary, hedges, recaps, em dashes, list nesting,
 * step count, and ledger lines that never paid rent.
 *
 * Usage:
 *   node bloat-check.mjs <file> [--mode answer|scope|audit]
 *                               [--original <file>]   (audit mode, for the 30% rule)
 *                               [--ledger <CUT.md>]   (charge the ledger)
 *                               [--json]
 *
 * Exit 0 = clean or advisory only. Exit 1 = at least one hard failure.
 */

import { readFileSync, existsSync } from "node:fs";

const MODES = {
  answer: { words: 80, steps: 3, label: "answer" },
  scope: { words: 300, steps: 5, label: "scope" },
  audit: { words: Infinity, steps: Infinity, label: "audit" },
};

// Phrases that let a claim avoid being checked. See references/burden-of-proof.md
const AUTOCUT = [
  "scalable", "scalability", "future-proof", "futureproof", "enterprise-grade",
  "best practice", "best practices", "industry standard", "battle-tested",
  "robust", "robustness", "extensible", "maintainable", "clean architecture",
  "separation of concerns", "in case you", "down the line", "as you grow",
  "you might want to", "you may want to", "you could consider",
  "for completeness", "worth noting", "it is worth mentioning",
  "it's worth mentioning", "comprehensive", "holistic",
];

const HEDGES = [
  "it depends", "generally speaking", "in most cases", "typically",
  "arguably", "to some extent", "more or less", "that said",
  "having said that", "of course, you", "keep in mind", "bear in mind",
  "as always", "ultimately", "at the end of the day",
];

const RECAPS = [
  "in summary", "to summarize", "to sum up", "in conclusion",
  "to recap", "overall,", "let me know if", "hope this helps",
  "feel free to", "as mentioned above", "as we discussed",
];

const args = process.argv.slice(2);
if (!args.length || args[0].startsWith("--")) {
  console.error("usage: node bloat-check.mjs <file> [--mode answer|scope|audit] [--original <file>] [--ledger <CUT.md>] [--json]");
  process.exit(2);
}

const file = args[0];
const flag = (name, fallback = null) => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 && args[i + 1] && !args[i + 1].startsWith("--") ? args[i + 1] : fallback;
};
const has = (name) => args.includes(`--${name}`);

if (!existsSync(file)) {
  console.error(`bloat-check: no such file: ${file}`);
  process.exit(2);
}

const modeName = (flag("mode", "answer") || "answer").toLowerCase();
const mode = MODES[modeName];
if (!mode) {
  console.error(`bloat-check: unknown mode "${modeName}". Use answer, scope or audit.`);
  process.exit(2);
}

const raw = readFileSync(file, "utf8");
const lines = raw.split("\n");

// Prose only: drop fenced code blocks so examples do not trip the vocabulary check.
let inFence = false;
const prose = lines.map((l) => {
  if (/^\s*```/.test(l)) { inFence = !inFence; return ""; }
  return inFence ? "" : l;
});

const wordCount = prose.join(" ").split(/\s+/).filter((w) => /[a-z0-9]/i.test(w)).length;

const findings = { hard: [], soft: [] };
const hits = (list, label, severity) => {
  const found = [];
  prose.forEach((line, i) => {
    const lower = line.toLowerCase();
    for (const phrase of list) {
      let from = 0, at;
      while ((at = lower.indexOf(phrase, from)) !== -1) {
        found.push({ line: i + 1, phrase, text: line.trim().slice(0, 90) });
        from = at + phrase.length;
      }
    }
  });
  if (found.length) findings[severity].push({ label, count: found.length, found });
  return found;
};

// 1. Word budget
if (wordCount > mode.words) {
  findings.hard.push({
    label: `over the ${mode.label} ceiling`,
    count: wordCount,
    detail: `${wordCount} words against a ceiling of ${mode.words}. Cut ${wordCount - mode.words}.`,
  });
}

// 2. Auto-cut vocabulary (hard: these never justify anything)
hits(AUTOCUT, "auto-cut vocabulary", "hard");

// 3. Hedges and recaps (soft: usually the sentence goes too)
hits(HEDGES, "hedge phrases", "soft");
hits(RECAPS, "recap or filler", "soft");

// 4. Em dashes (hard: house rule)
const emDashes = [];
prose.forEach((line, i) => {
  if (line.includes("—") || line.includes("&mdash;")) {
    emDashes.push({ line: i + 1, phrase: "em dash", text: line.trim().slice(0, 90) });
  }
});
if (emDashes.length) {
  findings.hard.push({ label: "em dashes", count: emDashes.length, found: emDashes });
}

// 5. Top-level numbered steps
const steps = prose.filter((l) => /^\s{0,1}\d+\.\s/.test(l)).length;
if (steps > mode.steps) {
  findings.hard.push({
    label: "too many steps",
    count: steps,
    detail: `${steps} numbered steps against a ceiling of ${mode.steps}. Steps past ${mode.steps} will be wrong by the time you reach them.`,
  });
}

// 6. List nesting deeper than two levels
const deepNest = [];
prose.forEach((line, i) => {
  const m = line.match(/^(\s+)[-*+]\s/);
  if (m && m[1].length >= 4) deepNest.push({ line: i + 1, phrase: "nested list", text: line.trim().slice(0, 90) });
});
if (deepNest.length) {
  findings.soft.push({ label: "list nesting past 2 levels", count: deepNest.length, found: deepNest });
}

// 7. Phase two
const phaseTwo = [];
prose.forEach((line, i) => {
  if (/\b(phase\s*(2|two|ii)|stage\s*(2|two))\b/i.test(line)) {
    phaseTwo.push({ line: i + 1, phrase: "phase two", text: line.trim().slice(0, 90) });
  }
});
if (phaseTwo.length) {
  findings.hard.push({ label: "phase two present", count: phaseTwo.length, found: phaseTwo });
}

// 8. Ledger: every element must have paid rent
const ledgerPath = flag("ledger");
let ledger = null;
if (ledgerPath) {
  if (!existsSync(ledgerPath)) {
    console.error(`bloat-check: no such ledger: ${ledgerPath}`);
    process.exit(2);
  }
  const lLines = readFileSync(ledgerPath, "utf8").split("\n");
  const items = [];
  let current = null;
  for (let i = 0; i < lLines.length; i++) {
    const line = lLines[i];
    if (/^\s*-\s+\S/.test(line) && !/^\s*-\s*(BECAUSE|CUT|KEEP):/i.test(line)) {
      current = { line: i + 1, text: line.trim().slice(0, 90), because: null, cut: /\bCUT\b/i.test(line) };
      items.push(current);
    } else if (current && /BECAUSE:/i.test(line)) {
      current.because = line.split(/BECAUSE:/i)[1].trim();
    }
  }
  const unpaid = items.filter((it) => !it.cut && (!it.because || it.because.length < 15));
  const weak = items.filter(
    (it) => it.because && AUTOCUT.some((p) => it.because.toLowerCase().includes(p))
  );
  ledger = { total: items.length, unpaid: unpaid.length, weak: weak.length };
  if (unpaid.length) {
    findings.hard.push({
      label: "ledger lines that never paid rent",
      count: unpaid.length,
      found: unpaid.map((u) => ({ line: u.line, phrase: "no BECAUSE", text: u.text })),
    });
  }
  if (weak.length) {
    findings.hard.push({
      label: "BECAUSE lines using auto-cut vocabulary",
      count: weak.length,
      found: weak.map((u) => ({ line: u.line, phrase: "invalid BECAUSE", text: u.text })),
    });
  }
}

// 9. Audit mode 30 percent rule
const originalPath = flag("original");
let shrink = null;
if (originalPath) {
  if (!existsSync(originalPath)) {
    console.error(`bloat-check: no such original: ${originalPath}`);
    process.exit(2);
  }
  const origWords = readFileSync(originalPath, "utf8").split(/\s+/).filter((w) => /[a-z0-9]/i.test(w)).length;
  const pct = origWords ? Math.round(((origWords - wordCount) / origWords) * 100) : 0;
  shrink = { origWords, wordCount, pct };
  if (pct < 30) {
    findings.hard.push({
      label: "audit did not shrink enough",
      count: pct,
      detail: `${origWords} words in, ${wordCount} out, ${pct}% shorter. Audit mode requires 30%, or a one-line statement that the original was already tight.`,
    });
  }
}

const hardCount = findings.hard.reduce((n, f) => n + 1, 0);

if (has("json")) {
  console.log(JSON.stringify({ file, mode: modeName, wordCount, steps, ledger, shrink, findings, pass: hardCount === 0 }, null, 2));
  process.exit(hardCount === 0 ? 0 : 1);
}

const bar = "-".repeat(64);
console.log(bar);
console.log(`midwit bloat-check  |  ${file}  |  mode: ${modeName}`);
console.log(`${wordCount} words (ceiling ${mode.words === Infinity ? "n/a" : mode.words})   ${steps} numbered steps`);
if (shrink) console.log(`shrink: ${shrink.origWords} -> ${shrink.wordCount} words, ${shrink.pct}% shorter`);
if (ledger) console.log(`ledger: ${ledger.total} elements, ${ledger.unpaid} unpaid, ${ledger.weak} weakly justified`);
console.log(bar);

const render = (group, heading) => {
  if (!group.length) return;
  console.log(`\n${heading}`);
  for (const f of group) {
    console.log(`  * ${f.label} (${f.count})`);
    if (f.detail) console.log(`      ${f.detail}`);
    if (f.found) {
      for (const h of f.found.slice(0, 12)) {
        console.log(`      L${h.line}  "${h.phrase}"  ${h.text}`);
      }
      if (f.found.length > 12) console.log(`      ... and ${f.found.length - 12} more`);
    }
  }
};

render(findings.hard, "HARD FAILURES (cut these before shipping)");
render(findings.soft, "SOFT SIGNALS (usually the whole sentence goes)");

console.log("");
if (hardCount === 0) {
  console.log(`RESULT: pass. 0 hard failures, ${findings.soft.length} soft signal group(s).`);
  process.exit(0);
} else {
  console.log(`RESULT: fail. ${hardCount} hard failure group(s). Run the pass again from step 4.`);
  process.exit(1);
}
