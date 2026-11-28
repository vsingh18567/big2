#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";

const defaultRuns = [
  ["combined", "runs/big2_v2/modal_belief_cardset_seed9403_metrics.jsonl"],
  ["history-only", "runs/big2_v2/modal_belief_history_seed9401_metrics.jsonl"],
  ["card-set-only", "runs/big2_v2/modal_cardset_seed9402_metrics.jsonl"],
];

const args = process.argv.slice(2);
const runs = args.length
  ? args.map((file) => [path.basename(file).replace(/_metrics\.jsonl$/, ""), file])
  : defaultRuns;

function readRows(file) {
  return fs
    .readFileSync(file, "utf8")
    .trim()
    .split(/\n/)
    .filter(Boolean)
    .map((line, index) => {
      try {
        return JSON.parse(line);
      } catch (error) {
        throw new Error(`${file}:${index + 1}: ${error.message}`);
      }
    });
}

function evalRow(row) {
  if (!row.eval) return null;
  const random = row.eval.random.aggregate.win_rate;
  const greedy = row.eval.greedy.aggregate.win_rate;
  const smart = row.eval.smart.aggregate.win_rate;
  return {
    batch: row.batch,
    random,
    greedy,
    smart,
    greedySmart: greedy + smart,
    entropy: row.entropy,
    kl: row.ppo?.approx_kl,
    clip: row.ppo?.clip_fraction,
    valueEv: row.ppo?.value_explained_variance,
    actionP: row.ppo?.action_probability_mean,
    trunc: row.truncated_candidate_lists,
  };
}

function fmt(value, digits = 3) {
  if (value === undefined || value === null || Number.isNaN(value)) return "";
  if (typeof value !== "number") return String(value);
  return value.toFixed(digits);
}

const summaries = runs.map(([name, file]) => {
  const rows = readRows(file);
  const evals = rows.map(evalRow).filter(Boolean);
  const bestGreedySmart = evals.reduce(
    (best, row) => (!best || row.greedySmart > best.greedySmart ? row : best),
    null,
  );
  const bestSmart = evals.reduce((best, row) => (!best || row.smart > best.smart ? row : best), null);
  return {
    name,
    file,
    rows,
    evals,
    lastRow: rows.at(-1),
    lastEval: evals.at(-1),
    bestGreedySmart,
    bestSmart,
  };
});

console.log("# Big2 v2 Metrics Summary\n");
console.log("## Runs\n");
console.log("| run | rows | last batch | eval batches | best G+S | best smart |");
console.log("| --- | ---: | ---: | --- | --- | --- |");
for (const summary of summaries) {
  console.log(
    [
      `| ${summary.name}`,
      summary.rows.length,
      summary.lastRow?.batch ?? "",
      summary.evals.map((row) => row.batch).join(", "),
      summary.bestGreedySmart
        ? `b${summary.bestGreedySmart.batch} ${fmt(summary.bestGreedySmart.greedySmart)}`
        : "",
      summary.bestSmart ? `b${summary.bestSmart.batch} ${fmt(summary.bestSmart.smart)}` : "",
    ].join(" | ") + " |",
  );
}

console.log("\n## Eval Trajectories\n");
for (const summary of summaries) {
  console.log(`### ${summary.name}\n`);
  console.log("| batch | random | greedy | smart | G+S | entropy | KL | clip | EV | action p | trunc |");
  console.log("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const row of summary.evals) {
    console.log(
      [
        `| ${row.batch}`,
        fmt(row.random),
        fmt(row.greedy),
        fmt(row.smart),
        fmt(row.greedySmart),
        fmt(row.entropy),
        fmt(row.kl, 4),
        fmt(row.clip),
        fmt(row.valueEv),
        fmt(row.actionP),
        row.trunc ?? "",
      ].join(" | ") + " |",
    );
  }
  const deltas = [];
  for (let index = 1; index < summary.evals.length; index += 1) {
    const prev = summary.evals[index - 1];
    const row = summary.evals[index];
    deltas.push(
      `b${prev.batch}->b${row.batch}: G+S ${fmt(row.greedySmart - prev.greedySmart, 3)}, smart ${fmt(
        row.smart - prev.smart,
        3,
      )}, greedy ${fmt(row.greedy - prev.greedy, 3)}`,
    );
  }
  if (deltas.length) {
    console.log(`\nDeltas: ${deltas.join("; ")}\n`);
  }
}

const [baseline, ...candidates] = summaries;
if (baseline && candidates.length) {
  console.log("## Common-Batch Comparison vs First Run\n");
  console.log("| run | batch | G+S delta | smart delta | greedy delta |");
  console.log("| --- | ---: | ---: | ---: | ---: |");
  const baselineByBatch = new Map(baseline.evals.map((row) => [row.batch, row]));
  for (const candidate of candidates) {
    for (const row of candidate.evals) {
      const base = baselineByBatch.get(row.batch);
      if (!base) continue;
      console.log(
        [
          `| ${candidate.name}`,
          row.batch,
          fmt(row.greedySmart - base.greedySmart),
          fmt(row.smart - base.smart),
          fmt(row.greedy - base.greedy),
        ].join(" | ") + " |",
      );
    }
  }
}
