#!/usr/bin/env node

import fs from "node:fs";
import path from "node:path";

const defaultRuns = [
  ["history+card-summary", "runs/big2_v2/modal_belief_cardset_seed9403_metrics.jsonl"],
  ["history-only", "runs/big2_v2/modal_belief_history_seed9401_metrics.jsonl"],
  ["card-summary-only", "runs/big2_v2/modal_cardset_seed9402_metrics.jsonl"],
];

const materialDelta = Number.parseFloat(process.env.BIG2_GATE_DELTA ?? "0.02");
const nearBestDelta = Number.parseFloat(process.env.BIG2_GATE_NEAR_BEST_DELTA ?? "0.005");
const klWarn = Number.parseFloat(process.env.BIG2_GATE_KL_WARN ?? "0.03");
const clipWarn = Number.parseFloat(process.env.BIG2_GATE_CLIP_WARN ?? "0.20");

const cliArgs = process.argv.slice(2);
const compact = cliArgs.includes("--compact");
const args = cliArgs.filter((arg) => arg !== "--compact");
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

function aggregate(row, opponent) {
  return row.eval?.[opponent]?.aggregate;
}

function evalRow(row) {
  if (!row.eval) return null;
  const random = aggregate(row, "random")?.win_rate;
  const greedy = aggregate(row, "greedy")?.win_rate;
  const smart = aggregate(row, "smart")?.win_rate;
  if (![random, greedy, smart].every((value) => typeof value === "number")) return null;
  return {
    batch: row.batch,
    random,
    greedy,
    smart,
    greedySmart: greedy + smart,
    kl: row.ppo?.approx_kl,
    clip: row.ppo?.clip_fraction,
    trainTrunc: row.truncated_candidate_lists ?? 0,
    evalTrunc: evalTruncation(row),
  };
}

function evalTruncation(row) {
  let total = 0;
  for (const opponent of ["random", "greedy", "smart"]) {
    const seats = row.eval?.[opponent]?.seats ?? {};
    for (const seat of Object.values(seats)) {
      total += seat.truncated_candidate_lists ?? 0;
    }
  }
  return total;
}

function fmt(value, digits = 3) {
  if (value === undefined || value === null || Number.isNaN(value)) return "";
  if (typeof value !== "number") return String(value);
  return value.toFixed(digits);
}

function analyze(evals) {
  let bestGreedySmart = null;
  let bestSmart = null;
  let consecutiveDisappointments = 0;
  const rows = [];

  for (const row of evals) {
    const priorBestGreedySmart = bestGreedySmart;
    const priorBestSmart = bestSmart;
    const technical = row.trainTrunc > 0 || row.evalTrunc > 0 || row.kl > klWarn || row.clip > clipWarn;
    const greedySmartMaterialDrop =
      priorBestGreedySmart !== null && row.greedySmart < priorBestGreedySmart.greedySmart - materialDelta;
    const smartMaterialDrop = priorBestSmart !== null && row.smart < priorBestSmart.smart - materialDelta;
    const nearGreedySmartBest =
      priorBestGreedySmart === null || row.greedySmart >= priorBestGreedySmart.greedySmart - nearBestDelta;
    const nearSmartBest = priorBestSmart === null || row.smart >= priorBestSmart.smart - nearBestDelta;
    const compensated = nearGreedySmartBest || nearSmartBest;
    const disappointing = technical || ((greedySmartMaterialDrop || smartMaterialDrop) && !compensated);

    if (disappointing) {
      consecutiveDisappointments += 1;
    } else {
      consecutiveDisappointments = 0;
    }

    const reasons = [];
    if (technical) reasons.push("technical");
    if (greedySmartMaterialDrop) reasons.push("G+S drop");
    if (smartMaterialDrop) reasons.push("smart drop");
    if (!reasons.length) reasons.push("ok");

    if (bestGreedySmart === null || row.greedySmart > bestGreedySmart.greedySmart) bestGreedySmart = row;
    if (bestSmart === null || row.smart > bestSmart.smart) bestSmart = row;

    rows.push({
      ...row,
      disappointing,
      consecutiveDisappointments,
      reasons: reasons.join(", "),
    });
  }

  return {
    rows,
    bestGreedySmart,
    bestSmart,
    last: rows.at(-1) ?? null,
    gate: consecutiveDisappointments >= 2 ? "cut/branch" : "continue",
    consecutiveDisappointments,
  };
}

console.log("# Big2 v2 Eval Gate\n");
console.log(
  `Rule: cut only after two consecutive disappointing evals. material_delta=${materialDelta}, near_best_delta=${nearBestDelta}, kl_warn=${klWarn}, clip_warn=${clipWarn}.\n`,
);

console.log("| run | evals | best G+S | best smart | last eval | strikes | gate if active |");
console.log("| --- | ---: | --- | --- | --- | ---: | --- |");

const detailed = [];
for (const [name, file] of runs) {
  const evals = readRows(file).map(evalRow).filter(Boolean);
  const result = analyze(evals);
  detailed.push([name, result]);
  console.log(
    [
      `| ${name}`,
      evals.length,
      result.bestGreedySmart ? `b${result.bestGreedySmart.batch} ${fmt(result.bestGreedySmart.greedySmart)}` : "",
      result.bestSmart ? `b${result.bestSmart.batch} ${fmt(result.bestSmart.smart)}` : "",
      result.last
        ? `b${result.last.batch} G+S ${fmt(result.last.greedySmart)} smart ${fmt(result.last.smart)}`
        : "",
      result.consecutiveDisappointments,
      result.gate,
    ].join(" | ") + " |",
  );
}

if (!compact) {
  console.log("\n## Eval Rows\n");
  for (const [name, result] of detailed) {
    console.log(`### ${name}\n`);
    console.log("| batch | random | greedy | smart | G+S | disappointing | strikes | reason |");
    console.log("| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |");
    for (const row of result.rows) {
      console.log(
        [
          `| ${row.batch}`,
          fmt(row.random),
          fmt(row.greedy),
          fmt(row.smart),
          fmt(row.greedySmart),
          row.disappointing ? "yes" : "no",
          row.consecutiveDisappointments,
          row.reasons,
        ].join(" | ") + " |",
      );
    }
    console.log();
  }
}
