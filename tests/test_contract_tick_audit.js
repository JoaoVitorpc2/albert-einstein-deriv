"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("static/index.html", "utf8");

function extractFunction(name) {
  const marker = `function ${name}(`;
  const start = html.indexOf(marker);
  assert.notEqual(start, -1, `Missing function: ${name}`);
  const open = html.indexOf("{", start);
  assert.notEqual(open, -1, `Missing function body: ${name}`);
  let depth = 0;
  for (let index = open; index < html.length; index += 1) {
    if (html[index] === "{") depth += 1;
    if (html[index] === "}") {
      depth -= 1;
      if (depth === 0) return html.slice(start, index + 1);
    }
  }
  throw new Error(`Unclosed function body: ${name}`);
}

const context = {
  state: { symbol: "R_10", lastLiveTickMeta: { symbol: "R_10", epoch: 1002 } },
  performance: { now: () => 123.5 },
  DERIV_TICK_INTERVAL_MS: 2000,
  positiveDerivEpoch(value) {
    const parsed = Number(value);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  },
  finiteDerivMoney(value) {
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  },
  isApiTrue(value) {
    return value === true || value === 1 || value === "1";
  },
};

const functions = [
  "recordContractTickObservation",
  "buildExpectedTickGapAudit",
  "buildContractTickAudit",
  "recordContractLifecycleUpdate",
  "isContractSettled",
].map(extractFunction).join("\n");
vm.createContext(context);
vm.runInContext(functions, context);

function newMeta(epoch) {
  return {
    symbol: "R_10",
    derivEpoch: epoch,
    predictionEpoch: epoch,
    derivTickId: `R_10:${epoch}`,
    durationTicks: 1,
    durationUnit: "t",
    observedContractTicks: [],
  };
}

function observe(meta, epoch, previousEpoch, previousIdentity) {
  return context.recordContractTickObservation(meta, {
    epoch,
    identity: `R_10:${epoch}`,
    digit: epoch % 10,
    previousEpoch,
    previousIdentity,
    receivedAt: epoch + 0.25,
  });
}

// A cadence gap is reported as missing expected slots only. No synthetic tick
// is inserted into the market history or used to shift the forecast.
{
  const gapFour = context.buildExpectedTickGapAudit(1000, 1004, 2000);
  assert.equal(gapFour.missing_expected_tick_count, 1);
  assert.deepEqual(Array.from(gapFour.missing_expected_epochs), [1002]);
  const gapSix = context.buildExpectedTickGapAudit(1000, 1006, 2000);
  assert.equal(gapSix.missing_expected_tick_count, 2);
  assert.deepEqual(Array.from(gapSix.missing_expected_epochs), [1002, 1004]);
  assert.equal(context.buildExpectedTickGapAudit(1000, 1002, 2000), null);
}

// Happy path: the first real successor is the entry spot, the second is the
// one-tick expiry spot. Duplicate WebSocket delivery must not add another tick.
{
  const meta = newMeta(1000);
  assert.equal(observe(meta, 1002, 1000, "R_10:1000"), true);
  assert.equal(observe(meta, 1002, 1000, "R_10:1000"), false);
  assert.equal(observe(meta, 1004, 1002, "R_10:1002"), true);
  assert.equal(meta.observedContractTicks.length, 2);
  assert.equal(meta.observedContractTicks[0].sequence_valid, true);
  assert.equal(meta.observedContractTicks[1].sequence_valid, true);

  const audit = context.buildContractTickAudit(meta, {
    status: "won",
    is_expired: 1,
    is_sold: 0,
    tick_count: 1,
    entry_spot_time: 1002,
    exit_spot_time: 1004,
    tick_stream: [
      { epoch: 1002, tick: 101.25, tick_display_value: "101.25" },
      { epoch: 1003, tick: null, tick_display_value: null },
      { epoch: 1004, tick: 101.45, tick_display_value: "101.45" },
    ],
  });
  assert.equal(audit.requested_duration_ticks, 1);
  assert.equal(audit.api_tick_count, 1);
  assert.equal(audit.api_tick_count_matches_request, true);
  assert.equal(audit.entry_observed_tick_index, 0);
  assert.equal(audit.observed_expiry_candidate_epoch, 1004);
  assert.equal(audit.exit_matches_observed_expiry_candidate, true);
  assert.equal(audit.tick_stream_source, "tick_stream");
  assert.equal(audit.api_tick_stream_tick_distance, 1);
  assert.equal(audit.api_tick_stream_matches_requested_duration, true);
}

// A missing local tick breaks the observed chain. The audit must report an
// unknown expiry candidate rather than inventing a one-tick timestamp.
{
  const meta = newMeta(2000);
  assert.equal(observe(meta, 2004, 2002, "R_10:2002"), true);
  assert.equal(observe(meta, 2006, 2004, "R_10:2004"), true);
  assert.equal(meta.observedContractTicks[0].sequence_valid, false);
  assert.equal(meta.observedContractTicks[1].sequence_valid, false);

  const audit = context.buildContractTickAudit(meta, {
    status: "lost",
    is_expired: 1,
    is_sold: 0,
    tick_count: 2,
    entry_spot_time: 2004,
    exit_spot_time: 2006,
    tick_stream: [
      { epoch: 2003, tick: null, tick_display_value: null },
      { epoch: 2004, tick: 200.1, tick_display_value: "200.1" },
    ],
    audit_details: {
      all_ticks: [
        { epoch: 2004, tick: 200.1, name: "entry" },
        { epoch: 2006, tick: 200.0, name: "exit" },
      ],
    },
  });
  assert.equal(audit.observed_expiry_candidate_epoch, null);
  assert.equal(audit.exit_matches_observed_expiry_candidate, null);
  assert.equal(audit.tick_stream_source, "audit_details.all_ticks");
  assert.equal(audit.api_tick_count_matches_request, false);
  assert.equal(audit.api_tick_stream_matches_requested_duration, true);
}

// Explicit Deriv expiry/sale flags are terminal signals even if status is stale.
// Financial release still requires the separate numeric P/L protection path.
{
  assert.equal(context.isContractSettled({
    status: "open",
    is_expired: 1,
    is_sold: 0,
  }), true);
  assert.equal(context.isContractSettled({
    status: "open",
    is_expired: 0,
    is_sold: 1,
  }), true);
  assert.equal(context.isContractSettled({
    status: "open",
    is_expired: 0,
    is_sold: 0,
  }), false);
  assert.equal(context.isContractSettled({ status: "won" }), true);
  assert.equal(context.isContractSettled({ status: "lost" }), true);
  assert.equal(context.isContractSettled({ status: "sold" }), true);
  assert.equal(context.isContractSettled({ status: "cancelled" }), true);
}


// Contract lifecycle telemetry records state transitions, ignores repeated
// identical subscription updates, and preserves explicit expiry/sale flags.
{
  const meta = newMeta(3000);
  const open = {
    status: "open",
    is_expired: 0,
    is_sold: 0,
    tick_count: 0,
    entry_spot_time: 3002,
    exit_spot_time: null,
  };
  context.state.lastLiveTickMeta.epoch = 3002;
  assert.equal(context.recordContractLifecycleUpdate(meta, open), true);
  assert.equal(meta.contractLifecycleUpdates.length, 1);
  assert.equal(meta.contractLifecycleUpdates[0].current_market_tick_epoch, 3002);
  assert.equal(context.recordContractLifecycleUpdate(meta, open), false);
  assert.equal(meta.contractLifecycleUpdates.length, 1);

  const expiredFlagWithStaleStatus = {
    status: "open",
    is_expired: 1,
    is_sold: 0,
    tick_count: 1,
    entry_spot_time: 3002,
    exit_spot_time: 3004,
  };
  context.state.lastLiveTickMeta.epoch = 3004;
  assert.equal(context.recordContractLifecycleUpdate(meta, expiredFlagWithStaleStatus), true);
  assert.equal(meta.contractLifecycleUpdates.length, 2);
  assert.equal(meta.contractLifecycleUpdates[1].current_market_tick_epoch, 3004);
  assert.equal(context.isContractSettled(expiredFlagWithStaleStatus), true);

  const terminal = { ...expiredFlagWithStaleStatus, status: "won" };
  context.state.lastLiveTickMeta.epoch = 3006;
  assert.equal(context.recordContractLifecycleUpdate(meta, terminal), true);
  assert.equal(meta.contractLifecycleUpdates.length, 3);
  assert.equal(meta.contractLifecycleUpdates[2].status, "won");
  assert.equal(meta.contractLifecycleUpdates[2].current_market_tick_epoch, 3006);
  assert.equal(context.isContractSettled(terminal), true);

  const audit = context.buildContractTickAudit(meta, {
    status: "won",
    tick_count: 1,
    entry_spot_time: 3002,
    exit_spot_time: 3004,
    tick_stream: [
      { epoch: 3002, tick: 111.1 },
      { epoch: 3004, tick: 111.2 },
    ],
  });
  assert.equal(audit.lifecycle_updates.length, 3);
  assert.equal(audit.lifecycle_updates[1].current_market_tick_epoch, 3004);
}

console.log("One-tick contract audit regression tests passed.");
