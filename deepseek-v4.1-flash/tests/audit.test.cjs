'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.join(__dirname, '..');
const htmlPath = path.join(root, 'deepseek_v41_flash_operator_pd_analysis.html');
const html = fs.readFileSync(htmlPath, 'utf8');

// Invariant 1: Zero external CDN / fetch dependencies & valid script syntax
assert.ok(!/<script\b[^>]*\bsrc=["']https?:/i.test(html), 'No external CDN script allowed');
assert.ok(!/<link\b[^>]*\bhref=["']https?:/i.test(html), 'No external stylesheet allowed');
assert.ok(!/\bfetch\s*\(/.test(html), 'No local fetch() allowed (breaks file://)');

const jsonBlocks = {};
for (const bf of ['operators', 'curves', 'timeline']) {
  const bp = path.join(root, 'data', `${bf}.bundle.json`);
  if (fs.existsSync(bp)) jsonBlocks[`${bf}-data`] = JSON.parse(fs.readFileSync(bp, 'utf8'));
}

let engineCode = '';
for (const [, attrs, body] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
  if (attrs.includes('src=')) {
    const rel = attrs.match(/src=["']([^"']+)["']/)?.[1];
    assert.ok(rel && fs.existsSync(path.join(root, rel)), `Missing local loader ${rel}`);
    new vm.Script(fs.readFileSync(path.join(root, rel), 'utf8'));
  } else if (attrs.includes('application/json')) {
    const id = attrs.match(/id="([^"]+)"/)?.[1];
    assert.ok(id, 'JSON script must have an id');
    jsonBlocks[id] = JSON.parse(body);
  } else if (body.trim()) {
    new vm.Script(body);
    if (attrs.includes('id="engine-script"')) engineCode = body;
  }
}
assert.ok(engineCode, 'engine-script must be present');

const ctx = vm.createContext({
  Math, Number, Object, Array, String, Boolean, Set, JSON,
  document: {
    getElementById: id => (jsonBlocks[id] ? { textContent: JSON.stringify(jsonBlocks[id]) } : null),
    querySelectorAll: () => []
  }
});
vm.runInContext(engineCode, ctx);

// Invariant 2: Exact 510,286,023,000 B Checkpoint Reconciliation & KV Regime Exactness
const m1 = ctx.calculateRankMemory({
  dp: 1, tp: 1, pcp: 1, ep: 1, totalGiB: 600, util: 95, reserveGiB: 2,
  quant: 'mxfp', engramMode: 'hbm_replicated', includeDSpark: true, includeVision: true, casts: false, eplbRedundant: 0
});
assert.equal(m1.valid, true);
assert.equal(m1.weightBytes, 510286023000, 'Must match exact 48-shard safetensors byte sum');
assert.equal(ctx.calculateKvLayout({ kvRegime: 'hf_sm100_890' }).kvBytesPerToken, 890);
assert.equal(ctx.calculateKvLayout({ kvRegime: 'vllm034_sm90_fp8' }).kvBytesPerToken, 1790);
assert.equal(ctx.calculateKvLayout({ kvRegime: 'ascend_a5_packed' }).poolBytes, 462848);
assert.equal(ctx.calculateKvLayout({ kvRegime: 'ascend_a3_prod' }).poolBytes, 540928);

// Invariant 3: Decimal Bandwidth (10^12) vs Binary GiB (2^30)
assert.equal(m1.reserveBytes, 2 * (2 ** 30));
assert.equal(jsonBlocks['model-spec-data'].devices[0].memoryBandwidth, 4.0e12);
const baseCfg = {
  input: 16384, output: 1024, ttft: 8.0, tpot: 0.04, acceptRatio: 3.8,
  fidelity: 'analytic', statMode: 'mean', decodeMode: 'mtp', cedReplay: true,
  dPrefixLayout: 'independent', quant: 'mxfp', kvRegime: 'ascend_a5_packed',
  util: 90, reserveGiB: 5, maxP: 8, maxD: 24,
  p: { hw: 'ascend-950dt-96g', nodes: 1, tp: 1, pcp: 1, ep: 8, eplbRedundant: 2 },
  d: { hw: 'ascend-950dt-96g', nodes: 1, tp: 1, pcp: 1, ep: 8, eplbRedundant: 2 }
};

// Invariant 4: O = 1 Decode boundary (notApplicable)
const o1 = ctx.calculatePDSimulation({ ...baseCfg, output: 1 });
assert.equal(o1.valid, true);
assert.equal(o1.d.notApplicable, true);
assert.equal(o1.d.best, null);
assert.equal(o1.d.results.length, 0);

// Invariant 5: Short-output MTP (O = 2 -> decodeTokens = 1, q = 1, r = 1, zero draft cost)
const o2Mtp = ctx.calculatePDSimulation({ ...baseCfg, output: 2, decodeMode: 'mtp', maxD: 4 });
const o2Ar = ctx.calculatePDSimulation({ ...baseCfg, output: 2, decodeMode: 'ar', maxD: 4 });
assert.ok(Math.abs(o2Mtp.d.results[0].duration - o2Ar.d.results[0].duration) < 1e-12, 'O=2 MTP must skip draft overhead');

// Invariant 6: Exact AR Context Integration for O = 1..16
const o9Ar = ctx.calculatePDSimulation({ ...baseCfg, output: 9, decodeMode: 'ar', maxD: 2 });
let exactStepSum = 0;
for (let s = 0; s < 8; s++) {
  exactStepSum += ctx.forwardCost({ ...baseCfg, decodeMode: 'ar' }, { ...baseCfg.d, dp: 8, pcp: 1 }, 2, 1, 16384 + s, 'decode').seconds;
}
assert.ok(Math.abs(o9Ar.d.results[1].duration - exactStepSum) < 1e-12, 'AR O<=16 must match exact step sum');

// Invariant 7: Shared-Prefix Memory Conservation without Compute Change
const sSim = ctx.calculatePDSimulation({ ...baseCfg, maxD: 4, dPrefixLayout: 'shared' });
const iSim = ctx.calculatePDSimulation({ ...baseCfg, maxD: 4, dPrefixLayout: 'independent' });
const savedExpected = 3 * Math.floor(baseCfg.input / sSim.d.memory.blockTokens) * sSim.d.memory.poolBytes;
assert.ok(Math.abs((iSim.d.results[3].kvBytes - sSim.d.results[3].kvBytes) - savedExpected) < 1e-6);
assert.ok(Math.abs(iSim.d.results[3].duration - sSim.d.results[3].duration) < 1e-12);

// Invariant 8: KV Regime / Dtype Consistency (890 B/tok FP4 vs 1790 B/tok FP8)
const fp4Sim = ctx.calculatePDSimulation({ ...baseCfg, kvRegime: 'hf_sm100_890', maxD: 4 });
const fp8Sim = ctx.calculatePDSimulation({ ...baseCfg, kvRegime: 'vllm034_sm90_fp8', maxD: 4 });
assert.ok(fp4Sim.d.memory.blocks > fp8Sim.d.memory.blocks, 'Smaller KV bytes/tok must yield more blocks');
assert.ok(fp8Sim.d.results[3].kvBytes > fp4Sim.d.results[3].kvBytes, 'Larger KV bytes/tok must use more KV bytes');
assert.ok(fp8Sim.d.results[3].itlSeconds >= fp4Sim.d.results[3].itlSeconds, 'Larger KV bytes/tok cannot be faster in memory-bound decode');

// Invariant 9 & 10: Monotonic Peak Memory, Ideal Hardware Floor, and CED Replay Speedup
const sim = ctx.calculatePDSimulation(baseCfg);
const ideal = ctx.calculatePDSimulation({ ...baseCfg, fidelity: 'ideal' });
const noCed = ctx.calculatePDSimulation({ ...baseCfg, cedReplay: false });
assert.ok(sim.p.results[0].duration < noCed.p.results[0].duration, 'CED Bounded Replay must speed up long Prefill');
for (const stage of ['p', 'd']) {
  let prev = 0;
  for (let i = 0; i < sim[stage].results.length; i++) {
    const r = sim[stage].results[i];
    assert.ok(r.peakBytes >= prev, 'Peak memory must be non-decreasing with batch');
    prev = r.peakBytes;
    assert.ok(Math.abs(r.peakBytes - (sim[stage].memory.weightBytes + sim[stage].memory.reserveBytes + r.kvBytes + r.workspace)) < 1e-6);
    assert.ok(r.duration >= ideal[stage].results[i].duration - 1e-12, 'Analytic duration must respect ideal hardware floor');
  }
}

// Invariant 11: Invalid Input & DeepSeek-V4.1 Architectural Guards (o_groups=8, 24-head Engram)
for (const bad of [{ input: NaN }, { output: 0 }, { ttft: -1 }, { acceptRatio: 0 }, { acceptRatio: 12 }]) {
  assert.equal(ctx.calculatePDSimulation({ ...baseCfg, ...bad }).valid, false);
}
assert.equal(ctx.calculateRankMemory({ dp: 1, tp: 16, pcp: 1, ep: 16, totalGiB: 64, util: 90, reserveGiB: 4 }).valid, false, 'TP=16 violates o_groups=8');
assert.equal(ctx.calculateRankMemory({ dp: 16, tp: 1, pcp: 1, ep: 16, totalGiB: 64, util: 90, reserveGiB: 4, engramMode: 'hbm_sharded' }).valid, false, '24 Engram heads cannot shard across 16 ranks');

// Invariant 12: UI Statistical Consistency (worst vs mean)
const meanLong = ctx.calculatePDSimulation({ ...baseCfg, output: 8192, statMode: 'mean', maxD: 4 });
const worstLong = ctx.calculatePDSimulation({ ...baseCfg, output: 8192, statMode: 'worst', maxD: 4 });
assert.ok(worstLong.d.results[2].tpotSeconds >= meanLong.d.results[2].tpotSeconds, 'Worst-case tail TPOT must be >= mean TPOT');
assert.ok(worstLong.d.results[2].qps <= meanLong.d.results[2].qps + 1e-12, 'Worst-case QPS must be <= mean QPS');

console.log('ALL 12 AUDIT INVARIANTS PASSED: syntax/offline, exact 510,286,023,000B checkpoint, units, O=1, O=2, AR O<=16 exact sum, shared-prefix, KV regime consistency, monotonic HBM, ideal floor + CED, o_groups=8 & 24-head guards, mean/worst consistency.');

// Bonus DOM Smoke Test: Verify all 7 tabs render cleanly without runtime exceptions
const domNodes = {};
function makeEl(id) {
  return {
    id, hidden: false, innerHTML: '', textContent: jsonBlocks[id] ? JSON.stringify(jsonBlocks[id]) : '',
    dataset: {}, setAttribute() {}, addEventListener() {}, showModal() {}, close() {},
    querySelector: () => ({ onchange: null, oninput: null, onclick: null, addEventListener() {} }),
    querySelectorAll: () => []
  };
}
const domCtx = vm.createContext({
  Math, Number, Object, Array, String, Boolean, Set, JSON,
  window: { addEventListener() {} },
  location: { hash: '#operators' },
  history: { replaceState() {} },
  document: {
    getElementById: id => (domNodes[id] ||= makeEl(id)),
    querySelectorAll: () => []
  }
});
vm.runInContext(engineCode, domCtx);
for (const reqId of ['op-flow-svg', 'op-detail-drawer', 'cache-root', 'weights-root', 'performance-root', 'curves-root', 'timeline-root', 'provenance-root']) {
  assert.ok(domNodes[reqId] && domNodes[reqId].innerHTML.length > 100, `Tab container #${reqId} must render non-empty markup`);
}
console.log('DOM SMOKE TEST PASSED: All 7 interactive tabs & dialogs rendered cleanly.');
