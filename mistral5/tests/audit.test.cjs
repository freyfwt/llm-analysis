'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'mistral5_operator_pd_analysis.html'), 'utf8');

// 1. Parse inline JSON & execute engine script inside isolated node:vm sandbox
const specMatch = html.match(/<script\b[^>]*id="model-spec-data"[^>]*>([\s\S]*?)<\/script>/);
const engMatch = html.match(/<script\b[^>]*id="engine-script"[^>]*>([\s\S]*?)<\/script>/);
assert.ok(specMatch && engMatch, 'Missing synced model-spec-data or engine-script blocks');
const specJson = JSON.parse(specMatch[1]);

const ctx = vm.createContext({
  console, Math, Number, Array, Object, Set, String, Boolean, JSON,
  document: { getElementById: id => (id === 'model-spec-data' ? { textContent: specMatch[1] } : null) }
});
new vm.Script(engMatch[1]).runInContext(ctx);
const { calculateCacheProfile, calculateRankMemory, forwardCost, calculatePDSimulation, buildOpGraph } = ctx;
const GiB = vm.runInContext('GiB', ctx);

// 2. Exact Checkpoint Byte Reconciliation (Nano & Flash)
const nanoDisk = calculateRankMemory({ modelId: 'nano', dp: 1, tp: 1, ep: 1, totalGiB: 128, util: 90, reserveGiB: 6, casts: false, includeMtp: true, includeVision: true });
assert.equal(nanoDisk.valid, true);
assert.equal(nanoDisk.weightBytes, 63283851710, 'Nano exact safetensors disk bytes mismatch');

const nanoRt = calculateRankMemory({ modelId: 'nano', dp: 1, tp: 1, ep: 1, totalGiB: 122, util: 90, reserveGiB: 6, casts: true, includeMtp: true, includeVision: true });
assert.equal(nanoRt.valid, true);
assert.ok(nanoRt.weightBytes < nanoDisk.weightBytes, 'Nano runtime MXFP8 conversion must reduce HBM vs disk');
assert.ok(nanoRt.rawKvBudget > 40 * GiB, 'Nano must fit comfortably on 1x Ascend 950PR-128G with >40 GiB KV headroom');

const flashDisk = calculateRankMemory({ modelId: 'flash', dp: 1, tp: 1, ep: 1, totalGiB: 300, util: 90, reserveGiB: 6, casts: false, includeMtp: true, includeVision: true });
assert.equal(flashDisk.valid, true);
assert.equal(flashDisk.weightBytes, 258257436246, 'Flash exact safetensors disk bytes mismatch');

const flashTp4 = calculateRankMemory({ modelId: 'flash', dp: 1, tp: 4, ep: 4, totalGiB: 138, util: 90, reserveGiB: 6, casts: true, includeMtp: true, includeVision: true });
assert.equal(flashTp4.valid, true);
assert.ok(flashTp4.rawKvBudget > 50 * GiB, 'Flash TP4/EP4 must fit on 4x Ascend 950DT-144G');

// 3. Unit discipline (Decimal TB/s, Binary GiB)
assert.equal(GiB, 1073741824);
assert.equal(specJson.devices.find(d => d.id === 'ascend-950pr-128g').memoryBandwidth, 1.6e12);
assert.equal(specJson.devices.find(d => d.id === 'ascend-950dt-144g').memoryBandwidth, 4.0e12);

// Base PD config helper
const basePd = (overrides = {}) => ({
  modelId: 'nano', input: 4096, output: 128, ttft: 2.0, tpot: 0.025, itlLimit: 0.1,
  dSloMode: 'both', decodeMode: 'mtp', acceptRatio: 2.5, apcHitRate: 0,
  dPrefixLayout: 'independent', kvDtype: 'fp8', ssmDtype: 'fp32', fidelity: 'effective',
  util: 90, reserveGiB: 6, sp: false, includeVision: true,
  p: { hw: 'ascend-950pr-128g', nodes: 1, tp: 1, ep: 8, pcp: 1 },
  d: { hw: 'ascend-950dt-144g', nodes: 1, tp: 1, ep: 8, pcp: 1 },
  maxP: 8, maxD: 16, ...overrides
});

// 4. O = 1 Boundary (Pure Decode notApplicable)
const o1 = calculatePDSimulation(basePd({ output: 1 }));
assert.equal(o1.valid, true);
assert.equal(o1.d.notApplicable, true);
assert.equal(o1.d.best, null);
assert.equal(o1.d.results.length, 0);

// 5. Short-output speculative truncation (O = 2 => 1 decode token, 0 draft overhead)
const o2Mtp = calculatePDSimulation(basePd({ output: 2, decodeMode: 'mtp' }));
const o2Ar = calculatePDSimulation(basePd({ output: 2, decodeMode: 'ar' }));
assert.equal(o2Mtp.valid, true);
assert.ok(Math.abs(o2Mtp.d.results[0].duration - o2Ar.d.results[0].duration) < 1e-12, 'At O=2, MTP must truncate to 1 token with 0 draft overhead');

// 6. Exact Context Integration for O = 2..16 at AR (< 1e-9 relative error vs token loop)
for (const outLen of [2, 6, 16]) {
  const cfg = basePd({ output: outLen, decodeMode: 'ar', maxD: 4 });
  const sim = calculatePDSimulation(cfg);
  let manual = 0;
  for (let s = 0; s < outLen - 1; s++) {
    manual += forwardCost(cfg, { ...cfg.d, dp: 8, pcp: 1 }, 2, 1, cfg.input + s, 'decode').seconds;
  }
  const relErr = Math.abs(sim.d.results[1].duration - manual) / manual;
  assert.ok(relErr < 1e-9, `O=${outLen} context integration relErr=${relErr}`);
}

// 7. Prefix Sharing Conservation (shared vs independent changes kvBytes cleanly, duration identical)
const ind = calculatePDSimulation(basePd({ dPrefixLayout: 'independent', input: 8192, maxD: 6 }));
const shr = calculatePDSimulation(basePd({ dPrefixLayout: 'shared', input: 8192, maxD: 6 }));
const rInd = ind.d.results[3], rShr = shr.d.results[3]; // batch = 4
const sharedBlocks = Math.floor(8192 / ind.d.memory.blockTokens);
assert.equal(rInd.kvBytes - rShr.kvBytes, (4 - 1) * sharedBlocks * ind.d.memory.poolBytes);
assert.equal(rInd.duration, rShr.duration);
assert.equal(rInd.tpotSeconds, rShr.tpotSeconds);

// 8. KV Dtype Consistency
const fp8Sim = calculatePDSimulation(basePd({ kvDtype: 'fp8', input: 16384, maxD: 4 }));
const bf16Sim = calculatePDSimulation(basePd({ kvDtype: 'bf16', input: 16384, maxD: 4 }));
assert.ok(bf16Sim.d.memory.kvBytesPerToken > fp8Sim.d.memory.kvBytesPerToken);
assert.ok(bf16Sim.d.results[0].kvBytes > fp8Sim.d.results[0].kvBytes);

// 9. Monotonic Peak Memory & Exact Component Sum
for (const res of [ind.d, calculatePDSimulation(basePd({ modelId: 'flash', p: { hw: 'ascend-950pr-128g', nodes: 1, tp: 4, ep: 8, pcp: 1 }, d: { hw: 'ascend-950dt-144g', nodes: 1, tp: 4, ep: 8, pcp: 1 } })).d]) {
  for (let i = 0; i < res.results.length; i++) {
    const r = res.results[i];
    assert.equal(r.peakBytes, res.memory.weightBytes + res.memory.reserveBytes + r.kvBytes + r.gdpStateBytes + r.workspace);
    if (i > 0) assert.ok(r.peakBytes >= res.results[i - 1].peakBytes);
  }
}

// 10. Hardware Floor Invariant (T_effective >= T_ideal) & 950DT faster than 950PR on Decode
for (const mid of ['nano', 'flash']) {
  const tp = mid === 'flash' ? 4 : 1;
  const eff = calculatePDSimulation(basePd({ modelId: mid, fidelity: 'effective', p: { hw: 'ascend-950pr-128g', nodes: 1, tp, ep: 8, pcp: 1 }, d: { hw: 'ascend-950dt-144g', nodes: 1, tp, ep: 8, pcp: 1 } }));
  const ideal = calculatePDSimulation(basePd({ modelId: mid, fidelity: 'ideal', p: { hw: 'ascend-950pr-128g', nodes: 1, tp, ep: 8, pcp: 1 }, d: { hw: 'ascend-950dt-144g', nodes: 1, tp, ep: 8, pcp: 1 } }));
  assert.ok(eff.p.results[0].duration >= ideal.p.results[0].duration, `${mid} P effective >= ideal`);
  assert.ok(eff.d.results[0].tpotSeconds >= ideal.d.results[0].tpotSeconds, `${mid} D effective >= ideal`);
}
const dtDec = calculatePDSimulation(basePd({ d: { hw: 'ascend-950dt-144g', nodes: 1, tp: 1, ep: 8, pcp: 1 } })).d.results[0].tpotSeconds;
const prDec = calculatePDSimulation(basePd({ d: { hw: 'ascend-950pr-128g', nodes: 1, tp: 1, ep: 8, pcp: 1 } })).d.results[0].tpotSeconds;
assert.ok(dtDec < prDec, 'Ascend 950DT (4.0 TB/s) must decode faster than Ascend 950PR (1.6 TB/s)');

// 11. Invalid Input Rejection
for (const bad of [
  { modelId: 'nano', dp: 1, tp: 3, ep: 1, totalGiB: 128, util: 90, reserveGiB: 6 },
  { modelId: 'nano', dp: 1, tp: 16, ep: 1, totalGiB: 128, util: 90, reserveGiB: 6 }, // 24 % 16 != 0
  { modelId: 'flash', dp: 1, tp: 16, ep: 1, totalGiB: 128, util: 90, reserveGiB: 6 }, // 40 % 16 != 0
  { modelId: 'nano', dp: NaN, tp: 1, ep: 1, totalGiB: 128, util: 90, reserveGiB: 6 },
  { modelId: 'nano', dp: 1, tp: 1, ep: 3, totalGiB: 128, util: 90, reserveGiB: 6 },
  { modelId: 'nano', dp: 1, tp: 1, ep: 1, totalGiB: -1, util: 90, reserveGiB: 6 }
]) {
  const res = calculateRankMemory(bad);
  assert.equal(res.valid, false, 'Expected invalid config to be rejected');
  assert.ok(res.errors.length > 0);
}
assert.equal(calculatePDSimulation(basePd({ input: 0 })).valid, false);
assert.equal(calculatePDSimulation(basePd({ ttft: Infinity })).valid, false);

// 12. Cache profile sanity + dynamic SVG node non-overlap across all 4 operator views
assert.equal(calculateCacheProfile('nano', { tp: 1, kvDtype: 'fp8', includeMtp: false }).kvBytesPerToken, 5280);
assert.equal(calculateCacheProfile('flash', { tp: 1, kvDtype: 'fp8', includeMtp: false }).kvBytesPerToken, 7920);
for (const mid of ['nano', 'flash']) {
  for (const view of ['macro', 'gdp', 'sparse', 'moe']) {
    const g = buildOpGraph(mid, view, 'decode');
    for (let i = 0; i < g.nodes.length; i++) {
      for (let j = i + 1; j < g.nodes.length; j++) {
        const a = g.nodes[i], b = g.nodes[j];
        const ovX = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const ovY = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        assert.ok(!(ovX > 0 && ovY > 0), `Node overlap in ${mid}/${view}: ${a.id} vs ${b.id}`);
      }
    }
  }
}
console.log('ALL 12 MISTRAL-5 / ASCEND-950 AUDIT INVARIANTS PASSED!');
