'use strict';

const GiB = 2 ** 30;
const MiB = 2 ** 20;
const TB = 1e12;
const GB = 1e9;
const MB = 1e6;

function loadJsonScript(id, fallback) {
  if (typeof document === 'undefined' || !document.getElementById) return fallback;
  const el = document.getElementById(id);
  if (!el || !el.textContent || !el.textContent.trim()) return fallback;
  try { return JSON.parse(el.textContent); } catch (_) { return fallback; }
}

const specData = loadJsonScript('model-spec-data', { model: {}, weightComponents: [], kvRegimes: [], devices: [], presets: [] });
const operatorsData = loadJsonScript('operators-data', { shapeSymbols: [], views: [] });
const curvesData = loadJsonScript('curves-data', { batches: [], operatorCurves: [], cedAblation: {}, qsliAblation: [], a3SupernodeMeasured: [] });
const timelineData = loadJsonScript('timeline-data', { lanesAscend: [], lanesSm100: [], kernels: [] });

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtGiB = b => (b / GiB).toFixed(2) + ' GiB';
const fmtMiB = b => (b / MiB).toFixed(2) + ' MiB';
const fmtGBDec = b => (b / GB).toFixed(2) + ' GB';
const fmtMs = s => (s * 1e3).toFixed(2) + ' ms';
const fmtInt = n => Math.round(n).toLocaleString('en-US');

function resolveKvRegime(cfg) {
  const regimes = specData.kvRegimes || [];
  let id = cfg.kvRegime;
  if (!id && cfg.kvDtype) {
    id = cfg.kvDtype === 'fp4' ? 'hf_sm100_890' : cfg.kvDtype === 'fp8' ? 'vllm034_sm90_fp8' : 'ascend_a5_packed';
  }
  return regimes.find(r => r.id === id) || regimes[0] || {
    id: 'ascend_a5_packed', label: 'Ascend A5 Packed', blockTokens: 128, poolBytes: 462848, kvBytesPerToken: 3616, unpaddedBytesPerToken: 1038, slots: []
  };
}

function calculateKvLayout(cfg = {}) {
  const reg = resolveKvRegime(cfg);
  const seqLen = Math.max(1, Number(cfg.seqLen || 32768));
  const conc = Math.max(1, Number(cfg.concurrency || 32));
  const hisparseOn = Boolean(cfg.hisparse);
  const hotTokens = Math.min(seqLen, Math.max(512, Number(cfg.hisparseHotTokens || 2048)));
  const blockTokens = reg.blockTokens || 128;
  const blocksPerReq = Math.ceil((hisparseOn ? hotTokens : seqLen) / blockTokens);
  const hostBlocksPerReq = hisparseOn ? Math.max(0, Math.ceil(seqLen / blockTokens) - blocksPerReq) : 0;
  const reqFixed = reg.reqFixedBytes || 0;
  const deviceKvBytes = conc * (blocksPerReq * reg.poolBytes + reqFixed);
  const hostKvBytes = conc * hostBlocksPerReq * reg.unpaddedBytesPerToken * blockTokens;
  const slopeGiBPer1M = (1e6 * reg.kvBytesPerToken) / GiB;
  const unpaddedSlopeGiBPer1M = (1e6 * reg.unpaddedBytesPerToken) / GiB;
  return {
    regime: reg, blockTokens, poolBytes: reg.poolBytes, kvBytesPerToken: reg.kvBytesPerToken,
    unpaddedBytesPerToken: reg.unpaddedBytesPerToken, reqFixedBytes: reqFixed,
    blocksPerReq, totalDeviceBlocks: conc * blocksPerReq, deviceKvBytes, hostKvBytes,
    slopeGiBPer1M, unpaddedSlopeGiBPer1M, paddingRatio: reg.kvBytesPerToken / Math.max(1, reg.unpaddedBytesPerToken)
  };
}
function calculateRankMemory(cfg) {
  const errors = [];
  const pcp = cfg.pcp ?? 1;
  for (const [v, label] of [[cfg.dp, 'DP'], [cfg.tp, 'TP'], [pcp, 'PCP'], [cfg.ep, 'EP']]) {
    if (!Number.isSafeInteger(v) || v < 1 || v > 4096) errors.push(label + ' 需为 [1, 4096] 正整数。');
  }
  if (!Number.isFinite(cfg.totalGiB) || cfg.totalGiB <= 0) errors.push('单卡可用显存需大于 0 GiB。');
  if (!Number.isFinite(cfg.util) || cfg.util <= 0 || cfg.util > 100) errors.push('显存利用率需在 (0, 100]%。');
  if (!Number.isFinite(cfg.reserveGiB) || cfg.reserveGiB < 0) errors.push('运行时预留显存不能为负。');
  const m = specData.model;
  const world = cfg.dp * cfg.tp * pcp;
  const engramMode = cfg.engramMode || 'shm_offload';
  if (!errors.length) {
    if (m.numAttentionHeads % cfg.tp !== 0) errors.push('TP 必须整除查询头数 64。');
    if ((m.oGroups || 8) % cfg.tp !== 0) errors.push('wo_a 按 o_groups=8 分组，标准 Attention TP 仅支持 {1, 2, 4, 8}。');
    if (cfg.ep !== 1 && cfg.ep !== world) errors.push('EP 需为 1 或总并行度 DP×TP×PCP (' + world + ')。');
    if (engramMode === 'hbm_sharded' && (m.engramTotalHeads || 24) % world !== 0) {
      errors.push('Engram 共 24 个哈希头，无法被 ' + world + ' 卡整除；请改用 /dev/shm 共享内存或 BM GVA。');
    }
  }
  if (errors.length) return { valid: false, errors };

  const qProf = (specData.quantProfiles && specData.quantProfiles[cfg.quant || 'mxfp']) || { routedMult: 1, linearMult: 1 };
  const epOn = cfg.ep > 1;
  const eplb = Math.max(0, Math.floor(cfg.eplbRedundant || 0));
  const localRouted = epOn ? Math.ceil(m.routedExperts / cfg.ep) + eplb : m.routedExperts;
  const localDspark = epOn ? Math.ceil((m.dsparkRoutedExperts || 128) / cfg.ep) : (m.dsparkRoutedExperts || 128);
  const expertTP = epOn ? 1 : cfg.tp;
  const sp = Boolean(cfg.sp);
  const incDspark = cfg.includeDSpark !== false;
  const incVision = Boolean(cfg.includeVision);

  let weightBytes = 0;
  let hostEngramBytes = 0;
  const breakdown = specData.weightComponents.map(c => {
    if (c.scope === 'dspark' && !incDspark) return { id: c.id, title: c.title, dtype: c.dtype, bytes: 0, hostBytes: 0 };
    if (c.scope === 'vision' && !incVision) return { id: c.id, title: c.title, dtype: c.dtype, bytes: 0, hostBytes: 0 };
    if (c.scope === 'engram_table') {
      if (engramMode === 'shm_offload') { hostEngramBytes += c.rep; return { id: c.id, title: c.title, dtype: c.dtype + ' (Host /dev/shm)', bytes: 0, hostBytes: c.rep }; }
      if (engramMode === 'bm_gva') { hostEngramBytes += 208 * GiB; return { id: c.id, title: c.title, dtype: c.dtype + ' (BM GVA 208GiB)', bytes: 0, hostBytes: 208 * GiB }; }
      const eb = engramMode === 'hbm_sharded' ? c.rep / world : c.rep;
      weightBytes += eb;
      return { id: c.id, title: c.title, dtype: c.dtype, bytes: eb, hostBytes: 0 };
    }
    const linM = (c.id === 'attn_csa2' || c.id === 'shared_experts' || c.id === 'dspark_mtp') ? qProf.linearMult : 1;
    const rtM = qProf.routedMult;
    const baseLinear = (c.rep + c.tp / cfg.tp + c.mlp / (sp ? 1 : cfg.tp)) * linM;
    const baseRouted = localRouted * ((c.expertSplit || 0) * rtM / expertTP + (c.expertRep || 0));
    const baseDspExp = localDspark * ((c.dsparkExpertSplit || 0) * rtM / expertTP);
    const bytes = baseLinear + baseRouted + baseDspExp + (cfg.casts ? (c.fp32Extra || 0) : 0);
    weightBytes += bytes;
    return { id: c.id, title: c.title, dtype: c.dtype, bytes, hostBytes: 0 };
  });

  const kv = calculateKvLayout(cfg);
  const limitBytes = cfg.totalGiB * GiB * (cfg.util / 100);
  const reserveBytes = cfg.reserveGiB * GiB;
  const rawKvBudget = limitBytes - weightBytes - reserveBytes;
  const kvBudget = Math.max(0, rawKvBudget);
  const blocks = Math.floor(kvBudget / kv.poolBytes);
  return {
    valid: true, world, pcp, localRouted, localDspark, weightBytes, hostEngramBytes,
    limitBytes, reserveBytes, rawKvBudget, kvBudget, blocks,
    allocKvBytes: blocks * kv.poolBytes, poolBytes: kv.poolBytes,
    blockTokens: kv.blockTokens, kvBytesPerToken: kv.kvBytesPerToken, kvRegime: kv.regime, breakdown
  };
}
function forwardCost(cfg, stage, batch, q, prefix, phase) {
  const hw = specData.devices.find(d => d.id === stage.hw) || specData.devices[0];
  const m = specData.model;
  const ideal = cfg.fidelity === 'ideal';
  const ce = ideal ? 1 : hw.computeEfficiency;
  const bw = hw.memoryBandwidth * (ideal ? 1 : hw.memoryEfficiency);
  const mmaL = ideal ? 0 : hw.mmaLaunch;
  const gpL = ideal ? 0 : hw.gpLaunch;
  const commL = ideal ? 0 : hw.commLatency;
  const pcp = stage.pcp ?? 1;
  const apc = phase === 'prefill' ? Math.min(1, Math.max(0, Number(cfg.apcRate || 0))) : 0;
  const sEff = phase === 'prefill' ? Math.max(1, Math.round(q * (1 - apc))) : q;
  const TEnc = (batch * sEff) / pcp;
  const TDec = (phase === 'prefill' && cfg.cedReplay !== false) ? (batch * Math.min(sEff, m.slidingWindow)) / pcp : TEnc;
  const TAvg = 0.5 * (TEnc + TDec);
  const occ = ideal ? 1 : Math.min(1, Math.max(0.14, TAvg / 128));
  const qProf = (specData.quantProfiles && specData.quantProfiles[cfg.quant || 'mxfp']) || { routedMult: 1, linearMult: 1 };
  const kvReg = resolveKvRegime(cfg);

  // 1. CSA2 Projections (_multistream_qkv + Group-LoRA wo_a/wo_b)
  const qkvWPerLayer = (1280 * 5120 + (32768 * 1280) / stage.tp + 576 * 5120 + (8 * 128 * 4096 + 5120 * 1024) / stage.tp) * qProf.linearMult;
  const projFlops = 2 * (20 * TEnc + 20 * TDec) * qkvWPerLayer;
  const projBytes = 40 * qkvWPerLayer + (20 * TEnc + 20 * TDec) * m.hiddenSize * 4;
  const projSec = Math.max(projFlops / (hw.fp8 * ce * occ), projBytes / bw) + 40 * 2 * mmaL;

  // 2. KV Compressor (4L) + Hierarchical Sparse Indexer (4 Full QLI + 4 Bounded-16K QSLI)
  const ctx = (phase === 'prefill' ? Math.round(q * apc) + sEff : prefix + q);
  const qliSlots = 3 * (ctx / 2) + ctx;
  const qsliSlots = 4 * Math.min(ctx, m.candidateTopkBlocks * m.candidateBlockSize);
  const idxFlops = 2 * (3 * TEnc * (ctx / 2) + TDec * ctx + 4 * TDec * Math.min(ctx, 16384)) * (m.indexHeads * m.indexHeadDim);
  const idxBytes = batch * (qliSlots + qsliSlots) * 68 * (kvReg.unpaddedBytesPerToken / 1038) + 8 * 6e6;
  const idxSec = Math.max(idxFlops / ((hw.fp4 || hw.fp8) * ce * occ), idxBytes / bw) + 12 * gpL;

  // 3. SWA-128 (40L) + Sparse Long MLA (18 C2 + 20 C1, Top-512)
  const swaCtx = Math.min(ctx, m.slidingWindow);
  const c2Top = Math.min(Math.ceil(ctx / 2), m.indexTopk), c1Top = Math.min(ctx, m.indexTopk);
  const headsLocal = m.numAttentionHeads / stage.tp;
  const attnFlops = 4 * headsLocal * 544 * ((20 * TEnc + 20 * TDec) * swaCtx + 18 * TEnc * c2Top + 20 * TDec * c1Top);
  const rowBytes = (kvReg.unpaddedBytesPerToken / 890) * 288;
  const attnBytes = batch * ((18 * c2Top + 20 * c1Top) * rowBytes + 40 * swaCtx * 544) + 40 * TAvg * m.hiddenSize * 2;
  const attnSec = Math.max(attnFlops / (hw.bf16 * ce * occ), attnBytes / bw) + 40 * 2 * mmaL;

  // 4. Routed (384E MXFP4/W4A8) + Shared (1E MXFP8) Multi-Stream with Cube & HBM Floor
  const E = m.routedExperts, K = m.expertsPerToken;
  const globalTokEnc = TEnc * stage.dp, globalTokDec = TDec * stage.dp;
  const actEnc = -Math.expm1(globalTokEnc * Math.log1p(-K / E)), actDec = -Math.expm1(globalTokDec * Math.log1p(-K / E));
  const localE = stage.ep > 1 ? Math.ceil(E / stage.ep) : E;
  const expTP = stage.ep > 1 ? 1 : stage.tp;
  const wPerExp = (3 * m.hiddenSize * m.moeIntermediateSize * 0.53125 * qProf.routedMult) / expTP;
  const tokPerExpAvg = 0.5 * (globalTokEnc + globalTokDec) * (K / E);
  const expOcc = ideal ? 1 : Math.min(1, Math.max(0.12, (tokPerExpAvg / Math.max(0.5 * (actEnc + actDec), 1e-9)) / 96));
  const rtFlops = localE * 2 * (20 * globalTokEnc + 20 * globalTokDec) * (K / E) * (3 * m.hiddenSize * m.moeIntermediateSize / expTP);
  const rtBytes = localE * (20 * actEnc + 20 * actDec) * wPerExp + (20 * TEnc + 20 * TDec) * K * m.hiddenSize * 3;
  const expPeak = qProf.routedMult > 1.5 ? hw.fp8 : (hw.fp4 || hw.fp8);
  const routedSec = Math.max(rtFlops / (expPeak * ce * expOcc), rtBytes / bw);
  const shW = (3 * m.hiddenSize * m.moeIntermediateSize * qProf.linearMult) / (cfg.sp ? 1 : stage.tp);
  const shFlops = 2 * (20 * TEnc + 20 * TDec) * shW;
  const shBytes = 40 * shW + (20 * TEnc + 20 * TDec) * m.hiddenSize * 4;
  const sharedSec = Math.max(shFlops / (hw.fp8 * ce * occ), shBytes / bw);
  const totalCubeFloor = rtFlops / (expPeak * ce * expOcc) + shFlops / (hw.fp8 * ce * occ);
  const totalHbmFloor = (rtBytes + shBytes) / bw;
  const expertSec = Math.max(routedSec, sharedSec, totalCubeFloor, totalHbmFloor) + 40 * 2 * mmaL;

  // 5. Delayed mHC (40L FP32) + Engram UVA/BM-GVA (L1, L14) + Optional DSpark (mtp.0..2)
  const mhcSec = Math.max((40 * 2 * TAvg * 20480 * 24) / (hw.fp32 * ce), (40 * TAvg * 20480 * 4) / bw) + 40 * gpL;
  const engBw = ideal ? hw.innerBandwidth : Math.min(hw.innerBandwidth, 64e9);
  const engSec = (2 * TEnc * 24 * 264) / engBw + Math.max((2 * 2 * TEnc * 6144 * 25600) / (hw.fp8 * ce * occ), (2 * 157e6) / bw) + 4 * gpL;
  let dsparkSec = 0;
  if (phase === 'decode' && cfg.decodeMode === 'mtp' && q > 1) {
    const TDsp = batch * m.dsparkBlockSize;
    const dspW = 3 * (Math.ceil(128 / Math.max(1, stage.ep)) * 18.8e6 * qProf.routedMult + 49e6);
    dsparkSec = Math.max((3 * 2 * TDsp * 5120 * 9216) / (hw.fp8 * ce * occ), dspW / bw) + 5 * Math.max((2 * batch * 256 * m.vocabSize) / (hw.bf16 * ce), (66e6 / stage.tp) / bw) + 8 * mmaL;
  }

  // 6. TP AllReduce + EP MC2 Dispatch/Combine with Physically Clamped Overlap
  const ranksPerNode = hw.ranksPerNode || 8;
  const epBw = stage.ep > ranksPerNode ? hw.outerBandwidth : hw.innerBandwidth;
  const tpSec = stage.tp > 1 ? 40 * 2 * (((stage.tp - 1) / stage.tp) * (TAvg * m.hiddenSize * 2) / hw.innerBandwidth + commL) : 0;
  const epSec = stage.ep > 1 ? 2 * ((20 * TEnc + 20 * TDec) * K * m.hiddenSize * 1.5 * ((stage.ep - 1) / stage.ep) / epBw + 40 * commL) : 0;
  const commRaw = tpSec + epSec;
  const compCore = projSec + idxSec + attnSec + expertSec + mhcSec + engSec + dsparkSec;
  const alpha = ideal ? 0.45 : 0.35;
  const totalSec = Math.max(compCore, commRaw) + (1 - alpha) * Math.min(compCore, commRaw);
  const effComm = Math.max(0, totalSec - compCore);
  const workspace = Math.ceil(Math.max(TEnc, batch * q) * m.hiddenSize * 24 + batch * Math.ceil(m.vocabSize / stage.tp) * 4);

  return {
    seconds: totalSec, workspace,
    times: { projection: projSec, indexer: idxSec, attention: attnSec, expert: expertSec, mhcEngram: mhcSec + engSec, dspark: dsparkSec, communication: effComm }
  };
}
function calculatePDSimulation(cfg) {
  const errors = [];
  if (!Number.isSafeInteger(cfg.input) || cfg.input < 1) errors.push('输入长度 input 需为正整数。');
  if (!Number.isSafeInteger(cfg.output) || cfg.output < 1) errors.push('输出长度 output 需为正整数。');
  if (!Number.isFinite(cfg.ttft) || cfg.ttft <= 0) errors.push('TTFT 上限需大于 0 秒。');
  if (!Number.isFinite(cfg.tpot) || cfg.tpot <= 0) errors.push('TPOT 上限需大于 0 秒。');
  if (!Number.isFinite(cfg.acceptRatio) || cfg.acceptRatio < 1 || cfg.acceptRatio > 8) errors.push('平均接受步长需在 [1, 8]。');
  if (errors.length) return { valid: false, errors };

  const statMode = cfg.statMode === 'worst' ? 'worst' : 'mean';

  function scanStage(phase) {
    const st = cfg[phase];
    const hw = specData.devices.find(d => d.id === st.hw) || specData.devices[0];
    const pcp = st.pcp ?? 1;
    const world = st.nodes * hw.ranksPerNode;
    const dp = world / (st.tp * pcp);
    if (!Number.isSafeInteger(dp) || dp < 1) {
      return { valid: false, errors: [(phase === 'p' ? 'Prefill' : 'Decode') + ' 总卡数 (' + world + ') 必须被 TP×PCP 整除。'] };
    }
    const mem = calculateRankMemory({
      dp, tp: st.tp, pcp, ep: st.ep, totalGiB: hw.usableGiB || hw.memoryGiB,
      util: cfg.util, reserveGiB: cfg.reserveGiB, sp: Boolean(st.sp ?? cfg.sp),
      casts: cfg.casts !== false, quant: cfg.quant || 'mxfp',
      kvRegime: cfg.kvRegime, kvDtype: cfg.kvDtype,
      engramMode: cfg.engramMode || 'shm_offload',
      includeDSpark: phase === 'd' ? (cfg.decodeMode === 'mtp') : false,
      includeVision: Boolean(cfg.includeVision),
      eplbRedundant: st.eplbRedundant || 0
    });
    if (!mem.valid) return { valid: false, errors: mem.errors };
    if (phase === 'd' && cfg.output === 1) {
      return { valid: true, notApplicable: true, config: { ...st, dp, pcp, world }, memory: mem, results: [], feasible: [], best: null, firstMemoryRejected: null };
    }

    const results = [];
    let firstMemoryRejected = null;
    const maxB = phase === 'p' ? (cfg.maxP || 16) : (cfg.maxD || 128);
    const sharedRate = phase === 'd' && cfg.dPrefixLayout === 'shared' ? 1 : (phase === 'd' && Number.isFinite(cfg.sharedPrefixRate) ? cfg.sharedPrefixRate : 0);
    const stageCfg = { ...st, dp, pcp };

    for (let b = 1; b <= maxB; b++) {
      const totalSeqTokens = cfg.input + (phase === 'd' ? cfg.output - 1 : 0);
      const sharedBlocks = Math.floor(Math.floor(cfg.input * sharedRate) / mem.blockTokens);
      const perReqBlocks = Math.ceil(totalSeqTokens / mem.blockTokens);
      const totalBlocks = sharedBlocks + b * (perReqBlocks - sharedBlocks);
      const kvBytes = totalBlocks * mem.poolBytes + b * (mem.kvRegime.reqFixedBytes || 0);

      let duration = 0, meanItl = 0, worstItl = 0, itlSeconds = 0, tpotSeconds = 0, workspace = 0, lastTimes = null;
      if (phase === 'p') {
        const f = forwardCost(cfg, stageCfg, b, cfg.input, 0, 'prefill');
        duration = f.seconds; meanItl = f.seconds; worstItl = f.seconds; workspace = f.workspace; lastTimes = f.times;
      } else {
        const decodeTokens = cfg.output - 1;
        const q = cfg.decodeMode === 'mtp' ? Math.min(6, decodeTokens) : 1;
        const r = cfg.decodeMode === 'mtp' ? Math.min(cfg.acceptRatio, decodeTokens) : 1;
        const span = Math.max(0, decodeTokens - q);
        if (cfg.decodeMode !== 'mtp' && decodeTokens <= 64) {
          let sum = 0;
          for (let s = 0; s < decodeTokens; s++) {
            const f = forwardCost(cfg, stageCfg, b, 1, cfg.input + s, 'decode');
            sum += f.seconds;
            if (s === decodeTokens - 1) { worstItl = f.seconds; lastTimes = f.times; }
            workspace = Math.max(workspace, f.workspace);
          }
          meanItl = sum / decodeTokens;
        } else {
          const pts = [0, 0.25, 0.5, 0.75, 1].map(u => cfg.input + u * span);
          const wts = [1 / 12, 4 / 12, 2 / 12, 4 / 12, 1 / 12];
          for (let j = 0; j < 5; j++) {
            const f = forwardCost(cfg, stageCfg, b, q, pts[j], 'decode');
            meanItl += f.seconds * wts[j];
            if (j === 4) { worstItl = f.seconds; lastTimes = f.times; }
            workspace = Math.max(workspace, f.workspace);
          }
        }
        itlSeconds = statMode === 'worst' ? worstItl : meanItl;
        tpotSeconds = itlSeconds / r;
        duration = decodeTokens * tpotSeconds;
      }

      const peakBytes = mem.weightBytes + mem.reserveBytes + kvBytes + workspace;
      const memoryFeasible = peakBytes <= mem.limitBytes;
      const latencyFeasible = phase === 'p' ? duration <= cfg.ttft : tpotSeconds <= cfg.tpot;
      const row = {
        batch: b, qps: (dp * b) / duration, duration, itlSeconds, meanItlSeconds: meanItl, worstItlSeconds: worstItl,
        tpotSeconds, meanTpotSeconds: phase === 'd' ? meanItl / (cfg.decodeMode === 'mtp' ? Math.min(cfg.acceptRatio, cfg.output - 1) : 1) : 0,
        worstTpotSeconds: phase === 'd' ? worstItl / (cfg.decodeMode === 'mtp' ? Math.min(cfg.acceptRatio, cfg.output - 1) : 1) : 0,
        kvBytes, workspace, peakBytes, memoryFeasible, latencyFeasible, feasible: memoryFeasible && latencyFeasible, times: lastTimes
      };
      if (!memoryFeasible) { firstMemoryRejected = row; break; }
      results.push(row);
    }
    const feasible = results.filter(r => r.feasible);
    const best = [...feasible].sort((a, b) => b.qps - a.qps)[0] || null;
    return { valid: true, notApplicable: false, config: { ...st, dp, pcp, world }, memory: mem, results, feasible, best, firstMemoryRejected };
  }

  const p = scanStage('p'), d = scanStage('d');
  if (!p.valid || !d.valid) return { valid: false, errors: [...(p.errors || []), ...(d.errors || [])] };
  return { valid: true, statMode, config: cfg, p, d };
}
/* ======================== Interactive Browser Deck UI ======================== */
if (typeof window !== 'undefined' && typeof document !== 'undefined' && document.querySelectorAll) {
  const PAGES = ['operators', 'cache', 'weights', 'performance', 'curves', 'timeline', 'provenance'];
  function showPage(id, pushHash = true) {
    if (!PAGES.includes(id)) id = 'operators';
    PAGES.forEach(p => { const el = document.getElementById(p + '-page'); if (el) el.hidden = p !== id; });
    document.querySelectorAll('[data-page]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.page === id)));
    if (pushHash && typeof history !== 'undefined') history.replaceState(null, '', '#' + id);
  }
  document.querySelectorAll('[data-page]').forEach(b => b.addEventListener('click', () => showPage(b.dataset.page)));
  window.addEventListener('hashchange', () => showPage(location.hash.slice(1) || 'operators', false));

  // Dialog modals
  const shapeBody = document.getElementById('shape-dialog-body');
  if (shapeBody && operatorsData.shapeSymbols) {
    shapeBody.innerHTML = `<table class="tbl"><thead><tr><th>符号</th><th>DeepSeek-V4.1-Flash 取值</th><th>物理含义与并行/算子约束</th></tr></thead><tbody>` +
      operatorsData.shapeSymbols.map(s => `<tr><td class="mono" style="color:var(--amber)">${esc(s.sym)}</td><td class="mono">${esc(s.val)}</td><td>${esc(s.desc)}</td></tr>`).join('') + `</tbody></table>`;
  }
  const ledgerBody = document.getElementById('ledger-dialog-body');
  if (ledgerBody) {
    const exact1 = calculateRankMemory({ dp: 1, tp: 1, pcp: 1, ep: 1, totalGiB: 600, util: 95, reserveGiB: 1, quant: 'mxfp', engramMode: 'hbm_replicated', includeDSpark: true, includeVision: true, casts: false });
    ledgerBody.innerHTML = `<p style="font-size:12px;color:var(--muted);margin:0 0 8px">对账条件：DP=1, TP=1, EP=1, MXFP 原生权重 + Engram 表驻留 + DSpark + Vision，无运行时 FP32 额外升精度 → 合计 <b class="mono" style="color:var(--green)">${fmtInt(exact1.weightBytes)} B</b> (与 index.json metadata.total_size 精确相等)。<a href="assets/checkpoint_reconciliation.csv" download style="color:var(--cyan);margin-left:10px">下载 114 模式完整 CSV</a></p>` +
      `<table class="tbl"><thead><tr><th>权重分族</th><th>精度格式</th><th class="num">参数量 (B)</th><th class="num">张量数</th><th class="num">精确字节 (Bytes)</th><th class="num">二进制容量</th></tr></thead><tbody>` +
      specData.weightComponents.map((c, i) => `<tr><td>${esc(c.title)}</td><td class="mono">${esc(c.dtype)}</td><td class="num">${(c.params / 1e9).toFixed(3)}B</td><td class="num">${fmtInt(c.tensors)}</td><td class="num">${fmtInt(exact1.breakdown[i].bytes)}</td><td class="num">${fmtGiB(exact1.breakdown[i].bytes)}</td></tr>`).join('') + `</tbody></table>`;
  }
  document.getElementById('btn-open-shapes')?.addEventListener('click', () => document.getElementById('shape-dialog')?.showModal());
  document.getElementById('btn-open-ledger')?.addEventListener('click', () => document.getElementById('ledger-dialog')?.showModal());
  document.querySelectorAll('[data-close-dialog]').forEach(b => b.addEventListener('click', () => document.getElementById(b.dataset.closeDialog)?.close()));

  // ---------------- Tab 1: Operator Block Diagram ----------------
  const opState = { viewId: 'ced_macro', phase: 'prefill', stack: 'ascend', selId: 'ced_cut' };
  const factsEl = document.getElementById('op-facts-ribbon');
  if (factsEl) {
    factsEl.innerHTML = [
      ['主干参数 / 激活参数', '551.88B · P≈7.86B / D≈16.15B', 'CED L20 截断使长上下文 Prefill 仅跑 128 尾词'],
      ['Engram 静态哈希记忆', '196.61B (202.76 GB MXFP8)', 'L1+L14 共 7.68 亿行 · 24 素数头 · /dev/shm 或 BM GVA'],
      ['CSA2 混合稀疏注意力', '64Q(512) · o_groups=8 · Top-512', 'L2/8/14 C2(r=2) + L20 C1(r=1) + L20→16K 候选块 QSLI'],
      ['DSpark 块并行投机 + 视觉', '14.23B (mtp.0..2) + 0.49B ViT', '单趟并行预测 5 词 + Markov 低秩串行采样头 (q≤6)']
    ].map(([l, v, h]) => `<div class="fact-box"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div><div class="hint">${esc(h)}</div></div>`).join('');
  }

  function renderOperators() {
    const views = operatorsData.views || [];
    const view = views.find(v => v.id === opState.viewId) || views[0];
    if (!view) return;
    if (!view.nodes.some(n => n.id === opState.selId)) opState.selId = view.nodes[0]?.id;
    document.getElementById('op-view-subtitle').textContent = view.subtitle + ' · 点击任意算子框高亮上下游并查看公式与源码行号';
    document.getElementById('op-view-tabs').innerHTML = views.map(v => `<button type="button" class="pill-btn ${v.id === view.id ? 'active' : ''}" data-op-view="${v.id}">${esc(v.label)}</button>`).join('');
    document.getElementById('op-phase-tabs').innerHTML = [['prefill', 'Prefill (CED 8B)'], ['decode', 'Decode + DSpark (16B)']].map(([k, l]) => `<button type="button" class="pill-btn ${opState.phase === k ? 'active' : ''}" data-op-phase="${k}">${l}</button>`).join('');
    document.getElementById('op-stack-tabs').innerHTML = [['ascend', 'vLLM-Ascend main'], ['vllm034', 'vLLM v0.34.0']].map(([k, l]) => `<button type="button" class="pill-btn ${opState.stack === k ? 'active' : ''}" data-op-stack="${k}">${l}</button>`).join('');

    const byId = Object.fromEntries(view.nodes.map(n => [n.id, n]));
    const activeSet = new Set([opState.selId]);
    view.edges.forEach(e => { if (e.from === opState.selId || e.to === opState.selId) { activeSet.add(e.from); activeSet.add(e.to); } });

    const edgeSvg = view.edges.map(e => {
      const a = byId[e.from], b = byId[e.to];
      if (!a || !b) return '';
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y + b.h / 2, mx = (x1 + x2) / 2;
      const d = `M${x1},${y1} L${mx},${y1} L${mx},${y2} L${x2},${y2}`;
      const hi = e.from === opState.selId || e.to === opState.selId;
      return `<g class="op-edge ${hi ? '' : 'dim'}"><path d="${d}" fill="none" stroke="#07111b" stroke-width="6"/><path d="${d}" fill="none" stroke="${hi ? '#36d8d2' : '#4a6b82'}" stroke-width="${hi ? 2.4 : 1.6}"/><text x="${mx}" y="${Math.min(y1, y2) - 6}" text-anchor="middle" fill="#9fc0d6" font-size="10.5" font-family="Consolas,monospace">${esc(e.label)}</text></g>`;
    }).join('');

    const nodeSvg = view.nodes.map(n => {
      const share = opState.phase === 'prefill' ? n.sharePrefill : n.shareDecode;
      const impl = opState.stack === 'ascend' ? n.ascendImpl : n.vllm034Impl;
      const cls = `op-node ${n.id === opState.selId ? 'sel' : ''} ${activeSet.has(n.id) ? '' : 'dim'}`;
      return `<g class="${cls}" data-node-id="${n.id}"><rect class="node-box" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="9" fill="#0d1e2d" stroke="${n.color}" stroke-width="1.8"/><rect x="${n.x + n.w - 64}" y="${n.y + 7}" width="56" height="18" rx="9" fill="#132b3f" stroke="${n.color}" stroke-width="1"/><text x="${n.x + n.w - 36}" y="${n.y + 20}" text-anchor="middle" fill="${n.color}" font-size="10.5" font-family="Consolas,monospace" font-weight="700">${esc(share)}</text><text x="${n.x + 10}" y="${n.y + 23}" fill="#edf6fb" font-size="12.5" font-weight="700">${esc(n.title.slice(0, 22))}</text><text x="${n.x + 10}" y="${n.y + 42}" fill="#9ab6c8" font-size="10.8">${esc(n.sub.slice(0, 30))}</text><text x="${n.x + 10}" y="${n.y + 62}" fill="#36d8d2" font-size="10.3" font-family="Consolas,monospace">${esc(n.shapeOut.slice(0, 31))}</text><text x="${n.x + 10}" y="${n.y + 82}" fill="#ffc066" font-size="10.2" font-family="Consolas,monospace">${esc(impl.slice(0, 32))}</text></g>`;
    }).join('');

    const svgEl = document.getElementById('op-flow-svg');
    svgEl.setAttribute('viewBox', '40 180 1500 245');
    svgEl.innerHTML = edgeSvg + nodeSvg;

    const sel = byId[opState.selId] || view.nodes[0];
    document.getElementById('op-detail-drawer').innerHTML = `
      <div><h4>输入张量 (Inputs)</h4><p class="mono">${esc(sel.shapeIn)}</p><p style="color:var(--muted);margin-top:4px">占比 (${opState.phase === 'prefill' ? 'Prefill' : 'Decode'}): <b style="color:var(--amber)">${esc(opState.phase === 'prefill' ? sel.sharePrefill : sel.shareDecode)}</b></p></div>
      <div><h4>输出张量 (Outputs)</h4><p class="mono" style="color:var(--cyan)">${esc(sel.shapeOut)}</p><p style="color:var(--muted);margin-top:4px">算子栈: <b>${esc(opState.stack === 'ascend' ? sel.ascendImpl : sel.vllm034Impl)}</b></p></div>
      <div><h4>权重矩阵与分片</h4><p class="mono">${esc(sel.weights)}</p></div>
      <div><h4>核心公式与源码锚点</h4><p class="mono" style="color:var(--amber)">${esc(sel.formula)}</p><p class="mono" style="color:var(--green);margin-top:4px">${esc(sel.sourceRef)}</p></div>`;

    document.querySelectorAll('[data-op-view]').forEach(b => b.onclick = () => { opState.viewId = b.dataset.opView; renderOperators(); });
    document.querySelectorAll('[data-op-phase]').forEach(b => b.onclick = () => { opState.phase = b.dataset.opPhase; renderOperators(); });
    document.querySelectorAll('[data-op-stack]').forEach(b => b.onclick = () => { opState.stack = b.dataset.opStack; renderOperators(); });
    document.querySelectorAll('[data-node-id]').forEach(g => g.onclick = () => { opState.selId = g.dataset.nodeId; renderOperators(); });
  }
  renderOperators();
  // ---------------- Tab 2: Physical KV Cache & HiSparse Inspector ----------------
  const kvState = { kvRegime: 'ascend_a5_packed', seqLen: 65536, concurrency: 32, hisparse: false, hisparseHotTokens: 2048 };
  function renderCachePage() {
    const root = document.getElementById('cache-root');
    if (!root) return;
    const res = calculateKvLayout(kvState);
    const maxSlot = Math.max(1, ...res.regime.slots.map(s => s.allocBytes));
    const slotSvg = res.regime.slots.map((s, i) => {
      const y = 18 + i * 54;
      const wAlloc = Math.round((s.allocBytes / maxSlot) * 580);
      const wRaw = Math.round((s.rawBytes / maxSlot) * 580);
      const wSwa = Math.round((s.swaBytes / maxSlot) * 580);
      return `<g><text x="12" y="${y + 18}" fill="#edf6fb" font-size="12" font-weight="700">Slot ${s.slot} · ${esc(s.owner)}</text><text x="860" y="${y + 18}" text-anchor="end" fill="#ffc066" font-size="11.5" font-family="Consolas,monospace">${fmtInt(s.allocBytes)} B / blk</text><rect x="12" y="${y + 24}" width="${wAlloc}" height="16" rx="4" fill="#183247" stroke="#3b6584"/><rect x="12" y="${y + 24}" width="${wSwa}" height="16" rx="4" fill="rgba(88,170,255,.32)"/><rect x="12" y="${y + 24}" width="${wRaw}" height="16" rx="4" fill="#36d8d2"/></g>`;
    }).join('');

    root.innerHTML = `
      <div class="fo-head">
        <div>
          <h1 class="fo-title">物理 KV / State Cache 槽位对齐与 HiSparse 主机分级卸载</h1>
          <p class="fo-sub">对比 HF/SM100 理论斜率 (890 B/tok) 与 vLLM-Ascend A5/A3 统一页池物理对齐开销 · <a href="assets/kv_cache_regimes.csv" download style="color:var(--cyan)">下载 KV 台账 CSV</a></p>
        </div>
        <span class="badge audited">Code Audited · cache_config.py &amp; test_deepseek_v41_cache.py</span>
      </div>
      <div class="ctrl-grid">
        <label class="ctrl">物理分配器模式<select id="kv-regime-sel">${specData.kvRegimes.map(r => `<option value="${r.id}" ${r.id === kvState.kvRegime ? 'selected' : ''}>${esc(r.label)}</option>`).join('')}</select></label>
        <label class="ctrl">单请求序列长度 S<input type="number" id="kv-seq" min="128" max="1048576" step="1024" value="${kvState.seqLen}"></label>
        <label class="ctrl">单 DP 并发请求数 B<input type="number" id="kv-conc" min="1" max="512" value="${kvState.concurrency}"></label>
        <label class="ctrl">HiSparse 主机分级缓存<select id="kv-hisparse"><option value="0" ${!kvState.hisparse ? 'selected' : ''}>关闭 (全量驻留 HBM)</option><option value="1" ${kvState.hisparse ? 'selected' : ''}>开启 (NPU 热窗口 + Host DRAM)</option></select></label>
        <label class="ctrl">HiSparse NPU 热窗口 Tokens<input type="number" id="kv-hot" min="512" max="32768" step="512" value="${kvState.hisparseHotTokens}" ${!kvState.hisparse ? 'disabled' : ''}></label>
      </div>
      <div class="model-facts">
        <div class="fact-box"><div class="lbl">物理页大小 (block=128)</div><div class="val">${fmtInt(res.poolBytes)} B</div><div class="hint">折合 ${fmtInt(res.kvBytesPerToken)} B/tok (${res.slopeGiBPer1M.toFixed(2)} GiB / 1M tok)</div></div>
        <div class="fact-box"><div class="lbl">未填充有效载荷</div><div class="val">${fmtInt(res.unpaddedBytesPerToken)} B/tok</div><div class="hint">对齐放大倍率 ${res.paddingRatio.toFixed(2)}× (${res.unpaddedSlopeGiBPer1M.toFixed(2)} GiB / 1M)</div></div>
        <div class="fact-box"><div class="lbl">当前 NPU/GPU KV 占用</div><div class="val" style="color:var(--cyan)">${fmtGiB(res.deviceKvBytes)}</div><div class="hint">${fmtInt(res.totalDeviceBlocks)} 物理块 (${res.blocksPerReq} 块/请求)</div></div>
        <div class="fact-box"><div class="lbl">HiSparse Host DRAM 占用</div><div class="val" style="color:var(--violet)">${fmtGiB(res.hostKvBytes)}</div><div class="hint">L2/8/14(r=2) + L20(r=1) 仅 4 个 KV 源层</div></div>
      </div>
      <div class="split-2">
        <div class="card-sub scroll-y">
          <h3 style="margin:0 0 6px;font-size:13.5px;color:var(--cyan)">40+3 层 KV 拓扑与复用规则</h3>
          <p style="font-size:11.5px;color:#c9dfee;line-height:1.5;margin:0 0 8px">${esc(res.regime.note)}</p>
          <table class="tbl"><thead><tr><th>层区间</th><th>压缩率</th><th>物理缓存行为</th></tr></thead><tbody>
            <tr><td class="mono">L0–L1</td><td class="mono">r = 0</td><td>仅 128-token SWA 环，无远距压缩 KV</td></tr>
            <tr><td class="mono">L2, L8, L14</td><td class="mono">r = 2 (C2)</td><td>自有 Compressor + Long KV + QLI Indexer；分别向后共享给 6 层 (L2..7, L8..13, L14..19)</td></tr>
            <tr><td class="mono">L20 (Cut)</td><td class="mono">r = 1 (C1)</td><td>全模型唯一 C1 KV 源层 (供 L20..39 共 20 层复用) + 产出 2048×8 候选块</td></tr>
            <tr><td class="mono">L24,28,32,36</td><td class="mono">Reindex</td><td>无独立 K 缓存；复用 L20 K_idx 在 16,384 候选内重选 Top-512</td></tr>
            <tr><td class="mono">mtp.0..2</td><td class="mono">r = 0</td><td>DSpark 3 层仅保留本地 SWA 槽位</td></tr>
          </tbody></table>
        </div>
        <div class="card-sub" style="display:flex;flex-direction:column;justify-content:space-between">
          <div style="font-size:12.5px;font-weight:700">单物理 Block (128 tokens) 四槽位字节对齐解剖 (青色=LongKV+Idx · 蓝色=SWA · 外框=StateRing 对齐上限)</div>
          <svg viewBox="0 0 880 232" style="width:100%;height:220px">${slotSvg}</svg>
          <div style="font-size:11px;color:var(--muted)">注：vLLM 统一页分配器要求同一 Scheduler KV Group 内各层页字节取 max；Ascend 将 L2/8/14 的 131,072 B CircularBufferSpec 与 SWA 合并进 4 个物理槽位以换取零碎片 O(1) 寻址。</div>
        </div>
      </div>`;

    root.querySelector('#kv-regime-sel').onchange = e => { kvState.kvRegime = e.target.value; renderCachePage(); };
    root.querySelector('#kv-seq').oninput = e => { kvState.seqLen = Number(e.target.value) || 1024; renderCachePage(); };
    root.querySelector('#kv-conc').oninput = e => { kvState.concurrency = Number(e.target.value) || 1; renderCachePage(); };
    root.querySelector('#kv-hisparse').onchange = e => { kvState.hisparse = e.target.value === '1'; renderCachePage(); };
    root.querySelector('#kv-hot').oninput = e => { kvState.hisparseHotTokens = Number(e.target.value) || 2048; renderCachePage(); };
  }
  renderCachePage();
  // ---------------- Tab 3: Per-Rank HBM & Shared Engram Calculator ----------------
  const memState = {
    hw: 'ascend-950dt-96g', dp: 8, tp: 1, pcp: 1, ep: 8, quant: 'mxfp', kvRegime: 'ascend_a5_packed',
    engramMode: 'shm_offload', util: 90, reserveGiB: 5, eplbRedundant: 2, sp: true, casts: true, includeDSpark: true, includeVision: false
  };
  function renderWeightsPage() {
    const root = document.getElementById('weights-root');
    if (!root) return;
    const dev = specData.devices.find(d => d.id === memState.hw) || specData.devices[0];
    const res = calculateRankMemory({ ...memState, totalGiB: dev.usableGiB || dev.memoryGiB });
    const colors = ['#36d8d2', '#58aaff', '#a77bff', '#ffc066', '#62d993', '#ff73aa', '#7be3ff', '#c59bff', '#ff9d5c', '#9be870'];

    const bodyHtml = !res.valid
      ? `<div class="card-sub" style="border-color:var(--bad);color:var(--bad)"><b>并行或容量配置非法：</b><ul>${res.errors.map(e => `<li>${esc(e)}</li>`).join('')}</ul></div>`
      : `<div class="model-facts">
          <div class="fact-box"><div class="lbl">单卡权重显存 (Worst Rank)</div><div class="val">${fmtGiB(res.weightBytes)}</div><div class="hint">本地路由专家 ${res.localRouted} 个/层 · DSpark ${res.localDspark} 个/层</div></div>
          <div class="fact-box"><div class="lbl">可分配 KV 物理预算</div><div class="val" style="color:var(--cyan)">${fmtGiB(res.kvBudget)}</div><div class="hint">可用上限 ${fmtGiB(res.limitBytes)} − 权重 − 预留 ${fmtGiB(res.reserveBytes)}</div></div>
          <div class="fact-box"><div class="lbl">单 DP 可分配物理块 / 容量</div><div class="val" style="color:var(--green)">${fmtInt(res.blocks)} blks</div><div class="hint">约 ${fmtInt(res.blocks * res.blockTokens)} tokens (32K 并发 ≈ ${Math.floor((res.blocks * res.blockTokens) / 32768)})</div></div>
          <div class="fact-box"><div class="lbl">Host 共享 Engram 内存</div><div class="val" style="color:var(--violet)">${fmtGiB(res.hostEngramBytes)}</div><div class="hint">${memState.engramMode === 'bm_gva' ? 'A3 超节点 BM GVA 池化' : memState.engramMode === 'shm_offload' ? '单机 /dev/shm 多卡零拷贝共享' : 'HBM 常驻模式'}</div></div>
        </div>
        <div class="bar-track" style="height:14px">${res.breakdown.map((b, i) => b.bytes > 0 ? `<div title="${esc(b.title)}: ${fmtGiB(b.bytes)}" style="width:${(b.bytes / Math.max(res.limitBytes, res.weightBytes)) * 100}%;background:${colors[i % colors.length]}"></div>` : '').join('')}<div title="KV Pool" style="width:${(res.allocKvBytes / Math.max(res.limitBytes, res.weightBytes)) * 100}%;background:#265b42"></div></div>
        <div class="split-2">
          <div class="card-sub scroll-y">
            <h3 style="margin:0 0 6px;font-size:13px;color:var(--cyan)">并行度约束与架构守卫</h3>
            <ul style="margin:0;padding-left:18px;font-size:11.5px;line-height:1.55;color:#cfe3f2">
              <li><b>o_groups = 8 限制</b>：<code>attn.wo_a</code> 形状为 <code>[8, 128, 4096]</code>，标准 Attention TP 仅允许 <code>{1, 2, 4, 8}</code>；16 卡 A3 节点需采用 <code>DP4×TP4</code>、<code>DP8×TP2</code> 或 <code>DP16×TP1 + EP16</code>。</li>
              <li><b>24 头 Engram 整除性</b>：3 个 N-gram 阶 × 8 头 = 24 列，无法被 16 卡整除；A3/A5 生产默认走 <code>dp_shared_memory (/dev/shm)</code> 或 <code>MemFabric BM GVA</code> (64 卡总 DRAM 从 824 GiB 降至 208 GiB)。</li>
              <li><b>EPLB 冗余专家</b>：950DT 推荐每卡冗余 2 个热专家（8 卡共 +16 专家），单卡专家数由 48 增至 50。</li>
            </ul>
          </div>
          <div class="card-sub scroll-y">
            <table class="tbl"><thead><tr><th>10 大权重分族</th><th>精度</th><th class="num">单卡 HBM</th><th class="num">Host DRAM</th><th class="num">精确字节</th></tr></thead><tbody>
              ${res.breakdown.map((b, i) => `<tr><td><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colors[i % colors.length]};margin-right:6px"></span>${esc(b.title)}</td><td class="mono">${esc(b.dtype)}</td><td class="num">${fmtGiB(b.bytes)}</td><td class="num">${b.hostBytes ? fmtGiB(b.hostBytes) : '—'}</td><td class="num">${fmtInt(Math.round(b.bytes))}</td></tr>`).join('')}
            </tbody></table>
          </div>
        </div>`;

    root.innerHTML = `
      <div class="fo-head">
        <div><h1 class="fo-title">每 Rank 显存与共享内存精确计算器 (DP × TP × PCP × EP)</h1><p class="fo-sub">基于 48 个 safetensors 分片精确字节建模，自动校验 o_groups=8 与 24-head Engram 拓扑合法性</p></div>
        <span class="badge exact">Checkpoint Exact + EPLB / Shared Engram</span>
      </div>
      <div class="ctrl-grid">
        <label class="ctrl">硬件 SKU<select id="m-hw">${specData.devices.map(d => `<option value="${d.id}" ${d.id === memState.hw ? 'selected' : ''}>${esc(d.label)}</option>`).join('')}</select></label>
        <label class="ctrl">量化方案<select id="m-quant">${Object.entries(specData.quantProfiles).map(([k, v]) => `<option value="${k}" ${k === memState.quant ? 'selected' : ''}>${esc(v.label)}</option>`).join('')}</select></label>
        <label class="ctrl">KV 缓存布局<select id="m-kv">${specData.kvRegimes.map(r => `<option value="${r.id}" ${r.id === memState.kvRegime ? 'selected' : ''}>${esc(r.label)}</option>`).join('')}</select></label>
        <label class="ctrl">Engram 放置<select id="m-eng"><option value="shm_offload" ${memState.engramMode === 'shm_offload' ? 'selected' : ''}>Host /dev/shm 零拷贝</option><option value="bm_gva" ${memState.engramMode === 'bm_gva' ? 'selected' : ''}>A3 BM GVA 池化 (208GiB)</option><option value="hbm_sharded" ${memState.engramMode === 'hbm_sharded' ? 'selected' : ''}>HBM 按卡切分 (需整除24)</option><option value="hbm_replicated" ${memState.engramMode === 'hbm_replicated' ? 'selected' : ''}>HBM 全量常驻 (对账模式)</option></select></label>
        <label class="ctrl">DP<input type="number" id="m-dp" min="1" max="256" value="${memState.dp}"></label>
        <label class="ctrl">TP<input type="number" id="m-tp" min="1" max="16" value="${memState.tp}"></label>
        <label class="ctrl">PCP<input type="number" id="m-pcp" min="1" max="16" value="${memState.pcp}"></label>
        <label class="ctrl">EP<input type="number" id="m-ep" min="1" max="512" value="${memState.ep}"></label>
        <label class="ctrl">EPLB 冗余专家/卡<input type="number" id="m-eplb" min="0" max="32" value="${memState.eplbRedundant}"></label>
        <label class="ctrl">利用率 (%)<input type="number" id="m-util" min="50" max="98" value="${memState.util}"></label>
        <label class="ctrl">运行预留 (GiB)<input type="number" id="m-resv" min="0" max="32" step="0.5" value="${memState.reserveGiB}"></label>
        <label class="ctrl">附加模块<select id="m-mod"><option value="dsp" ${memState.includeDSpark && !memState.includeVision ? 'selected' : ''}>含 DSpark (纯文本)</option><option value="both" ${memState.includeDSpark && memState.includeVision ? 'selected' : ''}>含 DSpark + Vision</option><option value="none" ${!memState.includeDSpark && !memState.includeVision ? 'selected' : ''}>仅 40L 主干</option></select></label>
      </div>` + bodyHtml;

    root.querySelector('#m-hw').onchange = e => { memState.hw = e.target.value; renderWeightsPage(); };
    root.querySelector('#m-quant').onchange = e => { memState.quant = e.target.value; renderWeightsPage(); };
    root.querySelector('#m-kv').onchange = e => { memState.kvRegime = e.target.value; renderWeightsPage(); };
    root.querySelector('#m-eng').onchange = e => { memState.engramMode = e.target.value; renderWeightsPage(); };
    ['dp', 'tp', 'pcp', 'ep'].forEach(k => root.querySelector('#m-' + k).oninput = e => { memState[k] = Number(e.target.value); renderWeightsPage(); });
    root.querySelector('#m-eplb').oninput = e => { memState.eplbRedundant = Number(e.target.value); renderWeightsPage(); };
    root.querySelector('#m-util').oninput = e => { memState.util = Number(e.target.value); renderWeightsPage(); };
    root.querySelector('#m-resv').oninput = e => { memState.reserveGiB = Number(e.target.value); renderWeightsPage(); };
    root.querySelector('#m-mod').onchange = e => {
      const v = e.target.value;
      memState.includeDSpark = v !== 'none'; memState.includeVision = v === 'both';
      renderWeightsPage();
    };
  }
  renderWeightsPage();
  // ---------------- Tab 4: Disaggregated Pure-P / Pure-D Simulator ----------------
  const pdState = {
    preset: 'a5_1p1d', input: 16384, output: 1024, ttft: 5.0, tpot: 0.035, acceptRatio: 3.8,
    fidelity: 'analytic', statMode: 'mean', decodeMode: 'mtp', cedReplay: true, apcRate: 0,
    dPrefixLayout: 'independent', quant: 'mxfp', kvRegime: 'ascend_a5_packed', util: 90, reserveGiB: 5,
    maxP: 16, maxD: 96, zoomD: 96,
    p: { hw: 'ascend-950dt-96g', nodes: 1, tp: 1, pcp: 1, ep: 8, eplbRedundant: 2 },
    d: { hw: 'ascend-950dt-96g', nodes: 1, tp: 1, pcp: 1, ep: 8, eplbRedundant: 2 }
  };

  function applyPdPreset(id) {
    const pr = (specData.presets || []).find(x => x.id === id);
    if (!pr) return;
    pdState.preset = id; pdState.quant = pr.quant; pdState.kvRegime = pr.kvRegime;
    pdState.cedReplay = pr.cedReplay; pdState.decodeMode = pr.decodeMode; pdState.acceptRatio = pr.acceptRatio;
    pdState.p = { ...pr.p, eplbRedundant: pr.id === 'a5_1p1d' ? 2 : 0 };
    pdState.d = { ...pr.d, eplbRedundant: pr.id === 'a5_1p1d' ? 2 : 0 };
  }

  function renderMiniChart(rows, slaSec, keyLat, title, maxX) {
    const vis = rows.filter(r => r.batch <= maxX);
    if (!vis.length) return `<svg viewBox="0 0 520 180"><text x="260" y="95" text-anchor="middle" fill="#8ea7b9" font-size="12">无显存可行候选点（请减小序列长度或增加节点/EP）</text></svg>`;
    const maxQ = Math.max(0.01, ...vis.map(r => r.qps)) * 1.12;
    const maxL = Math.max(slaSec * 1.25, ...vis.map(r => r[keyLat])) * 1.08;
    const xOf = b => 48 + ((b - 1) / Math.max(1, vis[vis.length - 1].batch - 1)) * 424;
    const yQ = q => 150 - (q / maxQ) * 116;
    const yL = l => 150 - (l / maxL) * 116;
    const qPts = vis.map(r => `${xOf(r.batch).toFixed(1)},${yQ(r.qps).toFixed(1)}`).join(' ');
    const lPts = vis.map(r => `${xOf(r.batch).toFixed(1)},${yL(r[keyLat]).toFixed(1)}`).join(' ');
    const slaY = yL(slaSec).toFixed(1);
    return `<svg viewBox="0 0 520 192" style="width:100%;height:178px">
      <text x="10" y="16" fill="#edf6fb" font-size="11.5" font-weight="700">${esc(title)}</text>
      <line x1="48" y1="148" x2="476" y2="148" stroke="#2a475e"/><line x1="48" y1="28" x2="48" y2="148" stroke="#2a475e"/>
      <line x1="48" y1="${slaY}" x2="476" y2="${slaY}" stroke="#ff8c8c" stroke-dasharray="4 3"/>
      <text x="474" y="${Math.max(26, slaY - 4)}" text-anchor="end" fill="#ff8c8c" font-size="10" font-family="Consolas,monospace">SLA ${(slaSec * 1e3).toFixed(1)}ms</text>
      <polyline fill="none" stroke="#36d8d2" stroke-width="2.2" points="${qPts}"/>
      <polyline fill="none" stroke="#ffc066" stroke-width="1.9" points="${lPts}"/>
      ${vis.filter((_, i) => i % Math.max(1, Math.floor(vis.length / 8)) === 0 || i === vis.length - 1).map(r => `<circle cx="${xOf(r.batch).toFixed(1)}" cy="${yQ(r.qps).toFixed(1)}" r="${r.feasible ? 3.2 : 2.4}" fill="${r.feasible ? '#62d993' : '#ff8c8c'}"/>`).join('')}
      <text x="48" y="164" fill="#8ea7b9" font-size="10">B=1</text><text x="476" y="164" text-anchor="end" fill="#8ea7b9" font-size="10">B=${vis[vis.length - 1].batch}</text>
      <text x="262" y="182" text-anchor="middle" fill="#36d8d2" font-size="10">青线=集群 QPS (Max ${maxQ.toFixed(2)}) · 琥珀线=延迟</text>
    </svg>`;
  }

  function renderPDPage() {
    const root = document.getElementById('performance-root');
    if (!root) return;
    const sim = calculatePDSimulation(pdState);
    let rightHtml = '';
    if (!sim.valid) {
      rightHtml = `<div class="card-sub" style="border-color:var(--bad);color:var(--bad)"><b>仿真配置错误：</b><ul>${sim.errors.map(e => `<li>${esc(e)}</li>`).join('')}</ul></div>`;
    } else {
      const pb = sim.p.best, db = sim.d.best;
      const ratioHint = (pb && db) ? `1P:1D 配比建议 ≈ ${(db.qps / pb.qps).toFixed(2)} P : 1 D` : (sim.d.notApplicable ? 'O=1 仅触发 Prefill 首词产出，Decode 阶段不适用' : '存在阶段未满足 SLA 或显存预算');
      rightHtml = `
        <div class="model-facts">
          <div class="fact-box"><div class="lbl">纯 P 最优吞吐 (DP=${sim.p.config.dp})</div><div class="val">${pb ? pb.qps.toFixed(2) + ' req/s' : '无满足点'}</div><div class="hint">${pb ? `最优 B=${pb.batch}/DP · TTFT ${(pb.duration * 1e3).toFixed(0)}ms` : '超出 TTFT 或 HBM 上限'}</div></div>
          <div class="fact-box"><div class="lbl">纯 D 最优吞吐 (${sim.statMode === 'worst' ? '末端最坏' : '全序列均值'})</div><div class="val" style="color:var(--cyan)">${sim.d.notApplicable ? 'N/A (O=1)' : (db ? db.qps.toFixed(2) + ' req/s' : '无满足点')}</div><div class="hint">${sim.d.notApplicable ? '首词已由 Prefill 生成' : (db ? `最优 B=${db.batch}/DP · TPOT ${fmtMs(db.tpotSeconds)}` : '超出 TPOT 或 HBM 上限')}</div></div>
          <div class="fact-box"><div class="lbl">CED Replay Prefill 加速</div><div class="val" style="color:var(--green)">${pdState.cedReplay ? '开启 (≈8B 激活)' : '关闭 (16B 全跑)'}</div><div class="hint">L20..39 仅重放 min(S,128) 尾词</div></div>
          <div class="fact-box"><div class="lbl">异构池配比与导出</div><div class="val" style="font-size:13.5px;color:var(--amber)">${esc(ratioHint)}</div><div class="hint"><button type="button" class="pill-btn" id="btn-export-pd" style="padding:2px 8px;margin-top:2px">导出 JSON 结果</button></div></div>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <div class="card-sub">${renderMiniChart(sim.p.results, pdState.ttft, 'duration', '纯 Prefill 池：集群 QPS 与 TTFT vs Batch/DP', pdState.maxP)}</div>
          <div class="card-sub">${sim.d.notApplicable ? '<div style="padding:56px 16px;text-align:center;color:var(--muted)">O = 1：仅需 Prefill，Decode 负载为 0</div>' : renderMiniChart(sim.d.results, pdState.tpot, 'tpotSeconds', `纯 Decode 池 (${sim.statMode === 'worst' ? 'Worst' : 'Mean'})：QPS 与 TPOT vs Batch/DP (Zoom≤${pdState.zoomD})`, pdState.zoomD)}</div>
        </div>
        <div class="card-sub scroll-y" style="flex:1">
          <table class="tbl"><thead><tr><th>阶段</th><th class="num">Batch/DP</th><th class="num">集群 QPS</th><th class="num">TTFT / ITL</th><th class="num">TPOT (${sim.statMode})</th><th class="num">KV 占用</th><th class="num">峰值显存</th><th>状态</th></tr></thead><tbody>
            ${sim.p.results.slice(0, 4).map(r => `<tr><td>Prefill</td><td class="num">${r.batch}</td><td class="num">${r.qps.toFixed(2)}</td><td class="num">${fmtMs(r.duration)}</td><td class="num">—</td><td class="num">${fmtGiB(r.kvBytes)}</td><td class="num">${fmtGiB(r.peakBytes)}</td><td>${r.feasible ? '<span class="badge exact">SLA OK</span>' : '<span class="badge bad">超 TTFT</span>'}</td></tr>`).join('')}
            ${sim.d.results.filter((_, i, a) => i < 6 || i === a.length - 1).map(r => `<tr><td>Decode</td><td class="num">${r.batch}</td><td class="num">${r.qps.toFixed(2)}</td><td class="num">${fmtMs(r.itlSeconds)}</td><td class="num">${fmtMs(r.tpotSeconds)}</td><td class="num">${fmtGiB(r.kvBytes)}</td><td class="num">${fmtGiB(r.peakBytes)}</td><td>${r.feasible ? '<span class="badge exact">SLA OK</span>' : '<span class="badge bad">超 TPOT</span>'}</td></tr>`).join('')}
          </tbody></table>
        </div>`;
    }

    root.innerHTML = `
      <div class="fo-head">
        <div><h1 class="fo-title">纯 Prefill / 纯 Decode 分离池 Roofline 性能仿真器</h1><p class="fo-sub">算子族独立 Roofline + CED L20 截断 + QSLI 16K 候选 + 多流 Cube/HBM 下界 + DSpark 5 词投机</p></div>
        <div class="btn-group">
          ${(specData.presets || []).map(pr => `<button type="button" class="pill-btn ${pdState.preset === pr.id ? 'active' : ''}" data-pd-preset="${pr.id}">${esc(pr.label)}</button>`).join('')}
        </div>
      </div>
      <div class="split-pd">
        <div class="card-sub scroll-y" style="display:flex;flex-direction:column;gap:7px">
          <div class="ctrl-grid" style="grid-template-columns:1fr 1fr">
            <label class="ctrl">输入长度 I<input type="number" id="pd-in" min="1" max="1048576" value="${pdState.input}"></label>
            <label class="ctrl">输出长度 O (含首词)<input type="number" id="pd-out" min="1" max="65536" value="${pdState.output}"></label>
            <label class="ctrl">TTFT 上限 (s)<input type="number" id="pd-ttft" min="0.1" step="0.5" value="${pdState.ttft}"></label>
            <label class="ctrl">TPOT 上限 (s)<input type="number" id="pd-tpot" min="0.005" step="0.005" value="${pdState.tpot}"></label>
            <label class="ctrl">投机模式<select id="pd-mode"><option value="mtp" ${pdState.decodeMode === 'mtp' ? 'selected' : ''}>DSpark (q≤6)</option><option value="ar" ${pdState.decodeMode === 'ar' ? 'selected' : ''}>自回归 AR (q=1)</option></select></label>
            <label class="ctrl">DSpark 接受步长 r<input type="number" id="pd-acc" min="1" max="6" step="0.2" value="${pdState.acceptRatio}"></label>
            <label class="ctrl">CED 128尾词截断<select id="pd-ced"><option value="1" ${pdState.cedReplay ? 'selected' : ''}>开启 (--swa-bounded-replay)</option><option value="0" ${!pdState.cedReplay ? 'selected' : ''}>关闭 (全 40L Prefill)</option></select></label>
            <label class="ctrl">统计口径 / 保真度<select id="pd-stat"><option value="mean:analytic" ${pdState.statMode === 'mean' && pdState.fidelity === 'analytic' ? 'selected' : ''}>均值 · 校准折损</option><option value="worst:analytic" ${pdState.statMode === 'worst' && pdState.fidelity === 'analytic' ? 'selected' : ''}>最坏末端 · 校准折损</option><option value="mean:ideal" ${pdState.fidelity === 'ideal' ? 'selected' : ''}>均值 · 理想硬件地板</option></select></label>
            <label class="ctrl">P 池硬件<select id="pd-phw">${specData.devices.map(d => `<option value="${d.id}" ${d.id === pdState.p.hw ? 'selected' : ''}>${esc(d.label)}</option>`).join('')}</select></label>
            <label class="ctrl">P 节点 / TP / PCP / EP<input type="text" id="pd-ptopo" value="${pdState.p.nodes},${pdState.p.tp},${pdState.p.pcp},${pdState.p.ep}"></label>
            <label class="ctrl">D 池硬件<select id="pd-dhw">${specData.devices.map(d => `<option value="${d.id}" ${d.id === pdState.d.hw ? 'selected' : ''}>${esc(d.label)}</option>`).join('')}</select></label>
            <label class="ctrl">D 节点 / TP / EP / ZoomB<input type="text" id="pd-dtopo" value="${pdState.d.nodes},${pdState.d.tp},${pdState.d.ep},${pdState.zoomD}"></label>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;min-height:0">${rightHtml}</div>
      </div>`;

    root.querySelectorAll('[data-pd-preset]').forEach(b => b.onclick = () => { applyPdPreset(b.dataset.pdPreset); renderPDPage(); });
    root.querySelector('#pd-in').onchange = e => { pdState.input = Number(e.target.value); renderPDPage(); };
    root.querySelector('#pd-out').onchange = e => { pdState.output = Number(e.target.value); renderPDPage(); };
    root.querySelector('#pd-ttft').onchange = e => { pdState.ttft = Number(e.target.value); renderPDPage(); };
    root.querySelector('#pd-tpot').onchange = e => { pdState.tpot = Number(e.target.value); renderPDPage(); };
    root.querySelector('#pd-mode').onchange = e => { pdState.decodeMode = e.target.value; renderPDPage(); };
    root.querySelector('#pd-acc').onchange = e => { pdState.acceptRatio = Number(e.target.value); renderPDPage(); };
    root.querySelector('#pd-ced').onchange = e => { pdState.cedReplay = e.target.value === '1'; renderPDPage(); };
    root.querySelector('#pd-stat').onchange = e => { const [s, f] = e.target.value.split(':'); pdState.statMode = s; pdState.fidelity = f; renderPDPage(); };
    root.querySelector('#pd-phw').onchange = e => { pdState.p.hw = e.target.value; renderPDPage(); };
    root.querySelector('#pd-dhw').onchange = e => { pdState.d.hw = e.target.value; renderPDPage(); };
    root.querySelector('#pd-ptopo').onchange = e => { const [n, t, p, ep] = e.target.value.split(',').map(Number); if (n && t && p && ep) { pdState.p = { ...pdState.p, nodes: n, tp: t, pcp: p, ep }; renderPDPage(); } };
    root.querySelector('#pd-dtopo').onchange = e => { const [n, t, ep, z] = e.target.value.split(',').map(Number); if (n && t && ep) { pdState.d = { ...pdState.d, nodes: n, tp: t, pcp: 1, ep }; pdState.zoomD = z || 96; renderPDPage(); } };
    root.querySelector('#btn-export-pd')?.addEventListener('click', () => {
      const blob = new Blob([JSON.stringify(sim, null, 2)], { type: 'application/json' });
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'deepseek_v41_flash_pd_sim.json'; a.click();
    });
  }
  renderPDPage();
  // ---------------- Tab 5: Ablation Curves & A3 Supernode Empirical Benchmarks ----------------
  const curveState = { metric: 'ms', focusBatchIdx: 5 };
  function renderCurvesPage() {
    const root = document.getElementById('curves-root');
    if (!root || !curvesData.batches) return;
    const B = curvesData.batches;
    const totals = B.map((_, bi) => curvesData.operatorCurves.reduce((s, c) => s + c.ms[bi], 0));
    const maxY = curveState.metric === 'ms' ? Math.max(...curvesData.operatorCurves.map(c => c.ms[B.length - 1])) * 1.1 : 65;
    const xOf = i => 60 + (i / (B.length - 1)) * 680;
    const yOf = v => 235 - (v / maxY) * 195;

    const linesSvg = curvesData.operatorCurves.map(c => {
      const pts = B.map((_, i) => {
        const val = curveState.metric === 'ms' ? c.ms[i] : (c.ms[i] / totals[i]) * 100;
        return `${xOf(i).toFixed(1)},${yOf(val).toFixed(1)}`;
      }).join(' ');
      return `<polyline fill="none" stroke="${c.color}" stroke-width="2.1" points="${pts}"/>`;
    }).join('');

    const ced = curvesData.cedAblation;
    const cedMax = Math.max(...ced.full40LMs) * 1.08;
    const cedSvg = `<svg viewBox="0 0 540 245" style="width:100%;height:230px">
      <text x="12" y="18" fill="#edf6fb" font-size="12.5" font-weight="700">CED Bounded Replay 消融：全 40L vs L20 截断 (TTFT ms)</text>
      <line x1="52" y1="210" x2="510" y2="210" stroke="#29445a"/><line x1="52" y1="30" x2="52" y2="210" stroke="#29445a"/>
      <polyline fill="none" stroke="#ff8c8c" stroke-width="2.2" points="${ced.seqLengthsK.map((_, i) => `${52 + (i / 6) * 450},${210 - (ced.full40LMs[i] / cedMax) * 172}`).join(' ')}"/>
      <polyline fill="none" stroke="#62d993" stroke-width="2.4" points="${ced.seqLengthsK.map((_, i) => `${52 + (i / 6) * 450},${210 - (ced.cedBoundedReplayMs[i] / cedMax) * 172}`).join(' ')}"/>
      ${ced.seqLengthsK.map((k, i) => `<text x="${52 + (i / 6) * 450}" y="228" text-anchor="middle" fill="#8ea7b9" font-size="10.5">${k}K</text>`).join('')}
      <text x="506" y="46" text-anchor="end" fill="#ff8c8c" font-size="11">红线: 40L 全量 (16.9s@256K)</text>
      <text x="506" y="64" text-anchor="end" fill="#62d993" font-size="11">绿线: CED 8B 截断 (8.0s@256K · 2.1× 提速)</text>
    </svg>`;

    root.innerHTML = `
      <div class="card">
        <div class="fo-head">
          <div><h1 class="fo-title">多 Batch 算子消融曲线与 Atlas 800 A3 64卡超节点实测锚点</h1><p class="fo-sub">${esc(curvesData.skuLabel)} · 区分 Cube/Vector/HBM 边界（已屏蔽非物理 &gt;100% 伪影）</p></div>
          <div class="btn-group">
            <button type="button" class="pill-btn ${curveState.metric === 'ms' ? 'active' : ''}" data-c-metric="ms">算子耗时 (ms)</button>
            <button type="button" class="pill-btn ${curveState.metric === 'share' ? 'active' : ''}" data-c-metric="share">ITL 占比 (%)</button>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:1.35fr 1fr;gap:12px;margin-top:10px">
          <div class="card-sub">
            <svg viewBox="0 0 770 260" style="width:100%;height:245px">
              <text x="12" y="18" fill="#edf6fb" font-size="12.5" font-weight="700">Top-10 算子族随 Batch/DP 扩展曲线 (${curveState.metric === 'ms' ? 'ms / step' : '% share'})</text>
              <line x1="60" y1="235" x2="740" y2="235" stroke="#29445a"/><line x1="60" y1="32" x2="60" y2="235" stroke="#29445a"/>
              ${linesSvg}
              ${B.map((b, i) => `<text x="${xOf(i)}" y="252" text-anchor="middle" fill="#8ea7b9" font-size="10">B${b}</text>`).join('')}
            </svg>
            <div style="display:flex;flex-wrap:wrap;gap:8px;font-size:11px;margin-top:4px">${curvesData.operatorCurves.map(c => `<span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${c.color};margin-right:4px"></i>${esc(c.name)}</span>`).join('')}</div>
          </div>
          <div class="card-sub">${cedSvg}</div>
        </div>
      </div>
      <div class="card">
        <div class="fo-head">
          <div><h2 class="fo-title" style="font-size:17px">Atlas 800 A3 64卡超节点 Shared Engram 端到端实测基准</h2><p class="fo-sub">拓扑：3×Prefill (DP4·TP4) + 1×Decode (DP8·TP2) · CANN 9.2 · 来源：docs/source/user_guide/feature_guide/shared_engram.md</p></div>
          <span class="badge captured">Runtime Captured · 64 NPUs</span>
        </div>
        <table class="tbl" style="margin-top:8px"><thead><tr><th>序列区间</th><th class="num">并发度</th><th class="num">实测吞吐 QPS</th><th class="num">TTFT P50</th><th class="num">TPOT P50</th><th class="num">TPOT P90</th><th class="num">Engram 主机内存演进</th></tr></thead><tbody>
          ${curvesData.a3SupernodeMeasured.map(r => `<tr><td class="mono">${esc(r.band)}</td><td class="num">${r.conc}</td><td class="num" style="color:var(--green)">${r.qps.toFixed(3)} req/s</td><td class="num">${r.ttftS.toFixed(3)} s</td><td class="num">${r.tpotP50Ms.toFixed(2)} ms</td><td class="num">${r.tpotP90Ms.toFixed(2)} ms</td><td class="num">${r.dramBeforeGiB} GiB → <b style="color:var(--cyan)">${r.dramAfterGiB} GiB (-74.8%)</b></td></tr>`).join('')}
        </tbody></table>
        <div class="link-row" style="margin-top:10px">
          <a href="assets/a3_supernode_shared_engram_e2e.csv" download>下载 A3 超节点实测 CSV</a>
          <a href="assets/operator_ablation_curves.csv" download>下载 Top-10 算子消融 CSV</a>
          <a href="assets/checkpoint_reconciliation.csv" download>下载 114 模式权重对账 CSV</a>
        </div>
      </div>`;

    root.querySelectorAll('[data-c-metric]').forEach(b => b.onclick = () => { curveState.metric = b.dataset.cMetric; renderCurvesPage(); });
  }
  renderCurvesPage();

  // ---------------- Tab 6: Intra-Kernel 7-Lane PipeTimeline ----------------
  const tlState = { kernelId: 'csa2_qsmla', hwView: 'ascend', zoomPct: 100, panPct: 0, selIdx: 0 };
  function renderTimelinePage() {
    const root = document.getElementById('timeline-root');
    if (!root || !timelineData.kernels?.length) return;
    const k = timelineData.kernels.find(x => x.id === tlState.kernelId) || timelineData.kernels[0];
    const lanes = tlState.hwView === 'ascend' ? timelineData.lanesAscend : timelineData.lanesSm100;
    const winUs = k.totalUs * (tlState.zoomPct / 100);
    const startUs = (k.totalUs - winUs) * (tlState.panPct / 100);
    const endUs = startUs + winUs;
    const xOf = t => 220 + ((t - startUs) / Math.max(1, winUs)) * 1240;

    const laneRows = lanes.map((ln, li) => {
      const y = 32 + li * 48;
      return `<g><rect x="12" y="${y}" width="1460" height="40" rx="5" fill="${li % 2 ? '#0a1824' : '#0d1e2d'}" stroke="#1c3347"/><text x="22" y="${y + 24}" fill="#b7d2e4" font-size="11.5" font-family="Consolas,monospace">${esc(ln)}</text></g>`;
    }).join('');

    const spanRects = k.spans.map((sp, idx) => {
      if (sp.e < startUs || sp.s > endUs) return '';
      const x1 = Math.max(220, xOf(sp.s)), x2 = Math.min(1465, xOf(sp.e)), w = Math.max(8, x2 - x1);
      const y = 37 + sp.lane * 48;
      const sel = idx === tlState.selIdx;
      return `<g style="cursor:pointer" data-tl-span="${idx}"><rect x="${x1.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="30" rx="5" fill="${sp.c}" fill-opacity="${sel ? '0.92' : '0.68'}" stroke="${sel ? '#fff' : sp.c}" stroke-width="${sel ? 2.2 : 1}"/><text x="${(x1 + 6).toFixed(1)}" y="${y + 19}" fill="#051018" font-size="11" font-weight="700">${w > 64 ? esc(sp.name.slice(0, Math.floor(w / 7))) : ''}</text></g>`;
    }).join('');

    const spSel = k.spans[tlState.selIdx] || k.spans[0];
    root.innerHTML = `
      <div class="fo-head">
        <div><h1 class="fo-title">核内 7-Lane 硬件流水线时序图 (PipeTimeline)</h1><p class="fo-sub">${esc(k.summary)}</p></div>
        <div class="toolbar">
          <div class="btn-group">${timelineData.kernels.map(x => `<button type="button" class="pill-btn ${x.id === k.id ? 'active' : ''}" data-tl-k="${x.id}">${esc(x.title.split(' ')[0])}</button>`).join('')}</div>
          <div class="btn-group"><button type="button" class="pill-btn ${tlState.hwView === 'ascend' ? 'active' : ''}" data-tl-hw="ascend">Ascend AIC/AIV</button><button type="button" class="pill-btn ${tlState.hwView === 'sm100' ? 'active' : ''}" data-tl-hw="sm100">SM100 Blackwell</button></div>
          <span class="badge analytic">Analytic Code-Audited Schedule</span>
        </div>
      </div>
      <div class="ctrl-grid" style="grid-template-columns:220px 260px 1fr">
        <label class="ctrl">时间窗缩放 (${tlState.zoomPct}% · ${Math.round(startUs)}–${Math.round(endUs)} μs)<input type="range" id="tl-zoom" min="25" max="100" step="5" value="${tlState.zoomPct}"></label>
        <label class="ctrl">窗口平移 (${tlState.panPct}%)<input type="range" id="tl-pan" min="0" max="100" step="2" value="${tlState.panPct}" ${tlState.zoomPct === 100 ? 'disabled' : ''}></label>
        <div class="card-sub" style="display:flex;justify-content:space-between;align-items:center">
          <span>当前选中阶段：<b style="color:var(--amber)">${esc(spSel.name)}</b> (${spSel.s}–${spSel.e} μs · 耗时 ${spSel.e - spSel.s} μs)</span>
          <span style="color:var(--cyan);font-size:11.5px">${esc(spSel.detail)}</span>
        </div>
      </div>
      <div class="card-sub" style="flex:1;min-height:0;padding:8px">
        <svg viewBox="0 0 1485 380" style="width:100%;height:100%">
          <text x="220" y="20" fill="#8ea7b9" font-size="11" font-family="Consolas,monospace">${Math.round(startUs)} μs</text>
          <text x="840" y="20" text-anchor="middle" fill="#8ea7b9" font-size="11" font-family="Consolas,monospace">${Math.round((startUs + endUs) / 2)} μs · ${esc(k.title)}</text>
          <text x="1460" y="20" text-anchor="end" fill="#8ea7b9" font-size="11" font-family="Consolas,monospace">${Math.round(endUs)} μs</text>
          ${laneRows}${spanRects}
        </svg>
      </div>`;

    root.querySelectorAll('[data-tl-k]').forEach(b => b.onclick = () => { tlState.kernelId = b.dataset.tlK; tlState.selIdx = 0; renderTimelinePage(); });
    root.querySelectorAll('[data-tl-hw]').forEach(b => b.onclick = () => { tlState.hwView = b.dataset.tlHw; renderTimelinePage(); });
    root.querySelectorAll('[data-tl-span]').forEach(g => g.onclick = () => { tlState.selIdx = Number(g.dataset.tlSpan); renderTimelinePage(); });
    root.querySelector('#tl-zoom').oninput = e => { tlState.zoomPct = Number(e.target.value); renderTimelinePage(); };
    root.querySelector('#tl-pan').oninput = e => { tlState.panPct = Number(e.target.value); renderTimelinePage(); };
  }
  renderTimelinePage();
  // ---------------- Tab 7: Provenance, Comparison Matrix & CLI Templates ----------------
  function renderProvenancePage() {
    const root = document.getElementById('provenance-root');
    if (!root) return;
    const p = specData.provenance || {};
    const rows = [
      ['权重精度格式', 'MXFP8 线性层 + MXFP4 路由专家 (UE8M0)', 'SM100 原生 MXFP8/NVFP4；SM90 FP8 回退', '原生 deepseek_v4_fp8 (MXFP8+MXFP4)', 'W4A8 / W8A8 Dynamic (--quantization ascend)'],
      ['远距 KV Cache 字节', '890 B/tok (288B FP4 MLA + 68B Indexer)', 'SM100: 890 B/tok · SM90: 1,790 B/tok', '1,038 B/tok 载荷 · 3,616 B/tok 四槽统一池', '4,226 B/tok (540,928 B/blk, 54L→13组→4槽)'],
      ['CED 因果编解码截断', 'L20 切分 · Prefill 约 8B 激活 vs Decode 16B', '--swa-bounded-replay 压缩 L20..39 至 128 尾词', '--swa-bounded-replay + PCP8 序列并行', '--swa-bounded-replay + DP4·PCP4'],
      ['层次稀疏索引器', 'L20 选 2048×8 候选 → L24/28/32/36 选 512', 'DeepGEMM FP4/FP8 Indexer + Reindex', 'TP 全复制免 AllReduce + L20 68B 折叠伴随页', 'INT8/FP16 Indexer + QSLI 16K O(1) 重索引'],
      ['注意力输出 o_groups', 'o_groups = 8 (8×8 头×128 秩)', '限制标准 Attention TP ∈ {1,2,4,8}', 'DP8/TP1/EP8 单卡完整 8 组零 AllReduce', '16卡节点采用 DP4×TP4、DP8×TP2 或 DP16×TP1'],
      ['Engram 768M 哈希表', '202.76 GB MXFP8 (3×8=24 素数头)', '--engram-cpu-offload 主机零拷贝 UVA', 'dp_shared_memory (/dev/shm) 单机共享', 'MemFabric BM GVA 64卡池化 (824→208 GiB)'],
      ['DSpark 投机解码', 'mtp.0..2 · 5 词块并行 + Markov 串行头', 'SpecDecode q≤6 (r≈3.5–4.0)', 'FULL_DECODE_ONLY ACLGraph 图捕获', 'ACLGraph + W4A8 128E Top-3 草稿'],
      ['HiSparse 主机分级 KV', '架构预留稀疏换入接口', '--hisparse-host-pool-gib + GPU LRU 热缓存', 'vllm_ascend/hisparse/c8.py + Triton 换入核', 'C8 Host DRAM 池化扩展百万上下文']
    ];

    root.innerHTML = `
      <div class="card">
        <div class="fo-head">
          <div><h1 class="fo-title">建模口径、三方源码对比矩阵与证据溯源索引</h1><p class="fo-sub">严格区分 Checkpoint Exact · Code Audited · Runtime Captured · Analytic Planning 四级证据边界</p></div>
          <div class="btn-group">
            <span class="badge exact">HF @ ${esc((p.hfRevision || '').slice(0, 10))}</span>
            <span class="badge audited">vllm-ascend @ ${esc(p.vllmAscendCommit)}</span>
            <span class="badge audited">vllm @ ${esc(p.vllmUpstreamTag)} (${esc(p.vllmUpstreamCommit)})</span>
          </div>
        </div>
        <div class="model-facts" style="margin-top:10px">
          <div class="fact-box"><div class="lbl">Safetensors 精确对账</div><div class="val" style="color:var(--green)">510,286,023,000 B</div><div class="hint">48 分片 · 96,085 张量 · 114 命名模式零误差</div></div>
          <div class="fact-box"><div class="lbl">参数规模拆分</div><div class="val">763.21B Total</div><div class="hint">主干 551.88B + Engram 196.61B + DSpark 14.23B + ViT 0.49B</div></div>
          <div class="fact-box"><div class="lbl">单位制与首词契约</div><div class="val">GiB (2^30) vs TB/s (10^12)</div><div class="hint">O 含首词；O=1 时 Decode 严格标记 notApplicable</div></div>
          <div class="fact-box"><div class="lbl">方法论与台账附件</div><div class="val"><a href="docs/methodology.md" target="_blank" style="color:var(--cyan)">docs/methodology.md</a></div><div class="hint">所有 CSV 均可直接离线下载复核</div></div>
        </div>
      </div>
      <div class="card">
        <h2 class="fo-title" style="font-size:17px;margin-bottom:8px">HF 官方参考 vs vLLM v0.34.0 vs vLLM-Ascend (950DT A5 / Atlas 800 A3) 架构实现对照</h2>
        <table class="tbl"><thead><tr><th>关键机制</th><th>HF 官方 Checkpoint / 论文</th><th>vLLM 上游 v0.34.0</th><th>vLLM-Ascend 950DT (A5)</th><th>vLLM-Ascend Atlas 800 A3</th></tr></thead><tbody>
          ${rows.map(r => `<tr><td style="font-weight:700;color:var(--cyan)">${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td><td>${esc(r[3])}</td><td>${esc(r[4])}</td></tr>`).join('')}
        </tbody></table>
      </div>`;
  }
  renderProvenancePage();
  showPage((typeof location !== 'undefined' ? location.hash.slice(1) : '') || 'operators', false);
}
