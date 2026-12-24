'use strict';

const GiB = 2 ** 30;
const MiB = 2 ** 20;
const specData = JSON.parse(document.getElementById('model-spec-data').textContent);

function getModel(modelId) {
  return specData.models[modelId] || specData.models.nano;
}

function getDevice(deviceId) {
  return specData.devices.find(d => d.id === deviceId) || specData.devices[0];
}

function fmtGiB(bytes, digits = 2) {
  return (bytes / GiB).toFixed(digits) + ' GiB';
}

function fmtMiB(bytes, digits = 2) {
  return (bytes / MiB).toFixed(digits) + ' MiB';
}

function fmtNum(n, digits = 2) {
  if (!Number.isFinite(n)) return '—';
  return Number(n).toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

function fmtInt(n) {
  if (!Number.isFinite(n)) return '—';
  return Math.round(n).toLocaleString('en-US');
}

function cdiv(a, b) {
  return Math.ceil(a / b);
}

/**
 * Exact physical KV Cache & GDP Linear-Attention State calculator.
 * Matches vLLM PR #75326: sparse_mqa_fp8_cache.py, indexer.py, gdp.py.
 */
function calculateCacheProfile(modelId, opts = {}) {
  const m = getModel(modelId);
  const tp = opts.tp ?? 1;
  const kvDtype = opts.kvDtype || 'fp8'; // 'fp8' (fp8_ds_mla 528B) | 'bf16' (1024B)
  const ssmDtype = opts.ssmDtype || 'fp32'; // 'fp32' (default in gdp.py:854) | 'bf16'
  const includeMtp = opts.includeMtp !== false;
  const numSpec = includeMtp ? (opts.numSpec ?? m.mtpDepth) : 0;
  const userBlockSize = opts.blockSize || 64;

  // Group A: Sparse MQA KV cache (n_kv_heads = 1, replicated across TP)
  const mqaBytesPerTokPerLayer = kvDtype === 'fp8' ? 528 : 1024;
  // MTP-1 layer has mtp.dsa.fp8_kv_cache = false in params.json (BF16 1024B unless forced)
  const mtpMqaBytesPerTok = (kvDtype === 'fp8' && opts.forceMtpFp8Kv) ? 528 : 1024;
  // Group B: DSA Lightning Indexer K cache (head_dim=128, replicated across TP)
  const idxBytesPerTokPerLayer = kvDtype === 'fp8' ? 132 : 256;

  const backboneMqaPerTok = m.nSparseMqa * mqaBytesPerTokPerLayer;
  const backboneIdxPerTok = m.nSparseMqa * idxBytesPerTokPerLayer;
  const mtpPerTok = includeMtp ? m.mtpLayers * (mtpMqaBytesPerTok + idxBytesPerTokPerLayer) : 0;
  const kvBytesPerToken = backboneMqaPerTok + backboneIdxPerTok + mtpPerTok;

  // Group C: GDP Linear Attention per-request fixed state (TP-sharded across heads!)
  const keyDim = m.gdpQkHeads * m.gdpQkDim;
  const valDim = m.gdpVHeads * m.gdpVDim;
  const convDim = keyDim + m.gdpHouseholder * (keyDim + valDim);
  const convLen = m.gdpConvKernel - 1 + numSpec;
  const convBytesPerLayer = (convDim / tp) * convLen * 2; // BF16 conv state
  const ssmElemBytes = ssmDtype === 'fp32' ? 4 : 2;
  const ssmBytesPerLayer = (m.gdpVHeads / tp) * m.gdpVDim * m.gdpQkDim * ssmElemBytes;
  const stateBytesPerLayer = convBytesPerLayer + ssmBytesPerLayer;
  const gdpStatePerReq = m.nGdp * stateBytesPerLayer;

  // vLLM packed_hybrid_block_size (indexer.py:492-519)
  const alignment = 64;
  const statesPerRow = cdiv(m.nGdp, cdiv(m.nGdp, m.nSparseMqa));
  const packedBlock = alignment * cdiv(statesPerRow * stateBytesPerLayer, alignment * kvBytesPerToken);
  const blockTokens = Math.max(packedBlock, alignment * cdiv(userBlockSize, alignment));
  const poolBytes = blockTokens * kvBytesPerToken;

  return {
    modelId: m.id, tp, kvDtype, ssmDtype, includeMtp, numSpec,
    mqaBytesPerTokPerLayer, mtpMqaBytesPerTok, idxBytesPerTokPerLayer,
    backboneMqaPerTok, backboneIdxPerTok, mtpPerTok, kvBytesPerToken,
    gibPer1MTokens: (kvBytesPerToken * 1e6) / GiB,
    convDim, convLen, convBytesPerLayer, ssmBytesPerLayer, stateBytesPerLayer,
    gdpConvPerReq: m.nGdp * convBytesPerLayer,
    gdpSsmPerReq: m.nGdp * ssmBytesPerLayer,
    gdpStatePerReq,
    packedBlock, blockTokens, poolBytes
  };
}

/**
 * Exact Per-Rank Weight & Physical HBM Budget calculator (Checkpoint-Exact).
 */
function calculateRankMemory(cfg) {
  const m = getModel(cfg.modelId);
  const errors = [];
  for (const [k, label] of [['dp', 'DP'], ['tp', 'TP'], ['ep', 'EP']]) {
    if (!Number.isSafeInteger(cfg[k]) || cfg[k] < 1 || cfg[k] > 4096) errors.push(label + ' 必须为正整数 (1–4096)。');
  }
  const pcp = cfg.pcp ?? 1;
  if (!Number.isSafeInteger(pcp) || pcp < 1 || pcp > 64) errors.push('PCP 必须为正整数 (1–64)。');
  if (!Number.isFinite(cfg.totalGiB) || cfg.totalGiB <= 0) errors.push('单卡显存容量需大于 0 GiB。');
  if (!Number.isFinite(cfg.util) || cfg.util <= 0 || cfg.util > 100) errors.push('显存利用率需在 (0, 100]%。');
  if (!Number.isFinite(cfg.reserveGiB) || cfg.reserveGiB < 0) errors.push('运行预留显存不能为负。');
  if (cfg.kvDtype && cfg.kvDtype !== 'fp8' && cfg.kvDtype !== 'bf16') errors.push('KV 精度仅支持 fp8 或 bf16。');

  const world = cfg.dp * cfg.tp * pcp;
  if (!errors.length) {
    if (m.numAttentionHeads % cfg.tp !== 0) errors.push(`TP=${cfg.tp} 必须整除 Sparse MQA 头数 (${m.numAttentionHeads})。`);
    if (m.gdpVHeads % cfg.tp !== 0) errors.push(`TP=${cfg.tp} 必须整除 GDP 头数 (${m.gdpVHeads})。`);
    if (cfg.ep !== 1 && cfg.ep !== world) errors.push(`EP=${cfg.ep} 需为 1（关闭 EP）或总卡数 world=${world}。`);
    if (cfg.ep === 1 && m.expertHiddenDim % (world * 32) !== 0 && world > 1) {
      errors.push(`EP=1 时 expertTP=${world} 需使 expert_hidden_dim/expertTP (${m.expertHiddenDim}/${world}) 为 MXFP4 block-32 的整数倍。`);
    }
  }
  if (errors.length) return { valid: false, errors };

  const E = m.routedExperts;
  const epOn = cfg.ep > 1;
  const localMax = epOn ? Math.ceil(E / cfg.ep) : E;
  const localMin = epOn ? Math.floor(E / cfg.ep) : E;
  const expertTP = epOn ? 1 : world;
  const sp = Boolean(cfg.sp);
  const includeMtp = cfg.includeMtp !== false;
  const includeVision = cfg.includeVision !== false;
  const casts = cfg.casts !== false; // true: runtime on-the-fly MXFP8 + FP32 A_log/dt_bias; false: raw disk bytes at TP1

  let weightBytes = 0;
  let diskBytes = 0;
  const breakdown = [];
  for (const c of m.weightComponents) {
    if (c.group === 'mtp' && !includeMtp) continue;
    if (c.group === 'vision' && !includeVision) continue;
    diskBytes += c.diskBytes;
    const isRawDisk = !casts && cfg.tp === 1 && cfg.ep === 1 && cfg.dp === 1 && pcp === 1;
    let bytes;
    if (isRawDisk) {
      bytes = c.diskBytes;
    } else {
      const base = c.rep + c.tp / cfg.tp + c.mlp / (sp ? 1 : cfg.tp) + localMax * (c.expertSplit / expertTP + c.expertRep);
      bytes = base + (casts ? c.fp32Extra / cfg.tp : 0);
    }
    weightBytes += bytes;
    breakdown.push({ id: c.id, title: c.title, dtype: c.dtype, group: c.group, params: c.params, diskBytes: c.diskBytes, bytes });
  }

  const cache = calculateCacheProfile(m.id, {
    tp: cfg.tp, kvDtype: cfg.kvDtype || 'fp8', ssmDtype: cfg.ssmDtype || 'fp32',
    includeMtp, numSpec: cfg.numSpec ?? (includeMtp ? m.mtpDepth : 0),
  });
  const limitBytes = cfg.totalGiB * GiB * (cfg.util / 100);
  const reserveBytes = cfg.reserveGiB * GiB;
  const rawKvBudget = limitBytes - weightBytes - reserveBytes;
  const kvBudget = Math.max(0, rawKvBudget);
  const blocks = Math.floor(kvBudget / cache.poolBytes);
  const allocKvBytes = blocks * cache.poolBytes;
  const maxTokens = blocks * cache.blockTokens;
  const warnings = [];
  if (epOn && E % cfg.ep !== 0) warnings.push(`512 专家无法被 EP=${cfg.ep} 整除，最重 rank 持有 ${localMax} 专家（最轻 ${localMin}）。`);

  return {
    valid: true, modelId: m.id, world, localMax, localMin, expertTP,
    weightBytes, diskBytes, limitBytes, reserveBytes, rawKvBudget, kvBudget,
    blocks, allocKvBytes, maxTokens, poolBytes: cache.poolBytes, blockTokens: cache.blockTokens,
    kvBytesPerToken: cache.kvBytesPerToken, gdpStatePerReq: cache.gdpStatePerReq,
    cache, breakdown, warnings
  };
}

function hierCommSec(groupSize, payloadBytes, hw, kind) {
  if (groupSize <= 1 || payloadBytes <= 0) return 0;
  const R = hw.ranksPerNode || 8;
  const local = Math.min(groupSize, R);
  const nodes = Math.ceil(groupSize / R);
  const factor = kind === 'allreduce' ? 2 : 1;
  const linkCost = (n, bw) => n <= 1 ? 0 : factor * (((n - 1) / n) * payloadBytes / bw + (n - 1) * hw.commLatency);
  return linkCost(local, hw.innerBandwidth) + (nodes > 1 ? linkCost(nodes, hw.outerBandwidth) : 0);
}

/**
 * Operator-level Roofline for Mistral 5 (GDP + Sparse MQA/DSA + Dense FFN + Latent Shortcut MoE + MTP).
 */
function forwardCost(cfg, stage, batch, q, prefix, phase) {
  const m = getModel(cfg.modelId);
  const hw = getDevice(stage.hw);
  const ideal = cfg.fidelity === 'ideal';
  const ce = ideal ? 1 : hw.computeEfficiency;
  const me = ideal ? 1 : hw.memoryEfficiency;
  const bw = hw.memoryBandwidth * me;
  const pcp = stage.pcp || 1;
  const tp = stage.tp;
  const dp = stage.dp;
  const ep = stage.ep;
  const sp = Boolean(cfg.sp);

  // Prefix cache (APC) applies to Prefill compute only (100% hit still computes 1 token + LM Head)
  const rawTokens = batch * q;
  const apcHit = phase === 'prefill' ? Math.max(0, Math.min(100, cfg.apcHitRate || 0)) : 0;
  const cachedPerReq = phase === 'prefill' ? Math.min(q - 1, Math.floor(q * apcHit / 100)) : 0;
  const effQ = q - cachedPerReq;
  const T = Math.max(1, (batch * effQ) / pcp);
  const occ = ideal ? 1 : Math.min(1, Math.max(0.12, T / 128));
  const linPeak = (m.mxfp8Linears ? hw.fp8 : hw.bf16) * ce;
  const linBytesPerElem = m.mxfp8Linears ? 1.03125 : 2; // FP8 + 1/32 UE8M0 vs BF16
  const bf16Peak = hw.bf16 * ce;
  const fp8Peak = hw.fp8 * ce;
  const mxfp4Peak = hw.mxfp4 * ce;
  const vecPeak = hw.gp32 * ce;
  const launch = (n, kind) => ideal ? 0 : n * (kind === 'mma' ? hw.mmaLaunch : hw.gpLaunch);

  const opRoof = (flops, peak, vecOps, bytes, nLaunch, kind) =>
    Math.max(flops / (peak * occ) + vecOps / vecPeak, bytes / bw) + launch(nLaunch, kind);

  // 1. Wide Residual (3 streams) + RMSNorm fusion across all decoder blocks
  const wideBytes = m.blocks * 2 * T * m.hiddenSize * (m.wideResidualStreams * 2 + 2) * 2;
  const wideSec = opRoof(0, bf16Peak, m.blocks * 12 * T * m.hiddenSize, wideBytes, m.blocks * 2, 'gp');

  // 2. GDP Linear Attention (BF16 projections + conv1d + n_h=3 Householder recurrence)
  const gdpProjOut = (m.gdpQkHeads * m.gdpQkDim * (1 + m.gdpHouseholder) + m.gdpVHeads * m.gdpVDim * (1 + m.gdpHouseholder)) / tp;
  const gdpOutDim = (m.gdpVHeads * m.gdpVDim) / tp;
  const gdpProjFlops = m.nGdp * 2 * T * m.hiddenSize * (gdpProjOut + gdpOutDim);
  const gdpProjW = m.nGdp * m.hiddenSize * (gdpProjOut + gdpOutDim) * 2;
  const gdpProjSec = opRoof(gdpProjFlops, bf16Peak, 0, gdpProjW + m.nGdp * T * (m.hiddenSize + gdpProjOut) * 2, m.nGdp * 2, 'mma');

  // GDP n_h=3 Householder delta-rule state update (FP32 H-state: [n_v/tp, dv, dk])
  const ssmElem = (cfg.ssmDtype || 'fp32') === 'fp32' ? 4 : 2;
  const ssmStateB = (m.gdpVHeads / tp) * m.gdpVDim * m.gdpQkDim * ssmElem;
  const gdpRecFlops = m.nGdp * T * m.gdpHouseholder * 4 * (m.gdpVHeads / tp) * m.gdpVDim * m.gdpQkDim;
  const gdpRecBytes = m.nGdp * (batch * ssmStateB * 2 + T * gdpProjOut * 2);
  const gdpRecSec = opRoof(gdpRecFlops, bf16Peak, m.nGdp * T * gdpProjOut * 6, gdpRecBytes, m.nGdp * 3, 'gp');

  // 3. Sparse MQA + DSA Lightning Indexer (O(ctx) FP8 Indexer + O(min(ctx, 2048)) Sparse MQA)
  const kvElem = (cfg.kvDtype || 'fp8') === 'fp8' ? 528 : 1024;
  const idxElem = (cfg.kvDtype || 'fp8') === 'fp8' ? 132 : 256;
  const ctx = phase === 'prefill' ? (cachedPerReq + effQ / 2) : (prefix + q);
  const sparseCtx = Math.min(ctx, m.dsaTopk);
  const mqaQDim = (m.numAttentionHeads / tp) * m.headDim;
  const mqaProjFlops = m.nSparseMqa * 2 * T * m.hiddenSize * (2 * mqaQDim + 2 * m.headDim + m.indexerHeads * m.indexerHeadDim + m.indexerHeadDim);
  const mqaProjW = m.nSparseMqa * m.hiddenSize * (2 * mqaQDim + 2 * m.headDim + m.indexerHeads * m.indexerHeadDim) * linBytesPerElem;
  const mqaProjSec = opRoof(mqaProjFlops, linPeak, 0, mqaProjW + m.nSparseMqa * T * m.hiddenSize * 4, m.nSparseMqa * 3, 'mma');

  // Indexer FP8 logits over full ctx + Sparse MQA over sparseCtx
  const idxFlops = m.nSparseMqa * 2 * T * ctx * m.indexerHeads * m.indexerHeadDim;
  const idxBytes = m.nSparseMqa * (batch / pcp) * ctx * idxElem;
  const idxSec = opRoof(idxFlops, fp8Peak, m.nSparseMqa * T * ctx * m.indexerHeads, idxBytes, m.nSparseMqa * 2, 'mma');

  const mqaAttnFlops = m.nSparseMqa * 4 * T * sparseCtx * mqaQDim;
  const mqaAttnBytes = m.nSparseMqa * (batch / pcp) * sparseCtx * kvElem;
  const mqaAttnSec = opRoof(mqaAttnFlops, bf16Peak, 0, mqaAttnBytes + m.nSparseMqa * T * mqaQDim * 2, m.nSparseMqa, 'mma');

  // 4. Dense Clamped-ReLU² FFN (4 layers, non-gated w1/w2 only!)
  const denseH = m.denseIntermediate / (sp ? 1 : tp);
  const denseFlops = m.nDenseFfn * 4 * T * m.hiddenSize * denseH;
  const denseW = m.nDenseFfn * 2 * m.hiddenSize * denseH * linBytesPerElem;
  const denseSec = opRoof(denseFlops, linPeak, m.nDenseFfn * T * denseH * 4, denseW + m.nDenseFfn * T * (m.hiddenSize + denseH) * 2, m.nDenseFfn * 2, 'mma');

  // 5. Latent Shortcut MoE (Multi-stream Shared + Routed with Cube & HBM Resource Floor)
  const E = m.routedExperts, K = m.expertsPerToken;
  const globalTokens = T * dp * pcp;
  const pActive = -Math.expm1(globalTokens * Math.log1p(-K / E));
  const localExperts = ep > 1 ? Math.ceil(E / ep) : E;
  const expertTP = ep > 1 ? 1 : dp * tp * pcp;
  const tokPerExp = (globalTokens * K) / E;
  const expOcc = ideal ? 1 : Math.min(1, Math.max(0.12, (tokPerExp / Math.max(pActive, 1e-12)) / 128));
  const imb = ideal ? 1 : 1.1;

  // Latent down/up projections (BF16, replicated) + Router (FP32)
  const latFlops = m.nMoe * 2 * T * m.hiddenSize * (2 * m.expertLatentDim + E);
  const latW = m.nMoe * m.hiddenSize * (2 * m.expertLatentDim + E) * 2;
  const latSec = opRoof(latFlops, bf16Peak, 0, latW + m.nMoe * T * m.hiddenSize * 4, m.nMoe * 3, 'mma');

  // Routed MXFP4 experts (non-gated w1 + w2 in latent space!)
  const expDim = m.expertHiddenDim / expertTP;
  const rFlops = m.nMoe * localExperts * 4 * tokPerExp * m.expertLatentDim * expDim * imb;
  const rWeightPerExp = 2 * m.expertLatentDim * expDim * 0.53125; // 0.5B MXFP4 + 1/32B UE8M0
  const rBytes = m.nMoe * localExperts * pActive * rWeightPerExp + m.nMoe * localExperts * tokPerExp * (m.expertLatentDim + expDim) * 2 * imb;
  const rCompSec = rFlops / (mxfp4Peak * expOcc);
  const rMemSec = rBytes / bw;
  const rKernelSec = Math.max(rCompSec, rMemSec) + launch(m.nMoe * 2, 'mma');

  // EP Dispatch + Combine AllToAll over latent_dim (4× smaller payload thanks to Latent MoE!)
  const epCommBytes = T * K * m.expertLatentDim * 2;
  const epCommSec = ep > 1 ? m.nMoe * 2 * hierCommSec(ep, epCommBytes, hw, 'alltoall') : 0;
  const routedPathSec = rKernelSec + epCommSec;

  // Shared Expert (Clamped-ReLU², non-gated w1/w2)
  const shH = m.expertHiddenDim / (sp ? 1 : tp);
  const sFlops = m.nMoe * 4 * T * m.hiddenSize * shH;
  const sW = m.nMoe * 2 * m.hiddenSize * shH * linBytesPerElem;
  const sBytes = sW + m.nMoe * T * (m.hiddenSize + shH) * 2;
  const sCompSec = sFlops / (linPeak * occ);
  const sMemSec = sBytes / bw;
  const sharedPathSec = Math.max(sCompSec, sMemSec) + launch(m.nMoe * 2, 'mma');

  // Mandatory hardware resource conservation floor for multi-stream MoE!
  const moeCoreSec = Math.max(routedPathSec, sharedPathSec, rCompSec + sCompSec, rMemSec + sMemSec);
  const moeSec = latSec + moeCoreSec;

  // 6. LM Head (Prefill: last token/req; Decode: all T tokens)
  const lmToks = phase === 'prefill' ? batch : T;
  const lmVocab = Math.ceil(m.vocabSize / tp);
  const lmSec = opRoof(2 * lmToks * m.hiddenSize * lmVocab, bf16Peak, 0, m.hiddenSize * lmVocab * 2, 1, 'mma');

  // 7. TP / SP / PCP Collectives
  const tpPayload = T * m.hiddenSize * 2;
  const nTpSync = m.blocks + m.nDenseFfn + m.nMoe; // mixer + ffn per block
  const tpCommSec = tp > 1 ? nTpSync * hierCommSec(tp, tpPayload, hw, sp ? 'allgather' : 'allreduce') : 0;
  const pcpCommSec = pcp > 1 ? m.nSparseMqa * hierCommSec(pcp, (batch / pcp) * ctx * kvElem, hw, 'allgather') : 0;
  const commSec = tpCommSec + pcpCommSec;

  // 8. MTP-1 Draft Steps (only when decodeMode==='mtp' and draftSteps > 0)
  const draftSteps = phase === 'decode' && cfg.decodeMode === 'mtp' ? Math.max(0, q - 1) : 0;
  let mtpSec = 0;
  if (draftSteps > 0) {
    // 1 physical layer (Sparse MQA + Latent MoE + LM Head) per draft step with 1 token/req
    const dt = batch / pcp;
    const dOcc = ideal ? 1 : Math.min(1, Math.max(0.12, dt / 128));
    const dMqaB = (batch / pcp) * sparseCtx * (1024 + idxElem);
    const dActive = -Math.expm1(dt * dp * pcp * Math.log1p(-K / E));
    const dExpB = localExperts * dActive * rWeightPerExp;
    const dStep = Math.max((4 * dt * sparseCtx * mqaQDim) / (bf16Peak * dOcc), dMqaB / bw)
      + Math.max((localExperts * 4 * (dt * dp * pcp * K / E) * m.expertLatentDim * expDim * imb) / (mxfp4Peak * dOcc), dExpB / bw)
      + Math.max((2 * dt * m.hiddenSize * lmVocab) / (bf16Peak * dOcc), (m.hiddenSize * lmVocab * 2) / bw)
      + (tp > 1 ? 2 * hierCommSec(tp, dt * m.hiddenSize * 2, hw, 'allreduce') : 0)
      + (ep > 1 ? 2 * hierCommSec(ep, dt * K * m.expertLatentDim * 2, hw, 'alltoall') : 0)
      + launch(8, 'mma');
    mtpSec = draftSteps * dStep;
  }

  const workspace = rawTokens * m.hiddenSize * (m.wideResidualStreams * 2 + 10) + batch * lmVocab * 4;
  const totalSec = wideSec + gdpProjSec + gdpRecSec + mqaProjSec + idxSec + mqaAttnSec + denseSec + moeSec + lmSec + commSec + mtpSec;
  return {
    seconds: totalSec, workspace, effQ,
    times: {
      gdp: gdpProjSec + gdpRecSec,
      sparseMqa: mqaProjSec + idxSec + mqaAttnSec,
      moe: moeSec, dense: denseSec + wideSec + lmSec,
      comm: commSec + epCommSec, mtp: mtpSec
    }
  };
}

function calculatePDSimulation(cfg) {
  const m = getModel(cfg.modelId);
  const errors = [];
  if (!Number.isSafeInteger(cfg.input) || cfg.input < 1 || cfg.input > m.maxContext) errors.push(`input 需为 1–${m.maxContext} 的整数。`);
  if (!Number.isSafeInteger(cfg.output) || cfg.output < 1) errors.push('output 需为正整数。');
  if (!Number.isFinite(cfg.ttft) || cfg.ttft <= 0) errors.push('TTFT SLO 上限需大于 0。');
  if (!Number.isFinite(cfg.tpot) || cfg.tpot <= 0) errors.push('TPOT SLO 上限需大于 0。');
  if (cfg.itlLimit != null && (!Number.isFinite(cfg.itlLimit) || cfg.itlLimit <= 0)) errors.push('ITL SLO 上限需大于 0。');
  if (!Number.isFinite(cfg.acceptRatio) || cfg.acceptRatio < 1 || cfg.acceptRatio > 4) errors.push('MTP-3 平均接受步长需在 [1, 4]。');
  if (cfg.apcHitRate != null && (!Number.isFinite(cfg.apcHitRate) || cfg.apcHitRate < 0 || cfg.apcHitRate > 100)) errors.push('APC 命中率需在 [0, 100]%。');
  if (errors.length) return { valid: false, errors };

  function scanStage(phase) {
    const st = cfg[phase];
    const hw = getDevice(st.hw);
    const pcp = st.pcp || 1;
    const world = st.nodes * hw.ranksPerNode;
    if (!Number.isSafeInteger(st.nodes) || st.nodes < 1) return { valid: false, errors: [`${phase.toUpperCase()} 节点数需为正整数。`] };
    if (world % (st.tp * pcp) !== 0) return { valid: false, errors: [`${phase.toUpperCase()} 总卡数 (${world}) 必须被 TP×PCP (${st.tp * pcp}) 整除。`] };
    const dp = world / (st.tp * pcp);
    const mem = calculateRankMemory({
      modelId: cfg.modelId, dp, tp: st.tp, ep: st.ep, pcp,
      totalGiB: hw.usableGiB || hw.memoryGiB, util: cfg.util, reserveGiB: cfg.reserveGiB,
      sp: cfg.sp, casts: true, includeMtp: cfg.decodeMode === 'mtp', includeVision: cfg.includeVision,
      kvDtype: cfg.kvDtype, ssmDtype: cfg.ssmDtype
    });
    if (!mem.valid) return { valid: false, errors: mem.errors };

    if (phase === 'd' && cfg.output === 1) {
      return { valid: true, notApplicable: true, config: { ...st, dp, pcp, world }, hw, memory: mem, results: [], feasible: [], best: null, stopReason: 'O=1 无需 Decode' };
    }

    const results = [];
    let firstMemoryRejected = null;
    let stopReason = 'Scan Limit';
    const maxB = phase === 'p' ? (cfg.maxP || 16) : (cfg.maxD || 128);
    const sharedRate = phase === 'd' && cfg.dPrefixLayout === 'shared' ? 1 : 0;
    const sloMode = cfg.dSloMode || 'both';
    const itlLimit = cfg.itlLimit || 0.1;

    for (let b = 1; b <= maxB; b++) {
      const totalSeqTokens = cfg.input + (phase === 'd' ? cfg.output - 1 : 0);
      const sharedBlocks = Math.floor(Math.floor(cfg.input * sharedRate) / mem.blockTokens);
      const perReqBlocks = Math.ceil(totalSeqTokens / mem.blockTokens);
      const totalBlocks = sharedBlocks + b * (perReqBlocks - sharedBlocks);
      const kvBytes = totalBlocks * mem.poolBytes;
      const gdpStateBytes = b * mem.gdpStatePerReq;

      let duration = 0, itlSeconds = 0, tpotSeconds = 0, workspace = 0, times = null;
      if (phase === 'p') {
        const f = forwardCost(cfg, { ...st, dp, pcp }, b, cfg.input, 0, 'prefill');
        duration = f.seconds; workspace = f.workspace; times = f.times;
      } else {
        const decodeTokens = cfg.output - 1;
        const isMtp = cfg.decodeMode === 'mtp' && decodeTokens >= 2;
        const q = isMtp ? Math.min(1 + m.mtpDepth, decodeTokens) : 1;
        const r = isMtp ? Math.min(cfg.acceptRatio, decodeTokens) : 1;
        if (!isMtp && decodeTokens <= 64) {
          // Exact token-by-token integration (0 relative error for O=1..65!)
          let sumSec = 0;
          for (let step = 0; step < decodeTokens; step++) {
            const f = forwardCost(cfg, { ...st, dp, pcp }, b, 1, cfg.input + step, 'decode');
            sumSec += f.seconds; workspace = Math.max(workspace, f.workspace); times = f.times;
          }
          duration = sumSec;
          itlSeconds = sumSec / decodeTokens;
          tpotSeconds = itlSeconds;
        } else {
          // 16-segment composite Simpson integration for large decodeTokens
          const nSeg = 8;
          const span = Math.max(0, decodeTokens - q);
          let accSec = 0;
          for (let i = 0; i <= nSeg; i++) {
            const w = (i === 0 || i === nSeg) ? 1 : (i % 2 === 1 ? 4 : 2);
            const f = forwardCost(cfg, { ...st, dp, pcp }, b, q, cfg.input + (span * i) / nSeg, 'decode');
            accSec += f.seconds * (w / (3 * nSeg));
            workspace = Math.max(workspace, f.workspace);
            if (i === nSeg / 2) times = f.times;
          }
          itlSeconds = accSec;
          tpotSeconds = itlSeconds / r;
          duration = decodeTokens * tpotSeconds;
        }
      }
      const peakBytes = mem.weightBytes + mem.reserveBytes + kvBytes + gdpStateBytes + workspace;
      const memoryFeasible = peakBytes <= mem.limitBytes;
      const tpotOk = tpotSeconds <= cfg.tpot;
      const itlOk = itlSeconds <= itlLimit;
      const latencyFeasible = phase === 'p' ? duration <= cfg.ttft : (sloMode === 'tpot' ? tpotOk : sloMode === 'itl' ? itlOk : (tpotOk && itlOk));
      const row = {
        batch: b, qps: (dp * b) / duration, tokPerSec: phase === 'd' ? (dp * b) / tpotSeconds : (dp * b * cfg.input) / duration,
        duration, itlSeconds, tpotSeconds, kvBytes, gdpStateBytes, workspace, peakBytes,
        memoryFeasible, latencyFeasible, feasible: memoryFeasible && latencyFeasible, times
      };
      if (!memoryFeasible) { firstMemoryRejected = row; stopReason = 'Model HBM Limit'; break; }
      results.push(row);
      if (!latencyFeasible && results.length >= 2 && results[results.length - 2].latencyFeasible) stopReason = 'Latency SLO';
    }
    const feasible = results.filter(r => r.feasible);
    const best = feasible.slice().sort((a, b) => b.qps - a.qps)[0] || null;
    if (!best && results.length && !firstMemoryRejected) stopReason = 'Latency SLO';
    return { valid: true, notApplicable: false, config: { ...st, dp, pcp, world }, hw, memory: mem, results, feasible, best, firstMemoryRejected, stopReason };
  }

  const p = scanStage('p'), d = scanStage('d');
  if (!p.valid || !d.valid) return { valid: false, errors: [...(p.errors || []), ...(d.errors || [])] };
  return { valid: true, config: cfg, p, d };
}

/* ==================== TAB 1: OPERATOR BLOCK DIAGRAM & DATAFLOW ==================== */
const OP_COLORS = {
  embed: '#36d8d2', wide: '#58aaff', gdp: '#58aaff', sparse: '#a77bff',
  moe: '#ffc066', dense: '#e0a958', comm: '#62d993', mtp: '#ff73aa', norm: '#7ab0cc'
};

function buildOpGraph(modelId, view, phase) {
  const m = getModel(modelId);
  const T = phase === 'prefill' ? 'S' : 'B·q';
  const D = m.hiddenSize;
  const L = m.expertLatentDim;
  const H = m.numAttentionHeads;
  const G = m.gdpVHeads;
  const E = m.routedExperts;
  const EH = m.expertHiddenDim;
  const linDt = m.mxfp8Linears ? 'MXFP8' : 'BF16';
  const srcBase = 'https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/models/mistral/mistral_large5/nvidia/';

  if (view === 'macro') {
    return {
      nodes: [
        { id:'emb', x:30, y:120, w:170, h:76, cat:'embed', title:'VocabParallelEmb', sub:`[${T}, ${D}] BF16`, tag:'TP切分',
          in:['input_ids [T] (text+Pixtral)'], out:[`3-Stream Init [${T}, 3·${D}]`],
          weights:[`tok_embeddings: [${m.vocabSize}, ${D}] BF16 (${fmtGiB(m.vocabSize*D*2)})`],
          formula:'residual_streams = repeat(embed(ids), 3)', src:srcBase+'model.py#L636-L640' },
        { id:'wres', x:245, y:120, w:180, h:76, cat:'wide', title:'3-Stream WideRes', sub:`[${T}, 3×${D}]`, tag:'Fused Read+Norm',
          in:[`streams [${T}, 3, ${D}]`, `update [${T}, ${D}]`], out:[`mixer_in [${T}, ${D}]`, `shortcut_in [${T}, ${D}]`],
          weights:[`read/write/retention logits [3] × ${m.blocks+m.nDenseFfn+m.nMoe}`],
          formula:'x_s ← x_s·(1−0.1·σ(−r_s)) + u·2σ(w_s); y = RMSNorm(Σ σ(a_s)·x_s)', src:srcBase+'wide_residual.py#L141-L160' },
        { id:'m_dense', x:470, y:35, w:210, h:76, cat:'dense', title:`M- 首尾稠密块 ×4`, sub:`GDP + ClampedReLU²`, tag:`${linDt} FFN`,
          in:[`normed [${T}, ${D}]`], out:[`Δ_attn + Δ_ffn [${T}, ${D}]`],
          weights:[`4× GDP BF16 + 4× FFN(w1/w2 [${m.denseIntermediate},${D}]) ${linDt}`],
          formula:'M-(L0,L1) 位于最前, M-(L_end-1,L_end) 位于最后; 无 w3 门控', src:srcBase+'mlp.py#L72-L109' },
        { id:'m_only', x:470, y:155, w:210, h:76, cat:'gdp', title:`M 纯线性块 ×${m.nMixerOnly}`, sub:`GDP (n_h=3) 无 FFN`, tag:'紧邻 *E 之前',
          in:[`normed [${T}, ${D}]`, `H_state [${G}/TP,64,128]`], out:[`Δ_gdp [${T}, ${D}]`, `H_state' FP32`],
          weights:[`${m.nMixerOnly}× GDP (wqkv_gate/o_proj/conv1d/decay) BF16`],
          formula:'S_t = exp(g_t)·S_{t-1} + Σ_{j=1..3} β_j(v_j − S·k_j)k_jᵀ', src:srcBase+'gdp.py#L643-L756' },
        { id:'star_e', x:730, y:35, w:225, h:76, cat:'sparse', title:`*E 稀疏注意+MoE ×${m.nSparseMqa}`, sub:`MQA(${H}:1)+DSA+MoE`, tag:'TopK=2048',
          in:[`normed [${T}, ${D}]`, `shortcut [${T}, ${D}]`, `KV_FP8(528B)+Idx(132B)`], out:[`Δ_mqa + Δ_moe [${T}, ${D}]`],
          weights:[`${m.nSparseMqa}× SparseMQA(${linDt}) + Indexer + 512×MXFP4 MoE`],
          formula:'Lightning Indexer(FP8) 选 Top-2048 → NoPE Sparse MQA → Shortcut MoE', src:srcBase+'sparse_mqa.py#L718-L805' },
        { id:'me_blk', x:730, y:155, w:225, h:76, cat:'moe', title:`ME 线性+MoE块 ×${m.nMoe-m.nSparseMqa}`, sub:`GDP + Latent MoE`, tag:`512E Top10 MXFP4`,
          in:[`normed [${T}, ${D}]`, `shortcut [${T}, ${D}]`], out:[`Δ_gdp + Δ_routed + Δ_shared`],
          weights:[`${m.nMoe-m.nSparseMqa}× GDP(BF16) + Latent(${D}↔${L}) + 512×MXFP4`],
          formula:'Routed 读 Mixer 前宽残差 Shortcut; Shared 读 Mixer 后宽残差', src:srcBase+'moe.py#L282-L304' },
        { id:'comm', x:1005, y:95, w:175, h:76, cat:'comm', title:'UB 2.0 集合通信', sub:`TP AR / SP AG+RS / EP`, tag:'2 TB/s Bidir',
          in:[`partial [${T}, ${D}]`, `latent [${T}·10, ${L}]`], out:[`synced [${T}, ${D}]`],
          weights:['EP AllToAll 仅搬运 Latent 维度 ('+L+'), 较原维压缩 '+Math.round(D/L)+'×!'],
          formula:'TP≤8 整除 MQA('+H+')与GDP('+G+'); EP 切分 512 专家 (w=8/16/32/64)', src:srcBase+'sp_residual.py#L1-L60' },
        { id:'lm', x:1225, y:35, w:175, h:76, cat:'embed', title:'Readout + LM Head', sub:`[${phase==='prefill'?'B':'T'}, ${m.vocabSize}]`, tag:'FP32 Logits',
          in:[`streams [${T}, 3·${D}]`], out:[`logits [${phase==='prefill'?'B':'T'}, 262k] FP32`],
          weights:[`output.weight: [${m.vocabSize}, ${D}] BF16 (${fmtGiB(m.vocabSize*D*2)})`],
          formula:'unemb_logits_in_fp32=true; 与 tok_embeddings 不共享权重', src:srcBase+'model.py#L780-L791' },
        { id:'mtp', x:1225, y:155, w:175, h:76, cat:'mtp', title:'MTP-1 投机草稿 ×3', sub:`1物理层复用 depth=3`, tag:m.mtpShortcutMoe?'Shortcut=On':'Shortcut=Off',
          in:[`norm_h(h) || norm_e(emb) [${T}, 2·${D}]`], out:[`3× draft tokens (单残差流)`],
          weights:[`1× SparseMQA(BF16 KV) + 512×MXFP4 MoE (${fmtGiB(m.weightComponents.filter(c=>c.group==='mtp').reduce((a,b)=>a+b.runtimeBytes,0))})`],
          formula:'mtp_linear([norm_e(e), norm_h(h)]) → 1×(*E) → 复用主模型 LM Head', src:srcBase+'mtp.py#L117-L190' }
      ],
      edges: [
        ['emb','wres',`[${T},3·${D}]`,'cyan'], ['wres','m_dense',`[${T},${D}]`,'blue'],
        ['wres','m_only',`[${T},${D}]`,'blue'], ['m_dense','star_e',`3-Stream`,'amber'],
        ['m_only','star_e',`紧邻进入 *E`,'violet'], ['m_only','me_blk',`3-Stream`,'blue'],
        ['star_e','comm',`TP/EP`,'green'], ['me_blk','comm',`TP/EP`,'green'],
        ['comm','lm',`Readout`,'cyan'], ['lm','mtp',`Decode MTP`,'pink']
      ]
    };
  }

  if (view === 'gdp') {
    const qd = m.gdpQkHeads * m.gdpQkDim;
    const kd = qd * m.gdpHouseholder;
    const vd = m.gdpVHeads * m.gdpVDim * m.gdpHouseholder;
    const od = m.gdpVHeads * m.gdpVDim;
    return {
      nodes: [
        { id:'g_in', x:30, y:100, w:175, h:78, cat:'wide', title:'WideRead+RMSNorm', sub:`[${T}, ${D}] BF16`, tag:'Fused Kernel',
          in:[`3-Stream [${T}, 3·${D}]`], out:[`normed [${T}, ${D}]`], weights:['input_layernorm ['+D+'] BF16'],
          formula:'h = RMSNorm(Σ σ(a_s)·stream_s)', src:srcBase+'wide_residual.py#L81-L160' },
        { id:'g_qkv', x:250, y:40, w:215, h:78, cat:'gdp', title:'wqkv_gate (Merged)', sub:`[${T}, (${qd}+${kd}+${vd}+${od})/TP]`, tag:'BF16 ColTP',
          in:[`normed [${T}, ${D}]`], out:[`q[${qd}/TP] k[${kd}/TP]`, `v[${vd}/TP] gate[${od}/TP]`],
          weights:[`wqkv_gate BF16 (${m.nGdp}L 总计 ${fmtGiB(m.weightComponents.find(c=>c.id==='gdp_linear_attn').runtimeBytes)})`],
          formula:'单次 GEMM 产出 Q、3×K、3×V 与 Mamba2 output_gate', src:srcBase+'gdp.py#L690-L696' },
        { id:'g_db', x:250, y:165, w:215, h:78, cat:'norm', title:'w_decay_beta + log_g', sub:`g[${G}/TP] β[3·${G}/TP]`, tag:'FP32 A_log/dt',
          in:[`normed [${T}, ${D}]`], out:[`log_decay g`, `β=σ(beta_logits) FP32`],
          weights:['w_decay/w_beta BF16 + A_log/dt_bias FP32 (runtime 升精度)'],
          formula:'g = -exp(A_log)·softplus(decay + dt_bias); β = sigmoid(beta)', src:srcBase+'gdp.py#L700-L745' },
        { id:'g_conv', x:515, y:40, w:205, h:78, cat:'gdp', title:'Causal Conv1d (k=4)', sub:`conv_dim=${qd+kd+vd}/TP`, tag:'BF16 State',
          in:[`q,k,v [${T}, ${qd+kd+vd}/TP]`, `conv_state [k-1+spec]`], out:[`q',k',v' + SiLU + L2Norm`],
          weights:[`conv1d [${qd+kd+vd}, 4] BF16 (TP切分)`],
          formula:'Depthwise causal conv1d (kernel=4), 状态保留 3+num_spec 行', src:srcBase+'gdp.py#L733-L739' },
        { id:'g_rec', x:770, y:100, w:235, h:82, cat:'gdp', title:'Gated DeltaProduct (n_h=3)', sub:`H: [${G}/TP, 64, 128] FP32`, tag:'3步 Householder',
          in:[`q'[${G}/TP,128]`, `k'[${G}/TP,3,128] v'[${G}/TP,3,64]`, `H_prev FP32`], out:[`y [${T}, ${G}/TP, 64]`, `H_next FP32`],
          weights:[`无权重; 每 req 状态 ${(m.gdpVHeads*64*128*4/MiB).toFixed(2)} MiB/L/TP`],
          formula:'每 token 连续执行 3 次秩-1 Householder Delta 更新, 长度无关 O(1) 状态', src:srcBase+'gdp.py#L169-L203' },
        { id:'g_onorm', x:1055, y:100, w:175, h:78, cat:'norm', title:'RMSNormGated', sub:`group=64, SiLU(gate)`, tag:'Mamba2 Gate',
          in:[`y [${T}, ${od}/TP]`, `gate [${T}, ${od}/TP]`], out:[`gated [${T}, ${od}/TP]`],
          weights:[`o_norm [${od}/TP] BF16`],
          formula:'out = RMSNorm_g64(y) · SiLU(gate)', src:srcBase+'gdp.py#L746-L755' },
        { id:'g_oproj', x:1275, y:100, w:170, h:78, cat:'comm', title:'o_proj + TP AR', sub:`[${T}, ${D}] BF16`, tag:'RowTP→WideRes',
          in:[`gated [${T}, ${od}/TP]`], out:[`Δ_gdp [${T}, ${D}]`],
          weights:[`o_proj [${D}, ${od}/TP] BF16`],
          formula:'RowParallelLinear + AllReduce (或 SP ReduceScatter) 写回 3-Stream', src:srcBase+'gdp.py#L721-L729' }
      ],
      edges: [
        ['g_in','g_qkv',`[${T},${D}]`,'blue'], ['g_in','g_db',`[${T},${D}]`,'blue'],
        ['g_qkv','g_conv',`q,k,v`,'blue'], ['g_conv','g_rec',`3×(k,v)`,'cyan'],
        ['g_db','g_rec',`g,β FP32`,'amber'], ['g_rec','g_onorm',`[${T},${od}/TP]`,'blue'],
        ['g_qkv','g_onorm',`gate`,'violet'], ['g_onorm','g_oproj',`[${T},${od}/TP]`,'green']
      ]
    };
  }

  if (view === 'sparse') {
    return {
      nodes: [
        { id:'s_in', x:30, y:100, w:170, h:78, cat:'wide', title:'WideRead+Norm', sub:`[${T}, ${D}]`, tag:'NoPE 无需RoPE',
          in:[`3-Stream [${T}, 3·${D}]`], out:[`normed [${T}, ${D}]`], weights:['input_layernorm ['+D+']'],
          formula:'Mistral 5 Sparse MQA 与 Indexer 均采用 NoPE (rope_head_dim=0)', src:srcBase+'sparse_mqa.py#L718-L760' },
        { id:'s_idxp', x:250, y:35, w:215, h:78, cat:'sparse', title:'Indexer Q/K/W Proj', sub:`Q[${m.indexerHeads}×128] K[128]`, tag:`wq_b ${linDt}`,
          in:[`normed [${T}, ${D}]`], out:[`q_fp8[${m.indexerHeads},128]`, `k_cache(132B) w[${m.indexerHeads}]`],
          weights:[`q_input_norm + wq_b(${linDt}, Rep) + wk_weights_proj(BF16, Rep)`],
          formula:'k_cache 写入 [K_fp8(128B) | UE8M0/FP32 scale(4B)] = 132 B/tok', src:srcBase+'indexer.py#L570-L684' },
        { id:'s_topk', x:515, y:35, w:215, h:78, cat:'sparse', title:'Lightning Indexer', sub:`FP8 MQA → Top-2048`, tag:'O(ctx) 轻量扫描',
          in:[`q_fp8`, `indexer_k_cache [ctx,132B]`], out:[`topk_indices [${T}, 2048] i32`],
          weights:['无权重; 读取全前缀 FP8 Indexer K 缓存 (每层仅 132 B/tok)'],
          formula:'score_j = Σ_h w_h · ReLU(q_h · k_j); 选 Top-2048 写入共享缓冲', src:srcBase+'indexer.py#L644-L683' },
        { id:'s_qkv', x:250, y:165, w:215, h:78, cat:'sparse', title:'qkv_proj (MQA)', sub:`Q[${H}/TP×256] KV[1×256]`, tag:`${linDt} KV复制`,
          in:[`normed [${T}, ${D}]`], out:[`Q [${T},${H}/TP,256]`, `K,V [${T},1,256]`],
          weights:[`wq [${H}·256,${D}]/TP (${linDt}); wk,wv [256,${D}] Rep`],
          formula:'n_kv_heads=1 (纯 MQA); KV 写入 528B FP8 行 [K256|V256|4×FP32]', src:srcBase+'sparse_mqa_fp8_cache.py#L1-L67' },
        { id:'s_attn', x:780, y:100, w:235, h:82, cat:'sparse', title:'Sparse MQA Attention', sub:`仅读 Top-2048 KV`, tag:'O(2048) 恒定访存',
          in:[`Q [${T},${H}/TP,256]`, `topk_indices [2048]`, `KV_cache [2048,528B]`], out:[`attn_out [${T},${H}/TP,256]`],
          weights:['每层每 token 仅 528 B (FP8) 或 1024 B (BF16), 1M 上下文仅读 2048 槽'],
          formula:'Softmax(Q · K_{topk}ᵀ / √256) · V_{topk} (仅对稀疏选出索引计算)', src:srcBase+'sparse_mqa.py#L438-L560' },
        { id:'s_o', x:1065, y:100, w:195, h:78, cat:'comm', title:'o_proj + TP AR', sub:`[${T}, ${D}] ${linDt}`, tag:'RowTP→WideRes',
          in:[`attn_out [${T},${H}/TP·256]`], out:[`Δ_mqa [${T}, ${D}]`],
          weights:[`wo [${D}, ${H}·256/TP] (${linDt})`],
          formula:'RowParallelLinear + AllReduce 写回 3-Stream Wide Residual', src:srcBase+'sparse_mqa.py#L760-L805' }
      ],
      edges: [
        ['s_in','s_idxp',`[${T},${D}]`,'violet'], ['s_idxp','s_topk',`q_fp8, w`,'violet'],
        ['s_in','s_qkv',`[${T},${D}]`,'blue'], ['s_topk','s_attn',`topk[2048]`,'amber'],
        ['s_qkv','s_attn',`Q + KV528B`,'violet'], ['s_attn','s_o',`[${T},${H}/TP·256]`,'green']
      ]
    };
  }

  // Latent Shortcut MoE (+ MTP option)
  return {
    nodes: [
      { id:'m_sc', x:30, y:35, w:185, h:78, cat:'wide', title:'Shortcut Read+Norm', sub:`Mixer前 3-Stream`, tag:'并行解耦!',
        in:[`pre-mixer streams [${T}, 3·${D}]`], out:[`shortcut [${T}, ${D}]`],
        weights:['shortcut_moe_reader [3] + shortcut_norm ['+D+']'],
        formula:'Routed 支路直接读取 Mixer 之前的宽残差, 实现 Mixer 与路由解耦', src:srcBase+'model.py#L376-L384' },
      { id:'m_post', x:30, y:165, w:185, h:78, cat:'wide', title:'Post-Attn Read+Norm', sub:`Mixer后 3-Stream`, tag:'Shared 输入',
        in:[`post-mixer streams [${T}, 3·${D}]`], out:[`ffn_in [${T}, ${D}]`],
        weights:['post_attention_layernorm ['+D+']'],
        formula:'Shared Expert 读取经过 Mixer 更新后的宽残差', src:srcBase+'model.py#L450-L482' },
      { id:'m_gate', x:260, y:15, w:195, h:72, cat:'moe', title:'Gate + Sigmoid Top10', sub:`512E, scale=${m.routedScale}`, tag:`bias=${m.routerBiasSpace}`,
        in:[`shortcut [${T}, ${D}]`], out:[`topk_ids[${T},10]`, `topk_w[${T},10] FP32`],
        weights:[`gate [${E},${D}] BF16(FP32算) + router_biases [${E}] FP32`],
        formula:'keys = '+ (m.routerBiasSpace==='logit'?'logits+bias':'σ(logits)+bias') +'; w = norm(σ(logits_topk))×3.16', src:srcBase+'moe.py#L89-L176' },
      { id:'m_down', x:260, y:102, w:195, h:72, cat:'moe', title:'Latent Down Proj', sub:`${D} → ${L} (${Math.round(D/L)}×压缩)`, tag:'BF16 Rep',
        in:[`shortcut [${T}, ${D}]`], out:[`x_lat [${T}, ${L}]`],
        weights:[`routed_expert_down_proj [${L}, ${D}] BF16 (Rep)`],
        formula:'压缩至 Latent 空间, 大幅降低 EP AllToAll 流量与专家权重带宽!', src:srcBase+'moe.py#L221-L228' },
      { id:'m_exp', x:505, y:45, w:245, h:92, cat:'moe', title:'EP Dispatch → 512×MXFP4 → Combine', sub:`w1[${EH},${L}]→ReLU²→w2[${L},${EH}]`, tag:'无w3 · 2 PFLOPS',
        in:[`x_lat [${T}, ${L}]`, `topk_ids/w [10]`], out:[`routed_lat [${T}, ${L}]`],
        weights:[`${m.nMoe}L×512E MXFP4+UE8M0 (${fmtGiB(m.weightComponents.find(c=>c.id==='routed_experts').runtimeBytes)})`],
        formula:'y = w2(relu(16·tanh(w1(x)/16))²); EP AllToAll 仅传输 '+L+' 维!', src:srcBase+'moe.py#L254-L300' },
      { id:'m_up', x:800, y:55, w:195, h:78, cat:'moe', title:'Latent Norm + Up Proj', sub:`${L} → ${D} BF16`, tag:'Rep',
        in:[`routed_lat [${T}, ${L}]`], out:[`Δ_routed [${T}, ${D}]`],
        weights:[`routed_expert_norm [${L}] + routed_expert_up_proj [${D}, ${L}]`],
        formula:'Δ_routed = up_proj(RMSNorm(routed_lat))', src:srcBase+'moe.py#L301-L302' },
      { id:'m_sh', x:505, y:168, w:245, h:78, cat:'dense', title:'Dense Shared Expert', sub:`w1[${EH},${D}]→ReLU²→w2[${D},${EH}]`, tag:`${linDt} 多流并行`,
        in:[`ffn_in [${T}, ${D}]`], out:[`Δ_shared [${T}, ${D}]`],
        weights:[`shared_experts.w1/w2 (${linDt}, SP下复制/非SP下TP切分)`],
        formula:'与 Routed MoE 并行双流执行 (受芯片 Cube+HBM 资源总下界约束)', src:srcBase+'moe.py#L273-L304' },
      { id:'m_join', x:1045, y:105, w:200, h:80, cat:'comm', title:'WideRes Write + Sync', sub:`Δ_routed + Δ_shared`, tag:'写回 3-Stream',
        in:[`Δ_routed [${T},${D}]`, `Δ_shared [${T},${D}]`], out:[`new_streams [${T}, 3·${D}]`],
        weights:['TP AllReduce (仅对 Shared/Dense) + 融合写入下一块 Read'],
        formula:'streams ← ffn_wide_residual.write(streams, Δ_routed + Δ_shared)', src:srcBase+'model.py#L507-L528' }
    ],
    edges: [
      ['m_sc','m_gate',`[${T},${D}]`,'amber'], ['m_sc','m_down',`[${T},${D}]`,'amber'],
      ['m_gate','m_exp',`top10`,'amber'], ['m_down','m_exp',`[${T},${L}]`,'cyan'],
      ['m_exp','m_up',`[${T},${L}]`,'amber'], ['m_up','m_join',`Δ_routed`,'amber'],
      ['m_post','m_sh',`[${T},${D}]`,'blue'], ['m_sh','m_join',`Δ_shared`,'green']
    ]
  };
}

/* ==================== BROWSER UI CONTROLLERS ==================== */
const uiState = {
  modelId: 'nano', page: 'operators', opView: 'macro', opPhase: 'decode', selectedNode: null
};

function escHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderOperatorsTab() {
  const m = getModel(uiState.modelId);
  const other = getModel(uiState.modelId === 'nano' ? 'flash' : 'nano');
  const rib = document.getElementById('op-ribbon');
  if (rib) {
    rib.innerHTML = `
      <div class="card"><div class="muted">骨干参数 (含 MTP+Vision)</div>
        <div class="kpi">${(m.backboneParams / 1e9).toFixed(2)} B</div>
        <div class="sub mono">总 ${( (m.backboneParams+m.mtpParams+m.visionParams)/1e9).toFixed(2)}B · 对比 ${other.id.toUpperCase()} ${(other.backboneParams/1e9).toFixed(1)}B</div></div>
      <div class="card"><div class="muted">单 Token 激活参数</div>
        <div class="kpi cyan">${(m.activeParams / 1e9).toFixed(2)} B</div>
        <div class="sub mono">占比 ${((m.activeParams/m.backboneParams)*100).toFixed(1)}% · ${m.expertsPerToken}/${m.routedExperts} MXFP4 专家</div></div>
      <div class="card"><div class="muted">混合层拓扑 (Sublayers→Blocks)</div>
        <div class="kpi" style="color:var(--blue)">${m.sublayers} → ${m.blocks}</div>
        <div class="sub mono">${m.nGdp} GDP + ${m.nSparseMqa} SparseMQA · ${m.nMoe} MoE + ${m.nDenseFfn} Dense</div></div>
      <div class="card"><div class="muted">线性层精度 / 上下文 / MTP</div>
        <div class="kpi green">${m.mxfp8Linears ? 'MXFP4+MXFP8' : 'MXFP4+BF16'}</div>
        <div class="sub mono">1M ctx · 3-Stream WideRes · Depth-${m.mtpDepth} MTP</div></div>`;
  }

  const graph = buildOpGraph(uiState.modelId, uiState.opView, uiState.opPhase);
  if (!uiState.selectedNode || !graph.nodes.some(n => n.id === uiState.selectedNode)) {
    uiState.selectedNode = graph.nodes[0].id;
  }
  const nodeMap = Object.fromEntries(graph.nodes.map(n => [n.id, n]));
  const neighbors = new Set([uiState.selectedNode]);
  for (const [a, b] of graph.edges) {
    if (a === uiState.selectedNode) neighbors.add(b);
    if (b === uiState.selectedNode) neighbors.add(a);
  }

  const colorHex = { cyan:'#36d8d2', blue:'#58aaff', violet:'#a77bff', amber:'#ffc066', pink:'#ff73aa', green:'#62d993' };
  let svg = `<svg viewBox="0 0 1480 275" id="op-graph-svg"><defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0,1 L9,5 L0,9 z" fill="#8ea7b9"/></marker></defs>`;

  for (const [aId, bId, label, col] of graph.edges) {
    const a = nodeMap[aId], b = nodeMap[bId];
    if (!a || !b) continue;
    const x1 = a.x + a.w, y1 = a.y + a.h / 2;
    const x2 = b.x, y2 = b.y + b.h / 2;
    const mx = (x1 + x2) / 2;
    const d = Math.abs(y1 - y2) < 4 ? `M${x1},${y1} L${x2},${y2}` : `M${x1},${y1} L${mx},${y1} L${mx},${y2} L${x2},${y2}`;
    const dim = (aId !== uiState.selectedNode && bId !== uiState.selectedNode) ? ' dim' : '';
    const stroke = colorHex[col] || '#58aaff';
    svg += `<path class="df-halo${dim}" d="${d}"/>`;
    svg += `<path class="df-wire${dim}" d="${d}" stroke="${stroke}" marker-end="url(#arr)"/>`;
    if (label) {
      const lx = mx, ly = Math.abs(y1 - y2) < 4 ? y1 - 7 : (y1 + y2) / 2 - 4;
      svg += `<text x="${lx}" y="${ly}" text-anchor="middle" font-size="10.5" fill="${stroke}" font-family="Consolas,monospace">${escHtml(label)}</text>`;
    }
  }

  for (const n of graph.nodes) {
    const c = OP_COLORS[n.cat] || '#58aaff';
    const cls = `df-node${n.id === uiState.selectedNode ? ' selected' : ''}${neighbors.has(n.id) ? '' : ' dim'}`;
    svg += `<g class="${cls}" data-node="${n.id}">
      <rect class="box" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" fill="#0c1a26" stroke="${c}"/>
      <rect x="${n.x}" y="${n.y}" width="${n.w}" height="4" rx="2" fill="${c}"/>
      <text x="${n.x + 10}" y="${n.y + 24}" font-size="12.5" font-weight="700" fill="#edf6fb">${escHtml(n.title)}</text>
      <text x="${n.x + 10}" y="${n.y + 44}" font-size="11" fill="#9fc2d8" font-family="Consolas,monospace">${escHtml(n.sub)}</text>
      <text x="${n.x + 10}" y="${n.y + 64}" font-size="10.5" fill="${c}">${escHtml(n.tag)}</text>
    </g>`;
  }
  svg += `</svg>`;
  const stage = document.getElementById('op-diagram-stage');
  if (stage) {
    stage.innerHTML = svg;
    stage.querySelectorAll('[data-node]').forEach(el => {
      el.addEventListener('click', () => { uiState.selectedNode = el.dataset.node; renderOperatorsTab(); });
    });
  }

  const sel = nodeMap[uiState.selectedNode];
  const det = document.getElementById('op-detail');
  if (det && sel) {
    det.innerHTML = `
      <div class="card"><h4>输入张量 (Inputs)</h4><ul class="mono">${sel.in.map(s=>`<li>${escHtml(s)}</li>`).join('')}</ul></div>
      <div class="card"><h4>输出张量 (Outputs)</h4><ul class="mono">${sel.out.map(s=>`<li>${escHtml(s)}</li>`).join('')}</ul></div>
      <div class="card"><h4>权重矩阵与切分 (Sharding)</h4><ul>${sel.weights.map(s=>`<li>${escHtml(s)}</li>`).join('')}</ul></div>
      <div class="card"><h4>公式与 vLLM 源码依据</h4>
        <div class="mono" style="color:var(--amber);line-height:1.45">${escHtml(sel.formula)}</div>
        <div class="sub" style="margin-top:6px"><a href="${sel.src}" target="_blank" rel="noopener" style="color:var(--green)">查看 vLLM PR #75326 源码行 →</a></div></div>`;
  }
}

function renderCacheTab() {
  const tp = Number(document.getElementById('cache-tp').value);
  const kvDtype = document.getElementById('cache-kv-dtype').value;
  const ssmDtype = document.getElementById('cache-ssm-dtype').value;
  const includeMtp = document.getElementById('cache-mtp').checked;
  const nano = calculateCacheProfile('nano', { tp, kvDtype, ssmDtype, includeMtp });
  const flash = calculateCacheProfile('flash', { tp, kvDtype, ssmDtype, includeMtp });
  const cur = uiState.modelId === 'nano' ? nano : flash;

  const kpis = document.getElementById('cache-kpis');
  kpis.innerHTML = `
    <div class="card"><div class="muted">Nano 每 token KV 斜率</div><div class="kpi cyan">${fmtInt(nano.kvBytesPerToken)} B</div>
      <div class="sub mono">${nano.gibPer1MTokens.toFixed(2)} GiB / 1M tokens · 8 MQA${includeMtp?'+1 MTP':''}</div></div>
    <div class="card"><div class="muted">Flash 每 token KV 斜率</div><div class="kpi">${fmtInt(flash.kvBytesPerToken)} B</div>
      <div class="sub mono">${flash.gibPer1MTokens.toFixed(2)} GiB / 1M tokens · 12 MQA${includeMtp?'+1 MTP':''}</div></div>
    <div class="card"><div class="muted">每请求固定 GDP 线性状态 (TP=${tp})</div><div class="kpi green">${fmtMiB(nano.gdpStatePerReq)} / ${fmtMiB(flash.gdpStatePerReq)}</div>
      <div class="sub mono">Nano(32L) vs Flash(40L) · 随序列长度 O(1) 恒定</div></div>
    <div class="card"><div class="muted">vLLM 混合页对齐块 (packed_hybrid)</div><div class="kpi pink">${nano.blockTokens} / ${flash.blockTokens} tok</div>
      <div class="sub mono">单块页池: ${fmtMiB(nano.poolBytes)} (Nano) · ${fmtMiB(flash.poolBytes)} (Flash)</div></div>`;

  const tbody = document.getElementById('cache-table-body');
  const rows = [
    ['Group A · Sparse MQA 主干 KV', 'TP 复制 (n_kv=1)', `${nano.mqaBytesPerTokPerLayer} B × 8L = ${fmtInt(nano.backboneMqaPerTok)} B/tok`, `${flash.mqaBytesPerTokPerLayer} B × 12L = ${fmtInt(flash.backboneMqaPerTok)} B/tok`, kvDtype==='fp8'?'[K256|V256|4×FP32] 528B':'[K512|V512] BF16'],
    ['Group B · DSA Lightning Indexer K', 'TP 复制 (head=128)', `${nano.idxBytesPerTokPerLayer} B × 8L = ${fmtInt(nano.backboneIdxPerTok)} B/tok`, `${flash.idxBytesPerTokPerLayer} B × 12L = ${fmtInt(flash.backboneIdxPerTok)} B/tok`, kvDtype==='fp8'?'[K128|scale4B] 132B':'BF16 256B'],
    ['Group A+B · MTP-1 草稿层 KV+Idx', includeMtp?'启用 (BF16 KV)':'已关闭', includeMtp?`${fmtInt(nano.mtpPerTok)} B/tok`:'0', includeMtp?`${fmtInt(flash.mtpPerTok)} B/tok`:'0', 'params.json: mtp.fp8_kv_cache=false'],
    ['Group C1 · GDP Conv1d 状态 (k=4)', `TP=${tp} 头切分`, `${fmtMiB(nano.gdpConvPerReq)} / req (32L, len=${nano.convLen})`, `${fmtMiB(flash.gdpConvPerReq)} / req (40L, len=${flash.convLen})`, 'BF16; 含 num_spec 回滚槽'],
    ['Group C2 · GDP 递归 H 状态 (64×128)', `TP=${tp} 头切分`, `${fmtMiB(nano.gdpSsmPerReq)} / req (32L, 24/${tp}h)`, `${fmtMiB(flash.gdpSsmPerReq)} / req (40L, 40/${tp}h)`, ssmDtype==='fp32'?'FP32 默认 (防递归漂移)':'BF16 降精度']
  ];
  tbody.innerHTML = rows.map(r => `<tr><td><b>${r[0]}</b></td><td class="mono">${r[1]}</td><td class="mono">${r[2]}</td><td class="mono">${r[3]}</td><td class="muted">${r[4]}</td></tr>`).join('');

  // Render Ascend 950PR vs 950DT 1M-context capacity comparison bars
  const capEl = document.getElementById('cache-950-bars');
  const setups = [
    { label:'Nano · 1×950PR (128G, TP1)', m:'nano', tp:1, ep:1, hw:'ascend-950pr-128g' },
    { label:'Nano · 1×950DT (144G, TP1)', m:'nano', tp:1, ep:1, hw:'ascend-950dt-144g' },
    { label:'Flash · 4×950PR (TP4, EP4)', m:'flash', tp:4, ep:4, hw:'ascend-950pr-128g' },
    { label:'Flash · 4×950DT (TP4, EP4)', m:'flash', tp:4, ep:4, hw:'ascend-950dt-144g' },
    { label:'Flash · 8×950DT (TP8, EP8)', m:'flash', tp:8, ep:8, hw:'ascend-950dt-144g' }
  ];
  capEl.innerHTML = setups.map(s => {
    const dev = getDevice(s.hw);
    const r = calculateRankMemory({ modelId:s.m, dp:1, tp:s.tp, ep:s.ep, totalGiB:dev.usableGiB, util:90, reserveGiB:6, sp:false, casts:true, includeMtp, includeVision:true, kvDtype, ssmDtype });
    const wPct = Math.min(100, (r.weightBytes / r.limitBytes) * 100);
    const kvPct = Math.max(0, Math.min(100 - wPct, (r.allocKvBytes / r.limitBytes) * 100));
    return `<div style="margin-bottom:8px">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px">
        <span><b>${s.label}</b></span>
        <span class="mono" style="color:var(--cyan)">权重 ${fmtGiB(r.weightBytes,1)} · KV余量 ${fmtGiB(r.kvBudget,1)} → <b>${(r.maxTokens/1e6).toFixed(2)}M tokens</b></span>
      </div>
      <div class="bar-track">
        <div class="bar-seg" style="width:${wPct.toFixed(1)}%;background:var(--amber)"></div>
        <div class="bar-seg" style="width:${kvPct.toFixed(1)}%;background:var(--cyan)"></div>
      </div></div>`;
  }).join('');
}

function renderWeightsTab() {
  const dev = getDevice(document.getElementById('w-hw').value);
  const baseCfg = {
    dp: Number(document.getElementById('w-dp').value),
    tp: Number(document.getElementById('w-tp').value),
    ep: Number(document.getElementById('w-ep').value),
    pcp: Number(document.getElementById('w-pcp').value),
    totalGiB: Number(document.getElementById('w-gib').value) || dev.usableGiB,
    util: Number(document.getElementById('w-util').value),
    reserveGiB: Number(document.getElementById('w-res').value),
    sp: document.getElementById('w-sp').checked,
    includeMtp: document.getElementById('w-mtp').checked,
    includeVision: document.getElementById('w-vis').checked,
    casts: document.getElementById('w-casts').checked,
    kvDtype: document.getElementById('w-kv').value
  };
  const rCur = calculateRankMemory({ ...baseCfg, modelId: uiState.modelId });
  const rNano = calculateRankMemory({ ...baseCfg, modelId: 'nano' });
  const rFlash = calculateRankMemory({ ...baseCfg, modelId: 'flash' });

  const errEl = document.getElementById('w-errors');
  if (!rCur.valid) {
    errEl.hidden = false; errEl.innerHTML = rCur.errors.map(escHtml).join('<br>'); return;
  }
  errEl.hidden = true;

  const cmp = document.getElementById('w-compare');
  const card = (label, r, accent) => r.valid ? `
    <div class="card"><div style="display:flex;justify-content:space-between"><b>${label}</b><span class="badge ${r.rawKvBudget>=0?'green':'bad'}">${r.rawKvBudget>=0?'可装下':'HBM 超限'}</span></div>
      <div class="kpi ${accent}" style="margin-top:4px">${fmtGiB(r.weightBytes)} <span style="font-size:12px;color:var(--muted)">/ rank</span></div>
      <div class="sub mono">可用上限 ${fmtGiB(r.limitBytes)} · KV余量 ${fmtGiB(r.kvBudget)} · ${fmtInt(r.blocks)} 块 (${(r.maxTokens/1e6).toFixed(2)}M tok)</div>
    </div>` : `<div class="card err-box">${label}: ${escHtml(r.errors[0])}</div>`;
  cmp.innerHTML = card('Mistral 5 Nano (95B-A7B)', rNano, 'cyan') + card('Mistral 5 Flash (422B-A24B)', rFlash, '');

  const tb = document.getElementById('w-table-body');
  tb.innerHTML = rCur.breakdown.map(c => `<tr>
    <td>${escHtml(c.title)}</td><td class="mono">${c.dtype}</td>
    <td class="num">${(c.params/1e9).toFixed(3)}B</td>
    <td class="num">${fmtGiB(c.diskBytes,3)}</td>
    <td class="num" style="color:var(--amber)">${fmtGiB(c.bytes,3)}</td>
    <td class="num">${((c.bytes/rCur.weightBytes)*100).toFixed(1)}%</td></tr>`).join('')
    + `<tr style="font-weight:700;background:#0d2132"><td>合计 (World=${rCur.world}, LocalE=${rCur.localMax})</td><td class="mono">Checkpoint Exact</td>
    <td class="num">${(rCur.breakdown.reduce((a,b)=>a+b.params,0)/1e9).toFixed(2)}B</td>
    <td class="num">${fmtGiB(rCur.diskBytes,3)}</td><td class="num" style="color:var(--cyan)">${fmtGiB(rCur.weightBytes,3)}</td><td class="num">100.0%</td></tr>`;
}

function renderFrontierSvg(resP, resD, cfg) {
  const mkChart = (title, stage, xFn, xLabel, sloVal, color) => {
    const W = 500, H = 195, padL = 52, padR = 16, padT = 24, padB = 30;
    const pts = stage.results || [];
    if (stage.notApplicable) {
      return `<svg viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" rx="7" fill="#08131e" stroke="#29445a"/>
        <text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#8ea7b9" font-size="13">${escHtml(title)} · O=1 无需 Decode</text></svg>`;
    }
    if (!pts.length) {
      return `<svg viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" rx="7" fill="#08131e" stroke="#29445a"/>
        <text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#ff8c8c" font-size="12.5">${escHtml(title)} · 无可行 Batch (${escHtml(stage.stopReason)})</text></svg>`;
    }
    const maxX = Math.max(sloVal * 1.15, ...pts.map(xFn)) * 1.05;
    const maxY = Math.max(1e-6, ...pts.map(r => r.qps)) * 1.15;
    const sx = v => padL + (v / maxX) * (W - padL - padR);
    const sy = v => H - padB - (v / maxY) * (H - padT - padB);
    const poly = pts.map(r => `${sx(xFn(r)).toFixed(1)},${sy(r.qps).toFixed(1)}`).join(' ');
    const sloX = sx(sloVal);
    const best = stage.best;
    return `<svg viewBox="0 0 ${W} ${H}">
      <rect width="${W}" height="${H}" rx="7" fill="#08131e" stroke="#29445a"/>
      <text x="${padL}" y="16" font-size="11.5" font-weight="700" fill="#edf6fb">${escHtml(title)}</text>
      <text x="${W-padR}" y="16" text-anchor="end" font-size="10.5" fill="#8ea7b9" font-family="Consolas,monospace">${escHtml(stage.stopReason)}</text>
      <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#31516a"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#31516a"/>
      <line x1="${sloX.toFixed(1)}" y1="${padT}" x2="${sloX.toFixed(1)}" y2="${H-padB}" stroke="#ffc066" stroke-dasharray="5 3"/>
      <text x="${Math.min(W-56, Math.max(padL+4, sloX+4)).toFixed(1)}" y="${padT+11}" font-size="10" fill="#ffc066" font-family="Consolas,monospace">SLO ${fmtNum(sloVal,1)}</text>
      <polyline fill="none" stroke="${color}" stroke-width="2.2" points="${poly}"/>
      ${pts.map(r => `<circle cx="${sx(xFn(r)).toFixed(1)}" cy="${sy(r.qps).toFixed(1)}" r="${best && best.batch===r.batch ? 5 : 2.5}" fill="${r.feasible ? color : '#ff8c8c'}"/>`).join('')}
      ${best ? `<text x="${Math.min(W-95, sx(xFn(best))+7).toFixed(1)}" y="${Math.max(padT+24, sy(best.qps)-6).toFixed(1)}" font-size="10.5" fill="#edf6fb" font-family="Consolas,monospace">★B=${best.batch} (${fmtNum(best.qps,2)} QPS)</text>` : ''}
      <text x="${W/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#8ea7b9">${escHtml(xLabel)}</text>
      <text x="12" y="${H/2}" transform="rotate(-90 12 ${H/2})" text-anchor="middle" font-size="10" fill="#8ea7b9">QPS</text>
    </svg>`;
  };
  return mkChart('Pure Prefill (950PR) · TTFT vs QPS', resP, r => r.duration, 'TTFT (s)', cfg.ttft, '#36d8d2')
       + mkChart('Pure Decode (950DT) · TPOT vs QPS', resD, r => r.tpotSeconds * 1000, 'TPOT (ms)', cfg.tpot * 1000, '#ff73aa');
}

function readPdCfg(modelId) {
  return {
    modelId,
    input: Number(document.getElementById('pd-in').value),
    output: Number(document.getElementById('pd-out').value),
    ttft: Number(document.getElementById('pd-ttft').value),
    tpot: Number(document.getElementById('pd-tpot').value) / 1000,
    itlLimit: Number(document.getElementById('pd-itl').value) / 1000,
    dSloMode: document.getElementById('pd-slo-mode').value,
    decodeMode: document.getElementById('pd-mode').value,
    acceptRatio: Number(document.getElementById('pd-accept').value),
    apcHitRate: Number(document.getElementById('pd-apc').value),
    dPrefixLayout: document.getElementById('pd-dprefix').value,
    kvDtype: document.getElementById('pd-kv').value,
    ssmDtype: 'fp32',
    fidelity: document.getElementById('pd-fid').value,
    util: 90, reserveGiB: 6, sp: document.getElementById('pd-sp').checked, includeVision: true,
    p: { hw: document.getElementById('pd-p-hw').value, nodes: Number(document.getElementById('pd-p-nodes').value), tp: Number(document.getElementById('pd-p-tp').value), ep: Number(document.getElementById('pd-p-ep').value), pcp: Number(document.getElementById('pd-p-pcp').value) },
    d: { hw: document.getElementById('pd-d-hw').value, nodes: Number(document.getElementById('pd-d-nodes').value), tp: Number(document.getElementById('pd-d-tp').value), ep: Number(document.getElementById('pd-d-ep').value), pcp: 1 },
    maxP: 32, maxD: 256
  };
}

let lastPdResult = null;
function renderPerformanceTab() {
  const cfg = readPdCfg(uiState.modelId);
  const res = calculatePDSimulation(cfg);
  lastPdResult = res;
  const errEl = document.getElementById('pd-errors');
  if (!res.valid) { errEl.hidden = false; errEl.innerHTML = res.errors.map(escHtml).join('<br>'); return; }
  errEl.hidden = true;

  const otherId = uiState.modelId === 'nano' ? 'flash' : 'nano';
  const resOther = calculatePDSimulation(readPdCfg(otherId));
  const bestP = res.p.best, bestD = res.d.best;
  const oBestP = resOther.valid ? resOther.p.best : null;
  const oBestD = resOther.valid ? resOther.d.best : null;

  document.getElementById('pd-kpis').innerHTML = `
    <div class="card"><div class="muted">Pure Prefill 最佳 QPS (${res.p.hw.sku})</div>
      <div class="kpi cyan">${bestP ? fmtNum(bestP.qps, 2) : '0.00'} <span style="font-size:12px">req/s</span></div>
      <div class="sub mono">${bestP ? `B=${bestP.batch} · TTFT ${fmtNum(bestP.duration,3)}s · ${fmtGiB(bestP.peakBytes,1)}` : res.p.stopReason}</div></div>
    <div class="card"><div class="muted">Pure Decode 最佳 QPS (${res.d.hw.sku})</div>
      <div class="kpi pink">${res.d.notApplicable ? '无需 Decode' : (bestD ? fmtNum(bestD.qps, 2) + ' req/s' : '0.00')}</div>
      <div class="sub mono">${res.d.notApplicable ? 'O=1 由 Prefill 产出首字' : (bestD ? `B=${bestD.batch} · TPOT ${fmtNum(bestD.tpotSeconds*1000,2)}ms · ITL ${fmtNum(bestD.itlSeconds*1000,1)}ms` : res.d.stopReason)}</div></div>
    <div class="card"><div class="muted">同配置对比 · ${otherId.toUpperCase()} 950</div>
      <div class="kpi">${oBestP ? fmtNum(oBestP.qps,2) : '—'} / ${resOther.valid && resOther.d.notApplicable ? 'N/A' : (oBestD ? fmtNum(oBestD.qps,2) : '—')}</div>
      <div class="sub mono">${resOther.valid ? `P QPS / D QPS · 权重 ${fmtGiB(resOther.p.memory.weightBytes,1)}/卡` : '当前拓扑不可用'}</div></div>`;

  document.getElementById('pd-charts').innerHTML = renderFrontierSvg(res.p, res.d, cfg);

  // Operator breakdown bar for best Decode (or Prefill)
  const sample = bestD || res.d.results[0] || bestP || res.p.results[0];
  const brk = document.getElementById('pd-breakdown');
  if (sample && sample.times) {
    const t = sample.times;
    const sum = t.gdp + t.sparseMqa + t.moe + t.dense + t.comm + t.mtp;
    const items = [
      ['GDP 线性', t.gdp, 'var(--blue)'], ['Sparse MQA+DSA', t.sparseMqa, 'var(--violet)'],
      ['Latent MoE', t.moe, 'var(--amber)'], ['Dense+WideRes+LM', t.dense, 'var(--cyan)'],
      ['UB 通信', t.comm, 'var(--green)'], ['MTP 草稿', t.mtp, 'var(--pink)']
    ];
    brk.innerHTML = `<div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:4px">
      <span><b>算子族耗时占比 (${bestD ? 'Decode B='+bestD.batch : 'Prefill'})</b></span>
      <span class="mono muted">${items.map(x=>`${x[0]} ${(x[1]/sum*100).toFixed(1)}%`).join(' · ')}</span></div>
      <div class="bar-track">${items.map(x=>`<div class="bar-seg" style="width:${(x[1]/sum*100).toFixed(1)}%;background:${x[2]}" title="${x[0]}"></div>`).join('')}</div>`;
  }

  // Candidate table (Decode preferred unless O=1)
  const rows = (res.d.notApplicable ? res.p.results : res.d.results).slice(0, 12);
  document.getElementById('pd-table-body').innerHTML = rows.map(r => `<tr>
    <td class="num">${r.batch}</td><td class="num" style="color:var(--cyan)">${fmtNum(r.qps,2)}</td>
    <td class="num">${res.d.notApplicable ? fmtNum(r.duration,3)+'s' : fmtNum(r.tpotSeconds*1000,2)+'ms'}</td>
    <td class="num">${res.d.notApplicable ? '—' : fmtNum(r.itlSeconds*1000,1)+'ms'}</td>
    <td class="num">${fmtGiB(r.kvBytes + r.gdpStateBytes, 2)}</td>
    <td class="num">${fmtGiB(r.peakBytes, 2)}</td>
    <td><span class="badge ${r.feasible?'green':'bad'}">${r.feasible?'可行':'超SLO'}</span></td></tr>`).join('');
}

function renderProvenanceTab() {
  const n = specData.models.nano, f = specData.models.flash;
  const diffRows = [
    ['Hugging Face 仓库 & SHA', `${n.repo} (${n.commitSha.slice(0,8)})`, `${f.repo} (${f.commitSha.slice(0,8)})`],
    ['骨干参数 / 单 Token 激活', `${(n.backboneParams/1e9).toFixed(2)}B / ${(n.activeParams/1e9).toFixed(2)}B`, `${(f.backboneParams/1e9).toFixed(2)}B / ${(f.activeParams/1e9).toFixed(2)}B`],
    ['MTP-1 + Pixtral Vision 参数', `${(n.mtpParams/1e9).toFixed(2)}B + ${(n.visionParams/1e9).toFixed(2)}B`, `${(f.mtpParams/1e9).toFixed(2)}B + ${(f.visionParams/1e9).toFixed(2)}B`],
    ['磁盘权重 vs 运行态权重 (TP1)', `${fmtGiB(n.totalDiskBytes)} → ${fmtGiB(n.totalRuntimeBytes)} (-1.33 GiB MXFP8)`, `${fmtGiB(f.totalDiskBytes)} → ${fmtGiB(f.totalRuntimeBytes)} (无 MXFP8)`],
    ['Sublayers → Decoder Blocks', `${n.sublayers} → ${n.blocks} (32 GDP + 8 SparseMQA)`, `${f.sublayers} → ${f.blocks} (40 GDP + 12 SparseMQA)`],
    ['FFN 拓扑分布', `4 Dense + 28 Latent MoE + 8 无FFN`, `4 Dense + 36 Latent MoE + 12 无FFN`],
    ['隐藏维 / Latent 维 / 专家中间维', `${n.hiddenSize} / ${n.expertLatentDim} (4×压缩) / ${n.expertHiddenDim}`, `${f.hiddenSize} / ${f.expertLatentDim} (3.67×压缩) / ${f.expertHiddenDim}`],
    ['GDP 头数 & 递归状态 (TP1, FP32)', `${n.gdpVHeads}h (d_k=128, d_v=64, n_h=3) · 30.19 MiB/req`, `${f.gdpVHeads}h (d_k=128, d_v=64, n_h=3) · 62.89 MiB/req`],
    ['Sparse MQA + DSA Indexer 头数', `16:1 MQA (d=256) + 4h Indexer (d=128, TopK=2048)`, `32:1 MQA (d=256) + 8h Indexer (d=128, TopK=2048)`],
    ['FP8 KV 斜率 (主干 / 含MTP)', `5,280 B/tok (4.92 GiB/1M) / 6,436 B/tok`, `7,920 B/tok (7.38 GiB/1M) / 9,076 B/tok`],
    ['路由器偏置空间 & MTP Shortcut', `router_bias_space="score" · mtp.shortcut_moe=true`, `router_bias_space="logit" · mtp.shortcut_moe=false`],
    ['合法 TP / EP 并行集合', `TP ∈ {1,2,4,8}; EP ∈ {1, world} (512 专家整除 2^k)`, `TP ∈ {1,2,4,8}; EP ∈ {1, world} (512 专家整除 2^k)`]
  ];
  document.getElementById('prov-diff-body').innerHTML = diffRows.map(r => `<tr><td><b>${r[0]}</b></td><td class="mono">${r[1]}</td><td class="mono">${r[2]}</td></tr>`).join('');
  document.getElementById('prov-hw-body').innerHTML = specData.devices.map(d => `<tr>
    <td><b>${escHtml(d.label)}</b></td><td class="num">${d.memoryGiB} / ${d.usableGiB} GiB</td>
    <td class="num">${d.memoryBandwidth/1e12} TB/s</td><td class="num">${d.bf16/1e12} / ${d.fp8/1e12} / ${d.mxfp4/1e12} T</td>
    <td class="num">${d.innerBandwidth/1e12} TB/s uni</td><td class="muted">${escHtml(d.note)}</td></tr>`).join('');
}

if (typeof window !== 'undefined' && typeof document !== 'undefined' && document.querySelectorAll) {
  const pages = ['operators', 'cache', 'weights', 'performance', 'provenance'];
  function showPage(id, pushHash = true) {
    if (!pages.includes(id)) id = 'operators';
    uiState.page = id;
    for (const p of pages) { const s = document.getElementById(p + '-page'); if (s) s.hidden = p !== id; }
    document.querySelectorAll('[data-page]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.page === id)));
    if (pushHash && typeof history !== 'undefined') history.replaceState(null, '', '#' + id);
    if (id === 'operators') renderOperatorsTab();
    else if (id === 'cache') renderCacheTab();
    else if (id === 'weights') renderWeightsTab();
    else if (id === 'performance') renderPerformanceTab();
    else if (id === 'provenance') renderProvenanceTab();
  }
  function renderCurrent() { showPage(uiState.page, false); }

  document.querySelectorAll('[data-page]').forEach(b => b.addEventListener('click', () => showPage(b.dataset.page)));
  document.getElementById('simulation-model').addEventListener('change', e => {
    uiState.modelId = e.target.value; uiState.selectedNode = null;
    if (uiState.modelId === 'flash') {
      document.getElementById('w-tp').value = '4'; document.getElementById('w-ep').value = '4';
      document.getElementById('pd-p-tp').value = '4'; document.getElementById('pd-p-ep').value = '8';
      document.getElementById('pd-d-tp').value = '4'; document.getElementById('pd-d-ep').value = '8';
    } else {
      document.getElementById('w-tp').value = '1'; document.getElementById('w-ep').value = '1';
      document.getElementById('pd-p-tp').value = '1'; document.getElementById('pd-p-ep').value = '8';
      document.getElementById('pd-d-tp').value = '1'; document.getElementById('pd-d-ep').value = '8';
    }
    renderCurrent();
  });
  document.querySelectorAll('[data-op-view]').forEach(b => b.addEventListener('click', () => {
    uiState.opView = b.dataset.opView; uiState.selectedNode = null;
    document.querySelectorAll('[data-op-view]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    renderOperatorsTab();
  }));
  document.querySelectorAll('[data-op-phase]').forEach(b => b.addEventListener('click', () => {
    uiState.opPhase = b.dataset.opPhase;
    document.querySelectorAll('[data-op-phase]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    renderOperatorsTab();
  }));
  ['cache-tp','cache-kv-dtype','cache-ssm-dtype','cache-mtp'].forEach(id => document.getElementById(id).addEventListener('change', renderCacheTab));
  ['w-hw','w-dp','w-tp','w-ep','w-pcp','w-gib','w-util','w-res','w-sp','w-mtp','w-vis','w-casts','w-kv'].forEach(id => {
    const el = document.getElementById(id);
    if (id === 'w-hw') el.addEventListener('change', () => { document.getElementById('w-gib').value = getDevice(el.value).usableGiB; renderWeightsTab(); });
    else el.addEventListener('change', renderWeightsTab);
  });
  ['pd-in','pd-out','pd-ttft','pd-tpot','pd-itl','pd-slo-mode','pd-mode','pd-accept','pd-apc','pd-dprefix','pd-kv','pd-fid','pd-sp','pd-p-hw','pd-p-nodes','pd-p-tp','pd-p-ep','pd-p-pcp','pd-d-hw','pd-d-nodes','pd-d-tp','pd-d-ep'].forEach(id => {
    document.getElementById(id).addEventListener('change', renderPerformanceTab);
  });
  document.getElementById('btn-symbols').addEventListener('click', () => document.getElementById('symbols-dialog').showModal());
  document.getElementById('btn-export-json').addEventListener('click', () => {
    if (!lastPdResult) renderPerformanceTab();
    const blob = new Blob([JSON.stringify(lastPdResult, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
    a.download = `mistral5_${uiState.modelId}_ascend950_pd.json`; a.click();
  });
  window.addEventListener('hashchange', () => showPage(location.hash.slice(1) || 'operators', false));
  showPage((typeof location !== 'undefined' ? location.hash.slice(1) : '') || 'operators', false);
}
