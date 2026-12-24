# DeepSeek-V4.1-Flash 系统建模口径与来源说明

## 1. 数据权威分级 (Epistemic Provenance)
- **Checkpoint Exact (`510,286,023,000 B`)**：基于 Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` (`314113f8a7`) 全部 48 个 `.safetensors` 分片二进制头部（96,085 个张量、114 种命名模式）逐字节对账，与 `model.safetensors.index.json` 中 `metadata.total_size` 零误差一致。
- **Code Audited**：算子拓扑、缓存槽位分配与并行约束逐行审计自：
  - `vllm-ascend` 主线 (`62def3f57`)：`vllm_ascend/models/deepseek_v41/*`、`attention/dsa_v41.py`、`hisparse/c8.py`、`ops/triton/engram_gate.py`。
  - `vllm` 上游 `v0.34.0` (`62d4bc3c7e`)：`deepseek_v41_nv.py`、`deepseek_v41_attention.py`、`deepseek_v41_decoder_replay.py`。
- **Runtime Captured**：Atlas 800 A3 64 卡超节点 (`3×DP4·TP4` Prefill + `1×DP8·TP2` Decode, CANN 9.2) Shared Engram 端到端实测吞吐与延迟摘自 `docs/source/user_guide/feature_guide/shared_engram.md`。
- **Analytic Planning**：各算子族 Roofline 曲线与 7-lane 核内流水线（`AIC/AIV` 与 `SM100`）基于真实算子 FLOPs / HBM 访存字节数与指令依赖图构建，未使用虚构 `msprof`/`nsys` 采样轨迹。

## 2. 单位与边界契约
- **容量与带宽严格区分**：显存容量使用二进制 `1 GiB = 2^30 B`、`1 MiB = 2^20 B`；HBM 与互联带宽使用十进制 `1 TB/s = 10^12 B/s`、`1 GB/s = 10^9 B/s`。
- **首 Token 契约**：输出长度 `O` 包含 Prefill 产出的第 1 个 token，Decode 阶段仅生成剩余 `O - 1` 个 token；当 `O = 1` 时 Decode 标记为 `notApplicable`。
- **硬件地板单调性**：所有校准/分析延迟严格满足 `T_analytic >= T_ideal`，多流并发（MoE 共享专家重叠、通信计算重叠）受总 Cube 峰值与总 HBM 带宽下界钳制。
