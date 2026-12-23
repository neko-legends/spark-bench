# DeepSeek-V4.1-Flash-1214 (`ressl`) — `spark-ds41f:1214` → `spark-ds41f:1221` Upgrade Receipt (2026-12-23)

Matched on-cluster benchmark across **4× NVIDIA DGX Spark (GB10, `sm_121`, 64 KiB host pages, switched 200 GbE CX-7 RoCE fabric, kernel `7.0.0-1019-nvidia-64k`, driver `580.178.04`)** comparing:

1. **Previous live lane (2026-12-14):** `spark-ds41f:1214` (`sha256:84a2c8c93735`, `vLLM 0.35`, `TileLang v0.1.16` + 14 patches, `NCCL v2.32.3-1`, `sparknet v0.6.0`, CUDA `13.5.79`, commit `759419e96`) serving `ressl/DeepSeek-V4.1-Flash-1214-uncensored` (`a16ae994`).
2. **New live lane (2026-12-23):** **`spark-ds41f:1221`** (`sha256:a80908214b48`, `vLLM 0.35` + 44 seam patches, `TileLang v0.1.16` + 21 patches, `NCCL v2.32.3-1`, `sparknet v0.9.4` + 5 patches, CUDA `13.5.79`, commit `c95561a0f`) serving the exact same **`ressl/DeepSeek-V4.1-Flash-1214-uncensored`** (`a16ae994`) checkpoint with fail-closed RoCE-only DirectMesh (`VLLM_DISABLE_PYNCCL=1`, `SPARKNET_ROCE_DIRECT_MESH_MB=416`), packed-FP4 SMEM TMA prefill kernels, unpacked-FP4 SMEM `M=2..15` decode kernels, 8-segment SP prefill interleaving, lossless Coupled Gumbel-Max sampling, `64 GiB`/rank `SparkNVMeKVConnector` KV offload, and co-served `deepseek-v4.1-flash-lite`.

---

## Executive Verdict

- **Massive cold-prefill leap (`prefill-ladder.py`, wall clock, `0` cached tokens):**
  - **32K (`33,053` tok):** **`14,725.8 tok/s`** (`2.245 s`) — **`+42.5%`** over `1214` (`10,336.6`, `3.201 s`) and **`+64.7%`** over `1126` (`8,940.3`).
  - **131K (`131,757` tok):** **`16,781.3 tok/s`** (`7.851 s`) — **`+56.1%`** over `1214` (`10,750.9`, `12.259 s`) and **`+91.7%`** over `1107` (`8,752.2`).
  - **262K (`263,110` tok):** **`16,783.1 tok/s`** (`15.677 s`) — **`+57.1%`** over `1214` (`10,681.6`, `24.670 s`); zero throughput falloff between 131K and 262K.
  - **Warm 33K prefix-cache hit:** **`0.308 s` TTFT** (`109,301 tok/s` effective), now backed by **`64 GiB`/rank `SparkNVMeKVConnector`** NVMe KV offload (`min_offload_tokens=4096`, `leaf_first`).
- **Canonical single-stream decode (`bench-decode.py`, BST 1024, temp 0, think OFF, `n=5` server median):**
  - **`deepseek-v4.1-flash` (`ressl`):** **`163.92 tok/s`** (`sd 0.26`, mean `163.80`) — essentially flat (`-0.6%`) vs `1214` `ressl` (`164.96`, `sd 0.24`).
  - **`deepseek-v4.1-flash-lite` (new co-served endpoint, zero extra RAM):** **`209.45 tok/s`** median (`sd 1.98`, peak **`211.69 tok/s`**) — **first time crossing `200+ tok/s` single-stream on 4× DGX Spark** (`+27.0%` over `1214` `ressl`).
- **Concurrency scaling (`1024`-tok code/systems sweep, temp `0.7`, think OFF):**
  - **`144.8 tok/s` (`C=1`)**, **`237.4 tok/s` (`C=4`, `1.64×`)**, **`311.7 tok/s` (`C=8`, `2.15×`)**, and a new high of **`441.3 tok/s` (`C=16`, `3.05×`, `27.6 tok/s/stream`, `+4.2%` vs `1214`'s `423.5`)** with **`85.0%`** DSpark acceptance.
  - **Honest trade-off note:** mid-concurrency `C=4` (`-6.7%`) and `C=8` (`-5.5%`) dipped slightly on standard `flash`, consistent with upstream `spark-ds41f:1221` Sonar notes (`c8`/`c16` trade-off vs the `+45–57%` prefill jump and higher `C=16`/`C=32` ceiling). On a separate 256-tok fresh-prompt multi-stream harness (`C=32`), `1221` hit **`708.8–733.0 tok/s`** aggregate (`0.525 s` avg TTFT).
- **Quality, vision & headroom gates:** **`6/6` tool calling** (including parallel multi-tool calls), **`6/6` non-thinking fidelity** (`0` leaks), **`DS-122199` exact vision OCR** (`0.330 s` non-thinking / `0.838 s` thinking), and **`12.31–13.23 GiB` `MemAvailable`** across all 4 Sparks (`forge`..`flame`) with steady memguards active.

![spark-ds41f 1221 hits 16.78K prefill (+57%) and 209.5 c1 lite on 4× DGX Spark](../../docs/images/dsv41-1221-upgrade-20261223.png)

---

## Matched Results Table (Apples-to-Apples Canonical Rulers)

| Metric (exact ruler) | `1107` (`1017`, Dec 8) | `1126-looped` (`1017`, Dec 8) | `1214` (`1214` stock / `ressl`, Dec 14) | **`1221` (`ressl`, Dec 23)** | `1221` vs `1214` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Context / KV / Max Seqs** | 524K · 10.5G · 1 | 1M · 16.5G · 32 | 1M · 16.5G · 32 | **1M · 16.5G + 64G NVMe · 32** | **+64 GiB/rank NVMe KV** |
| **`c=1` BST Decode (`flash`)** (`bench-decode.py`, `n=5` median) | 151.56 tok/s | 162.21 tok/s | 166.81 / 164.96 (`ressl`) | **163.92 tok/s** (`sd 0.26`) | `-0.6%` vs `ressl` |
| **`c=1` BST Decode (`flash-lite`)** (`bench-decode.py`, `n=5` median) | — | — | — | **209.45 tok/s** (`sd 1.98`, max `211.69`) | **new (`+27.0%`)** |
| **Cold Prefill @ 32K** (`prefill-ladder.py`, `0` cached) | 8,833.4 (`3.74 s`) | 8,940.3 (`3.70 s`) | 10,336.6 (`3.20 s`) | **14,725.8 tok/s** (`2.25 s`) | **`+42.5%`** |
| **Cold Prefill @ 131K** (`prefill-ladder.py`, `0` cached) | 8,752.2 (`15.06 s`) | 10,145.0 (`12.99 s`) | 10,750.9 (`12.26 s`) | **16,781.3 tok/s** (`7.85 s`) | **`+56.1%`** |
| **Cold Prefill @ 262K** (`prefill-ladder.py`, `0` cached) | — | 10,063.6 (`26.17 s`) | 10,681.6 (`24.67 s`) | **16,783.1 tok/s** (`15.68 s`) | **`+57.1%`** |
| **Node `MemAvailable`** (4-node range) | — | 15.6–16.0 GiB | 15.4–16.5 GiB | **12.31–13.23 GiB** | healthy (DirectMesh + NVMe KV) |

### `1221` Concurrency Sweep (16 distinct code/systems prompts, `max_tokens=1024`, `temp=0.7`, think OFF)

| Concurrency | Total Tokens | Wall Time | `1214` Agg tok/s | **`1221` Agg tok/s** | Per-Stream tok/s | Scaling vs `C=1` | DSpark Accept | Mean tok/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | 1,024 | 7.07 s | 145.5 | **144.8 tok/s** | 144.8 | 1.00× | 79.2% | 4.79 |
| **`C=4`** | 4,096 | 17.26 s | 254.6 | **237.4 tok/s** | 59.4 | 1.64× | 76.1% | 4.25 |
| **`C=8`** | 8,192 | 26.28 s | 329.9 | **311.7 tok/s** | 39.0 | 2.15× | 78.2% | 4.16 |
| **`C=16`** | 16,384 | 37.13 s | 423.5 | **441.3 tok/s** (`+4.2%`) | 27.6 | 3.05× | 85.0% | 4.36 |

### Quality & Vision Gates (`1221`)

- **Tool calling:** **`6/6`** (single tools + 2 parallel multi-tool prompts + tool-avoidance prompt, valid JSON arguments).
- **Non-thinking fidelity:** **`6/6`** (`0` `<think>` or `reasoning_content` leaks).
- **Vision OCR canary:** exact **`DS-122199`** read inside a red-bordered box in **`0.330 s`** (`thinking: false`) and **`0.838 s`** (`thinking: true`, `max_tokens: 256`; note `max_tokens: 64` with `thinking: true` truncates inside reasoning before emitting final content).

---

## Engineering Notes & Dead Ends Evaluated (2026-12-23)

1. **Upstream `tile-ai/tilelang` check:** `v0.1.16` (2026-11-27) remains the latest upstream release (`main` is only 44 commits ahead, with one SM120-relevant fix `#5279`). `spark-ds41f:1221` already backports `#5279` (`0018`) alongside 6 additional custom SM120/SM121 patches (`0014` packed-FP4 SMEM `mxf8f6f4`, `0016`/`0017`/`0021` warp-specialized mbarrier/SIMT fixes, `0019`/`0020` JIT cache lookup).
2. **Why we passed on WenFeng v1.1.0:** Earlier on 2026-12-23 we built and tuned WenFeng v1.1.0 across all 4 Sparks (extracting CUDA `13.5.79` libs + PCIe `MaxReadReq=4096B`) and benchmarked it head-to-head on `ressl/DeepSeek-V4.1-Flash-1214-uncensored`. `spark-ds41f:1221`'s `+42–57%` prefill jump (`16.78K tok/s` at 131K–262K), 1M context, 64 GiB/rank NVMe prefix cache, `C=16/32` scaling, `209.5 tok/s` `-lite` endpoint, and full OpenAI/tool/vision parity eliminated any reason to switch engines.
3. **Local `ressl` profile tweaks (`config/cluster.ressl.local.json`):** Derived from `1221`'s `config/cluster.json` with `model = v41-flash-1214-ressl`, `glp` omitted (since `ressl` is already abliterated and avoids gated HF GLP download), and `ultra: false` (since `TinyERC2` LoRA is not staged locally).
4. **Build & boot timing:** Image build (`spark-ds41f:1221`, `sha256:a80908214b48`) took `435 s` (`7m15s`) on `forge` reusing base + NCCL cache; 200 GbE distribution to `anvil`/`ember`/`flame` took `174 s / 104 s / 105 s`; first cold boot compiled the new TileLang SM120 kernels in `1,065 s` (`17m45s`, subsequent warm boots ~2 min).

---

## Operations & Rollback

- **Live checkout on all 4 Sparks:** `~/projects/spark-ds41f` (detached at `c95561a0f`, `spark-ds41f:1221`, `sha256:a80908214b48`, `config/site.json` = `tp4-switched`, `config/cluster.ressl.local.json`).
- **2-minute rollback to `spark-ds41f:1214` (`ressl`):** `spark-ds41f:1214` (`sha256:84a2c8c93735`) and `config/cluster.ressl.1214.local.json` remain intact on all 4 Sparks (`~900 GiB–1.1 TB` free/node):
  ```bash
  cd ~/projects/spark-ds41f && ./bin/spark --cluster-config config/cluster.ressl.1214.local.json cluster start --replace --apply
  ```

---

## Raw Receipts

- Canonical `c=1` BST 1024 decode (`deepseek-v4.1-flash`, `n=5`, `warmup=2`): [`dsv41-1221-decode-c1.txt`](raw/dsv41-1221-decode-c1.txt)
- Canonical `c=1` BST 1024 decode (`deepseek-v4.1-flash-lite`, `n=5`, `warmup=2`): [`dsv41-1221-lite-decode-c1.txt`](raw/dsv41-1221-lite-decode-c1.txt)
- Canonical cold prefill ladder (`32K / 131K / 262K`, `0` cached): [`dsv41-1221-prefill-32k-131k-262k.json`](raw/dsv41-1221-prefill-32k-131k-262k.json)
- `C=1/4/8/16` concurrency sweep, `6/6` tools, `6/6` non-think, `DS-122199` vision OCR & 4-node RAM: [`dsv41-1221-concurrency-and-gates.json`](raw/dsv41-1221-concurrency-and-gates.json)
