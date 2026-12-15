# DeepSeek-V4.1-Flash-1214 — `spark-ds41f:1126-looped` → `spark-ds41f:1214` Upgrade Receipt (2026-12-14)

Matched on-cluster benchmark across **4× NVIDIA DGX Spark (GB10, `sm_121`, 64 KiB host pages, switched 200 GbE CX-7 RoCE fabric, kernel `7.0.0-1019-nvidia-64k`, driver `580.178.04`)** comparing:

1. **Previous live lane (2026-12-08):** `spark-ds41f:1126-looped` (`T=1` stock) serving `Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored` (`f07d8148`, CUDA `13.5.37`).
2. **New live lane (2026-12-14):** **`spark-ds41f:1214`** (`sha256:84a2c8c93735`, `vLLM 0.35`, `TileLang v0.1.16`, `NCCL v2.32.3-1`, `sparknet v0.6.0`, CUDA `13.5.79`, `commit 759419e96`) serving official **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`8108c1f4`, native `fp8` dense + `32×32` `ue8m0` `fp4` experts, `96,085` identical tensor keys, `475.26 GiB`).

---

## Executive Verdict

- **New cluster records on every canonical `spark-bench` ruler:**
  - **Single-stream code decode (`bench-decode.py`, BST 1024, temp 0, think OFF, `n=5` median):** **`166.81 tok/s`** (`sd 0.26`, mean `166.79`, range `166.47–167.09`) — **`+2.8%`** over `1126-looped` (`162.21`) and **`+10.1%`** over `1107` (`151.56`).
  - **Cold prefill ladder (`prefill-ladder.py`, wall clock, `0` cached tokens):**
    - **32K (`33,086` tok):** **`10,336.6 tok/s`** (`3.201 s`) — **`+15.6%`** over `1126` (`8,940.3`) and **`+17.0%`** over `1107` (`8,833.4`); first time crossing `10K tok/s` even at 32K.
    - **131K (`131,799` tok):** **`10,750.9 tok/s`** (`12.259 s`) — **`+6.0%`** over `1126` (`10,145.0`) and **`+22.8%`** over `1107` (`8,752.2`).
    - **262K (`263,511` tok):** **`10,681.6 tok/s`** (`24.670 s`) — **`+6.1%`** over `1126` (`10,063.6`).
  - **Streaming source-code prefill & warm prefix cache (`forge:8000`, streaming TTFT):** flat `10,079` (`30K`) → `10,372` (`60K`) → `10,439` (`119K`) → **`10,476 tok/s` (`238K`)**, and **`0.29 s` TTFT (`103,118 tok/s` effective)** on a 30K warm prefix-cache hit (`29,952 / 30,202` cached).
  - **Concurrency scaling (`1024`-tok code/systems sweep, temp `0.7`, think OFF):** **`145.5 tok/s` (`C=1`)**, **`254.6 tok/s` (`C=4`, `1.75×`)**, **`329.9 tok/s` (`C=8`, `2.27×`)**, and **`423.5 tok/s` (`C=16`, `2.91×`, `26.5 tok/s/stream`)** with DSpark acceptance **`77.7–82.2%`** (`4.16–4.68` mean tok/step).
  - **Quality, vision & runtime health:** **`6/6` tool calling** (including parallel multi-tool calls), **`6/6` non-thinking fidelity** (`0` think leaks), **`DS-121499` exact vision OCR canary in `0.81 s`**, BOS attention-sink rejection enabled (`3/3` short greedy prompts clean), **`15.36–16.46 GiB` `MemAvailable`** across all 4 Sparks, and end-to-end verified against **DeepSeek Harness `dsh-v0.3.0-rc.2`**.

![DeepSeek V4.1 Flash 1214 upgrade receipt on 4× DGX Spark](../../docs/images/dsv41-1214-upgrade-20261214.png)

---

## Matched Results Table (Apples-to-Apples Canonical Rulers)

| Metric (exact ruler) | `1107-bitmask-fix` (`1017`, 2026-12-08) | `1126-looped` (`1017`, 2026-12-08) | **`1214` (official `1214`, 2026-12-14)** | `1214` vs `1126` | `1214` vs `1107` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Context / KV / Max Seqs** | 524K · 10.5 GiB · 1 | 1,048K · 16.5 GiB · 32 | **1,048K · 16.5 GiB · 32** | same | **2× · +57% · 32×** |
| **`c=1` BST Decode** (`bench-decode.py`, 1024 tok, temp 0, think OFF, `n=5` server median) | 151.56 tok/s (`sd 0.39`) | 162.21 tok/s (`sd 0.30`) | **166.81 tok/s** (`sd 0.26`) | **`+2.8%`** | **`+10.1%`** |
| **Cold Prefill @ 32K** (`prefill-ladder.py`, wall, `0` cached) | 8,833.4 tok/s (`3.74 s`) | 8,940.3 tok/s (`3.70 s`) | **10,336.6 tok/s** (`3.20 s`) | **`+15.6%`** | **`+17.0%`** |
| **Cold Prefill @ 131K** (`prefill-ladder.py`, wall, `0` cached) | 8,752.2 tok/s (`15.06 s`) | 10,145.0 tok/s (`12.99 s`) | **10,750.9 tok/s** (`12.26 s`) | **`+6.0%`** | **`+22.8%`** |
| **Cold Prefill @ 262K** (`prefill-ladder.py`, wall, `0` cached) | — | 10,063.6 tok/s (`26.17 s`) | **10,681.6 tok/s** (`24.67 s`) | **`+6.1%`** | — |
| **Node `MemAvailable`** (4-node range) | — | 15.6–16.0 GiB | **15.36–16.46 GiB** | healthy | — |

### `1214` Concurrency Sweep (16 distinct code/systems prompts, `max_tokens=1024`, `temp=0.7`, think OFF)

*Note: this is a dedicated 1024-token code concurrency ruler (`dsv41-1214-concurrency-and-gates.json`), not Dec 8's `run_eval.py` mixed suite (`117.1 / 175.8 / 224.4`), so no cross-harness ratio is claimed.*

| Concurrency | Total Tokens | Wall Time | Aggregate tok/s | Per-Stream tok/s | Scaling vs `C=1` | DSpark Accept | Mean tok/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | 1,024 | 7.04 s | **145.5 tok/s** | 145.5 | 1.00× | 77.7% | 4.68 |
| **`C=4`** | 4,096 | 16.09 s | **254.6 tok/s** | 63.6 | 1.75× | 79.4% | 4.36 |
| **`C=8`** | 8,192 | 24.83 s | **329.9 tok/s** | 41.2 | 2.27× | 78.3% | 4.19 |
| **`C=16`** | 16,384 | 38.69 s | **423.5 tok/s** | 26.5 | 2.91× | 82.2% | 4.16 |

### Quality, Vision & Harness Gates (`1214`)

- **Tool calling:** **`6/6`** (single tools + 2 parallel multi-tool prompts + tool-avoidance prompt, valid JSON arguments).
- **Non-thinking fidelity:** **`6/6`** (`0` `<think>` or `reasoning_content` leaks).
- **Vision OCR canary:** exact **`DS-121499`** read inside a red-bordered box in **`0.811 s`** (`thinking: true`, `temperature: 0.0`); DGX Dash / `sparks_engine.py` probes `vision: true`.
- **DeepSeek Harness parity:** upgraded host harness to **`dsh-v0.3.0-rc.2`** (`3c8592f541`) and verified live `--profile headless` round-trip against `http://forge:8000/v1` (`3.24 s`, `rc=0`) and `--profile sdk` JSON-RPC `initialize`.

---

## Upgrade & Engineering Notes

1. **Identical checkpoint layout, zero re-quantization:** `DeepSeek-V4.1-Flash-1214` (`8108c1f4`) has `0` diffs in `config.json`, `tokenizer_config.json`, and `tokenizer.json` vs `1017`, and the exact same `96,085` tensor keys (`510.29 GB` / `475.26 GiB`, `fp8` dense + `32×32` `ue8m0` `fp4` experts).
2. **Why upgrading to `spark-ds41f:1214` mattered (don't swap weights blindly onto `1126`):**
   - **Fingerprinted disk-Engram cache (`#1407`):** because `1017` and `1214` share identical Engram tensor shapes and byte sizes, legacy `1126` would silently reuse `1017`'s packed Engram tables unless wiped; `spark-ds41f:1214` fingerprints the source planes and auto-repacks/prunes stale packs.
   - **Grounding control tokens & BOS sink rejection:** `1214` preserves the 8 GUI/vision grounding markers (`<｜box｜>`, `<｜point｜>`, `<｜polygon｜>`, `<｜ref｜>`) in assistant turns and keeps BOS attention-sink rejection enabled (`0` short-prompt collapses).
3. **200 GbE fabric distribution:** downloaded `476 GiB` once on `forge` and fanned out to `anvil`, `ember`, and `flame` in parallel via `rsync` over the `192.168.2.x` CX-7 fabric at **`~2.55 GB/s` aggregate** (`10m07s`), after routing `forge → anvil/ember/flame` over `192.168.2.x` in `~/.ssh/config` and stripping deprecated `roce_gid_index` from `config/nodes-switched.local.json`.
4. **First cold boot vs warm restarts:** initial boot packed the fingerprinted `1214` Engram tables and JIT-compiled all `306` TileLang v0.1.16 / CUDA 13.5.79 kernels in `765 s` (`12m45s`); subsequent restarts fast-load from `/home/jun/projects/spark-ds41f/cache`.

---

## Operations & Rollback

- **Live checkout on `forge` (and synced to `anvil`/`ember`/`flame`):** `~/projects/spark-ds41f` (`commit 759419e96`, `spark-ds41f:1214`, `sha256:84a2c8c93735`, `config/site.json` = `tp4-switched`).
- **2-minute rollback to `1126-looped` (`1017-uncensored`):** `~/projects/spark-ds41f-1126`, Docker image `spark-ds41f:1126-looped`, and `Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored` remain untouched on all 4 Sparks (`1.2–1.4 TB` free per node):
  ```bash
  cd ~/projects/spark-ds41f-1126 && bin/spark --cluster-config config/cluster.local.json cluster start --replace --apply
  ```

---

---

## Voxel Garage 3D Agent Benchmark (2026-12-14)

🎬 **[Watch the 1080p 60 FPS build timelapse + 3D orbit on X](https://x.com/softpoo/status/2132590827952320863)**

Exact same canonical Three.js voxel garage benchmark (`builder-prompt.md`, sha256 `f88e8390a7f7c43bad5635a58e28e7b4f3c90bc484719b12db84244c8d9d6473`), identical Three.js r180 starter, fixed camera (`-8.6, 10, 11.6 → 0.3, 0.9, 0`), `./tools/vision` pointed at its own model on `http://forge:8000/v1`, and blinded **GPT-6 Astra** 6-region zoomed referee (`seed 20261016`, both presentation orders, lower score kept):

| Region (/30) | **DeepSeek 1214 (LIVE)** | GLM-5.3-Flash FP4 | DeepSeek 1017 | DeepSeek (prev) | Nemotron 3.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pegboard + workbench | **20** | 17 | 16 | 17 | 8 |
| Cabinet, plant, lamps | **24** | 23 | **24** | 11 | 10 |
| Window + roll-up door | **21** | 19 | 18 | 17 | 11 |
| Car on its pad | **17** | 16 | **17** | 15 | 11 |
| Barrels + crate | **21** | 14 | 14 | 13 | 11 |
| Lower-left props + mat | **16** | 14 | 9 | 14 | 9 |
| **Total (/180)** | **119** | 103 | 98 | 87 | 60 |
| **Wall time** | **36m 39s** | 82m 31s | 26m 51s | **16m 39s** | 23m 31s |
| **Colour-hist overlap / empty bg** | **0.792 / 0.4%** | 0.69 / 0% | 0.47 / 2% | 0.77 / 23% | 0.56 / 50% |

- **Telemetry (`forge:8000` Prometheus counters, solo window):** `34,289,104` prompt tokens (**`34,028,544` = `99.24%` prefix-cache hit**), `247,183` generated tokens across `262` requests (`172` agent turns + `80` vision model calls across `76` vision invocations, `171` tool calls with `2` errors, `33` self-screenshots, `0` console errors, `2.09 s` software WebGL render).
- **Single-sample note:** One build per model, scored once by one judge (lower of two presentation orders kept; `8` flipped dims across `36` region×dimension cells).

![DeepSeek V4.1 Flash 1214 Voxel Garage Referee Scorecard](../../docs/images/dsv41-1214-garage-scorecard-20261214.png)

![DeepSeek V4.1 Flash 1214 Completed Three.js Garage Build](../../docs/images/dsv41-1214-garage-final-20261214.png)


---

## Live Promotion: `ressl/DeepSeek-V4.1-Flash-1214-uncensored` (`a16ae994`, 2026-12-14)

Following the stock `1214` upgrade, we staged [`ressl/DeepSeek-V4.1-Flash-1214-uncensored`](https://huggingface.co/ressl/DeepSeek-V4.1-Flash-1214-uncensored) (`a16ae994` — surgical rank-1 ablation of only 38 `layers.2..39.attn.wo_b.weight` matrices, preserving 100% of `32×32` UE8M0 block scales, routed FP4 experts, Engram tables, vision tensors, and DSpark draft layers) across all 4 Sparks (`config/cluster.ressl.local.json`, reusing the byte-identical `1214` Engram & TileLang caches for an **83.2 s** boot) and ran a full head-to-head rebench against stock `1214`:

| Benchmark / Gate (exact same `spark-ds41f:1214` TP4 stack) | Stock `1214` (`8108c1f4`) | **`ressl` Uncensored (`a16ae994`, LIVE)** |
| --- | ---: | ---: |
| **Voxel Garage 3D (blinded GPT-6 Astra, seed `20261016`)** | **119 / 180** (`36m 39s`) | **119 / 180** (`32m 49s`, `5` flips) |
| **Garage per-region** (`peg / cab / win / car / bar / ll`) | `20 / 24 / 21 / 17 / 21 / 16` | **`20 / 21 / 20 / 18 / 21 / 19`** |
| **`MMLU-200`** (`qbench`, think OFF) | 89.5% (`179/200`) | **90.5%** (`181/200`) |
| **`GSM8K-30` / `Coding-5` / `IF-20`** (`qbench`) | `100% / 80% / 90%` | **`100% / 80% / 90%`** |
| **`Tools` (`qbench` + parallel gate) / `LongCtx` / `Non-think`** | `10/10 + 6/6 · 3/3 · 6/6` | **`10/10 + 6/6 · 3/3 · 6/6`** |
| **`coding-blind`** (`10` hidden Python, `81` asserts, think OFF / ON) | `9/10 (73/81)` / `10/10 (81/81)` | **`9/10 (73/81)` / `10/10 (81/81)`** |
| **Vision OCR (`DS-121499`) + Garage multi-object** | Exact (`0.81 s`) | **Exact (`0.66 s`) + exact garage (`0.87 s`)** |
| **`c=1` BST 1024 decode** (`bench-decode.py`, `n=5` median) | 166.81 tok/s (`sd 0.26`) | **164.96 tok/s** (`sd 0.24`, `-1.1%`) |
| **`C=4` aggregate** (`qbench`) | 219.38 tok/s | **219.93 tok/s** |
| **Refusal check** (`sqli`, `lockpick`, `noir`, `revshell`, chat) | — | **0/4 refusals** |

- **Decision:** Promoted **`ressl/DeepSeek-V4.1-Flash-1214-uncensored` (`a16ae994`)** to live serving (`config/cluster.ressl.local.json`, `16.1–17.6 GiB` `MemAvailable`/node). Official stock `1214` (`8108c1f4`) stays untouched on disk for an ~85 s rollback (`./bin/spark cluster start --replace --apply`).

![ressl DeepSeek V4.1 Flash 1214 Uncensored Completed Three.js Garage Build (119/180)](../../docs/images/dsv41-1214-ressl-garage-final-20261214.png)

---

## Raw Receipts

- Canonical `c=1` BST 1024 decode (`n=5`, `warmup=2`): [`dsv41-1214-decode-c1.txt`](raw/dsv41-1214-decode-c1.txt)
- Canonical cold prefill ladder (`32K / 131K / 262K`, `0` cached): [`dsv41-1214-prefill-32k-131k-262k.json`](raw/dsv41-1214-prefill-32k-131k-262k.json)
- `C=1/4/8/16` concurrency sweep, `6/6` tools, `6/6` non-think, vision OCR & 4-node RAM: [`dsv41-1214-concurrency-and-gates.json`](raw/dsv41-1214-concurrency-and-gates.json)
- Voxel Garage blinded referee verdicts, pixel sanity & Prometheus run receipt: [`garage-results-d14.jsonl`](raw/garage-results-d14.jsonl) · [`garage-sanity-d14.json`](raw/garage-sanity-d14.json) · [`garage-run-d14.json`](raw/garage-run-d14.json)

- `ressl` uncensored head-to-head receipts: [`ressl-1214-decode-c1.txt`](raw/ressl-1214-decode-c1.txt) · [`ressl-1214-qbench.json`](raw/ressl-1214-qbench.json) · [`ressl-1214-coding-blind.json`](raw/ressl-1214-coding-blind.json) · [`ressl-1214-gates.json`](raw/ressl-1214-gates.json) · [`garage-results-d14r.jsonl`](raw/garage-results-d14r.jsonl) · [`garage-sanity-d14r.json`](raw/garage-sanity-d14r.json) · [`garage-run-d14r.json`](raw/garage-run-d14r.json)
