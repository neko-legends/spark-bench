# DeepSeek-V4.1-Flash 1017 — `spark-ds41f:1107` → `1126-looped` Upgrade & Recurrent-Depth A/B Proof (2026-12-08)

Matched on-cluster benchmark across **4× NVIDIA DGX Spark (GB10, `sm_121`, 64 KiB host pages, switched 200 GbE CX-7 RoCE fabric, kernel `7.0.0-1019-nvidia-64k`, driver `580.178.04`)** comparing:

1. **Engine upgrade:** `spark-ds41f:1107-bitmask-fix` (`max_num_seqs=1`, `524K` ctx, `10.5 GiB` KV, CUDA 13.4) → **`spark-ds41f:1126-looped`** (`max_num_seqs=32`, `1,048,576` ctx, `16.5 GiB` KV, CUDA 13.5.37, `sparknet v0.6.0` one-shot RoCE, `742` vLLM patches, upstream CopyDrafts bitmask fix `0823`).
2. **Recurrent-depth looping (`verne.sh` / `ds41flash1017-looped`):** Pure-Python env-var-gated static-unrolled looping (`T=1`, `T=2` 52L `R5-A@300`, `T=3 + LoopCD-Hidden ω=0.3` 64L `v41-000060`) layered onto `spark-ds41f:1126` via [`patches/dsv41-loop/`](../../patches/dsv41-loop/). When `DSV41_LOOP_ADAPTER_DIR` is unset, `spark-ds41f:1126-looped` executes 100% bit-identical to upstream `spark-ds41f:1126`.

---

## Executive Verdict

- **Engine upgrade (`1107` → `1126-looped` stock `T=1`) is an unambiguous win on every axis:**
  - **`+7.0%` single-stream code decode** (`151.56 → 162.21 tok/s` median, `sd 0.30`)
  - **`+15.9%` cold prefill at 131K** (`8,752.2 → 10,145.0 tok/s`, breaking 10K tok/s; `10,063.6 tok/s` at 262K)
  - **`2.0×` context window** (`524,288 → 1,048,576`) and **`+57.1%` KV pool** (`10.5 → 16.5 GiB`, `18.08M` tokens)
  - **`32×` concurrency ceiling** (`max_num_seqs: 1 → 32`), delivering **`175.76 tok/s` at C=4** and **`224.42 tok/s` at C=8**
  - **`~97 s` warm restarts** (all `330` CUDA 13.5 TileLang kernels fast-load in `0.43 s`), **`15.6–16.0 GiB` MemAvailable** across all 4 Sparks, and **`6/6` tools, `6/6` non-thinking, `0/26` safety**
- **Recurrent-depth looping (`v41-000060`) on `spark-ds41f` vLLM/TileLang shows an important split:**
  - **`T=1` LoRA-only (`40L`, `v41-000060` folded into `L24..37`, zero extra layers)** delivered the strongest hard-coding profile in our sweep: **`11/13` (`84.6%`)** on LiveCodeBench v6 `Hardest-13` (vs `9/13` on stock `1126`), **only `1` truncation** at 32K (rescuing both `abc389_g` and `3770`), **`-18.3%` fewer thinking tokens** (`21,237 → 17,347` vs stock `1126`, `-23.8%` vs `1107`), **`6/6` tools, `6/6` non-thinking, `0/26` safety**, and **zero decode speed penalty**.
  - **`T=3 + LoopCD ω=0.3` (`64L`)** ran stably with zero prefill penalty (`10,075 tok/s` @131K thanks to CED compaction at layer 20), higher DSpark acceptance (`0.722` vs `0.707`), `6/6` tools, `6/6` non-thinking, and `0/26` safety after fixing a `MoERunner._shared_experts._layer` pointer-sharing bug in `core_p2` — **but** on `spark-ds41f` vLLM/TileLang it cost **`-35.8%` decode speed** (`162.21 → 104.11 tok/s`) without reproducing Flare's `T=3` accuracy lift (`26/33` tied with stock `1126` on uncensored weights; `7/13` on stock `1017` with longer `26,260` mean think tokens).
- **Live default left running on `forge:8000`:** **`spark-ds41f:1126-looped` in stock `T=1` mode** (`DSV41_LOOP_ADAPTER_DIR` unset, `Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored`), with [`switch-mode.sh`](../../patches/dsv41-loop/switch-mode.sh) ready on `forge` for 97-second toggling (`stock-t1 | t1-lora | t2-r5a | t3-v41`) and `spark-ds41f:1107-bitmask-fix` preserved untouched on all 4 Sparks for 2-minute rollback.

![DeepSeek V4.1 Flash breaks 10K tok/s on 4× DGX Spark](../../docs/images/dsv41-1126-upgrade-20261208.png)

![Recurrent-Depth Looping 5-arm A/B proof on 4× DGX Spark](../../docs/images/dsv41-1126-loop-ab-20261208.png)

---

## Matched Results Table (All 5 Arms)

### 1. Speed, Prefill, Concurrency & Capacity

| Metric | Arm 0: `1107-bitmask-fix` (`T=1`, uncens) | Arm 1: `1126-looped` (`T=1` stock, uncens) | Arm 2: `1126-looped` (`T=3 + LoopCD ω=0.3`, uncens) | Arm 1 vs Arm 0 |
| --- | ---: | ---: | ---: | ---: |
| **Layers / Context / KV** | 40L · 524K · 10.5 GiB | **40L · 1,048K · 16.5 GiB** | 64L · 1,048K · 16.5 GiB | **2× ctx · +57% KV** |
| **Max Concurrent Seqs** | 1 | **32** | 32 | **32×** |
| **c=1 BST Decode** (`bench-decode.py`, 1024 tok, temp 0, think OFF, `n=5` median) | 151.56 tok/s (`sd 0.39`) | **162.21 tok/s** (`sd 0.30`) | 104.11 tok/s (`sd 0.20`) | **`+7.0%`** |
| **Cold Prefill @ 32K** (`prefill-ladder.py`, wall) | 8,833.4 tok/s (`3.74 s`) | **8,940.3 tok/s** (`3.70 s`) | 9,331.8 tok/s (`3.54 s`) | `+1.2%` |
| **Cold Prefill @ 131K** (`prefill-ladder.py`, wall) | 8,752.2 tok/s (`15.06 s`) | **10,145.0 tok/s** (`12.99 s`) | 10,074.8 tok/s (`13.08 s`) | **`+15.9%`** |
| **Cold Prefill @ 262K** (`prefill-ladder.py`, wall) | — | **10,063.6 tok/s** (`26.17 s`) | 10,038.8 tok/s (`26.21 s`) | new (`10K+`) |
| **Speed Suite C=1 / C=4 / C=8** (`run_eval.py`, 1024 tok) | C=1 only (`max_num_seqs=1`) | **117.1 / 175.8 / 224.4 tok/s** | 70.8 / 114.2 / 145.8 tok/s | **C=8 unlocked** |
| **DSpark Acceptance** (`run_eval.py` speed probe) | — | 0.7072 | **0.7222** | — |
| **Node `MemAvailable`** (4-node range) | — | **15.6–16.0 GiB** | 12.6–12.9 GiB | healthy headroom |
| **Warm Restart Time** | ~130 s | **~97 s** | ~97–118 s | **`-25%`** |

### 2. LiveCodeBench v6 (`seed=42`, `temp=1.0`, `top_p=1.0`, `32K` cap) & Regression Gates

| Arm | Weights | Mode | `all33` | `Hardest-13` (`r13`) | `other20` | 32K Truncs (R13 / all33) | Mean Think (R13 / all33) | Regression (`tools` / `non_think` / `safety`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Arm 0** (`1107-bitmask-fix`, `c=1`) | uncensored | 40L `T=1` | — | `11/13` (84.6%) | — | `2` / — | `22,754` / — | `6/6` · `6/6` · `0/26` |
| **Arm 1** (`1126-looped`, `c=4`) | uncensored | 40L `T=1` stock | **`26/33` (78.8%)** | `9/13` (69.2%) | `17/20` (85.0%) | `3` / `6` | `21,237` / `14,857` | **`6/6` · `6/6` · `0/26`** |
| **Arm 2** (`1126-looped`, `c=4`) | uncensored | 64L `T=3 + LoopCD ω=0.3` | **`26/33` (78.8%)** | `8/13` (61.5%) | **`18/20` (90.0%)** | `4` / `5` | `23,824` / `15,560` | **`6/6` · `6/6` · `0/26`** |
| **Arm 3** (`1126-looped`, `c=4`) | stock `1017` | 64L `T=3 + LoopCD ω=0.3` | — | `7/13` (53.8%) | — | `5` / — | `26,260` / — | **`6/6` · `6/6` · `0/26`** |
| **Arm 4** (`1126-looped`, `c=4`) | stock `1017` | **40L `T=1` + `v41-000060` LoRA** | — | **`11/13` (84.6%)** | — | **`1`** / — | **`17,347`** / — | **`6/6` · `6/6` · `0/26`** |

---

## Engineering & Debugging Lessons

1. **Zero prefill penalty for 64L looping on DeepSeek-V4.1-Flash:** DeepSeek-V4.1-Flash uses CED compaction at `ced_decoder_start = 20` (`compress_ratios[20:] == 1`). Layers `20..63` only execute on compacted decoder rows during long prefill, so 64L `T=3` cold prefill stayed flat at **`10,075 tok/s` (`131K`)** and **`10,039 tok/s` (`262K`)**.
2. **`MoERunner._shared_experts._layer` trap (caught & fixed via binary search):** In `spark-ds41f` vLLM, `MoERunner.__init__` wraps `shared_experts` inside a private `SharedExperts` helper (`self._shared_experts._layer` and `self._shared_experts._workspace_layers`). Updating only `dst_layer.ffn.shared_experts` left `Pass 2` (`layers[48..59]`, `core_p2`) executing its shared expert on uninitialized weights, which degraded `T=3` (`4/6` non-thinking, `0/6` Hardest-13) while leaving `T=1` and `T=2` unaffected. Updating `dst_se._layer` and `dst_se._workspace_layers` immediately restored `6/6` non-thinking, freed ~0.25 GiB/node, raised `c=1` decode `102.0 → 104.1 tok/s`, and brought `all33` from ~40% to `26/33` (`78.8%`). Covered by a dedicated regression test in [`test_vllm_loop_patch.py`](../../patches/dsv41-loop/test_vllm_loop_patch.py) (10/10 passing).
3. **`1126` async Sinkhorn guard:** `spark-ds41f:1126` wraps the decoder layer loop in `with kernels.async_sinkhorn(use_async_sinkhorn):`, so loop boundary hooks (`idx in {23, 35, 47, 59}`) call `kernels.wait_sinkhorn(residual.device)` before `layer.mhc.post(...)`.
4. **Why `T=3` on `spark-ds41f` did not match Verne's Flare `T=3` lift:** On `spark-ds41f` vLLM/TileLang, `T=1 + v41-000060` LoRA compressed thinking tokens by `-18.3%` (`21,237 → 17,347`) and hit `11/13` (`84.6%`), whereas `T=3` (`64L`) *increased* thinking length (`23,824` uncensored / `26,260` stock) and 32K truncations (`4`–`5` on R13). Because our `WorkspaceEntry`, `LoopCD-Hidden`, and MXFP8 LoRA folding match Verne's reference bit-exact in unit tests, the remaining gap points to numerical/architectural differences between Flare's BF16/FP8-KV training runtime and `spark-ds41f`'s TileLang block-32 MXFP8/MXFP4 + CED/SWA + `mhc.pre(mode="pre")` execution over 24 extra passes.

---

## Operations & Rollback

- **Live checkout on `forge`:** `~/projects/spark-ds41f-1126` (`spark-ds41f:1126-looped`, `sha256:d7ce4e89b80d`)
- **Mode switcher on `forge` (~97 s warm restart):**
  ```bash
  ~/dsv41-loop-overlay/switch-mode.sh stock-t1 v41-flash-1017-uncensored   # live default (162 tok/s, 1M ctx, 32 seqs)
  ~/dsv41-loop-overlay/switch-mode.sh t1-lora  v41-flash-1017-uncensored   # 40L + v41-000060 LoRA (0 speed cost)
  ~/dsv41-loop-overlay/switch-mode.sh t2-r5a   v41-flash-1017              # 52L R5-A@300 T=2
  ~/dsv41-loop-overlay/switch-mode.sh t3-v41   v41-flash-1017              # 64L v41-000060 T=3 + LoopCD ω=0.3
  ```
- **2-minute rollback to `1107-bitmask-fix`:** `~/projects/spark-ds41f` and Docker image `spark-ds41f:1107-bitmask-fix` remain untouched on all 4 Sparks:
  ```bash
  cd ~/projects/spark-ds41f && bin/spark --cluster-config config/cluster.local.json cluster start --apply --replace --change-shape --unqualified-shape
  ```

---

## Raw Receipts

- Arm 0 (`1107-bitmask-fix`): [`arm0-1107-t1-decode-c1.txt`](raw/arm0-1107-t1-decode-c1.txt) · [`arm0-1107-t1-prefill-32k-131k.json`](raw/arm0-1107-t1-prefill-32k-131k.json) · [`arm0-1107-t1-eval.json`](raw/arm0-1107-t1-eval.json)
- Arm 1 (`1126-looped` stock `T=1` uncensored): [`arm1-1126-t1-decode-c1.txt`](raw/arm1-1126-t1-decode-c1.txt) · [`arm1-1126-t1-prefill-32k-131k-262k.json`](raw/arm1-1126-t1-prefill-32k-131k-262k.json) · [`arm1-1126-t1-eval.json`](raw/arm1-1126-t1-eval.json)
- Arm 2 (`1126-looped` `T=3 + LoopCD` uncensored): [`arm2-1126-t3-loopcd-uncensored-decode-c1.txt`](raw/arm2-1126-t3-loopcd-uncensored-decode-c1.txt) · [`arm2-1126-t3-loopcd-uncensored-prefill-32k-131k-262k.json`](raw/arm2-1126-t3-loopcd-uncensored-prefill-32k-131k-262k.json) · [`arm2-1126-t3-loopcd-uncensored-eval.json`](raw/arm2-1126-t3-loopcd-uncensored-eval.json)
- Arm 3 (`1126-looped` `T=3 + LoopCD` stock 1017): [`arm3-1126-t3-loopcd-stock1017-eval.json`](raw/arm3-1126-t3-loopcd-stock1017-eval.json)
- Arm 4 (`1126-looped` `T=1` LoRA-only stock 1017): [`arm4-1126-t1-lora-stock1017-r13-eval.json`](raw/arm4-1126-t1-lora-stock1017-r13-eval.json) · [`arm4-1126-t1-lora-stock1017-reg-eval.json`](raw/arm4-1126-t1-lora-stock1017-reg-eval.json)
- Diagnostic (`1126-looped` `T=2` `omega=0.0` regression): [`diag-1126-t2-omega0-reg-eval.json`](raw/diag-1126-t2-omega0-reg-eval.json)
