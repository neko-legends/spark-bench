# SPDX-License-Identifier: Apache-2.0
"""Static-unrolled recurrent-depth looping (T=2 R5-A@300 & T=3 + LoopCD-Hidden v41-000060)
for DeepSeek-V4.1-Flash in vLLM (`spark-ds41f`).

Gated 100% behind the environment variable ``DSV41_LOOP_ADAPTER_DIR``:
  - When unset or empty: zero overhead, 100% bit-exact stock DeepSeek-V4.1 behavior.
  - When set to a ``sushi-dsv41-loop-v1`` adapter directory (e.g. ``R5-A@300`` or
    ``v41-000060``):
      * Expands 40-layer DeepSeek-V4.1 config to static-unrolled 52L (T=2) or 64L (T=3)
        (or keeps 40L for T=1 LoRA control), preserving ``kv_source_layer_ids=[2,8,14,20]``
        (+0 GB global KV), expanding ``index_source_layer_ids`` every 4 layers, and
        shifting ``dspark_target_layer_ids`` to the final Coda layers ``[49,50,51]`` (T=2)
        or ``[61,62,63]`` (T=3) so Stock DSpark K=5/K=7 works unmodified.
      * Pointer-shares 100% of Pass-0 ``ffn.experts.routed_experts`` (384 MXFP4 experts),
        router, norms, mHC params, and indexer weights into Pass 1 & Pass 2 (+0 GB MXFP4),
        and pointer-shares Pass 1's LoRA-folded dense weights into Pass 2 (+0 GB dense for
        T=3), while keeping every virtual layer's ``swa_cache_layer`` and ``MoERunner``
        isolated.
      * Folds ``core/`` LoRAs into Pass-1 dense block-32 MXFP8 projections and ``coda/``
        LoRAs into Coda dense block-32 MXFP8 projections in-place on GPU right after
        checkpoint transfers finish and BEFORE ``TileLangFP8LinearMethod`` scale/tile
        packing.
      * Executes CUDA-graph-safe ``WorkspaceEntry`` (``entry.p1`` / ``entry.p2``) and
        ``LoopCD-Hidden`` (arXiv:2610.02185) at the static unrolled loop boundaries.

Environment variables:
  DSV41_LOOP_ADAPTER_DIR  Path to ``sushi-dsv41-loop-v1`` directory (required to enable).
  DSV41_LOOP_DEPTH        Optional ``1``, ``2``, or ``3`` (default: ``loop.json["passes"]``
                          or ``2``).
  DSV41_LOOP_CD_OMEGA     Optional float LoopCD-Hidden weight (default: ``0.0``; use
                          ``0.3`` for ``v41-000060`` T=3).
  DSV41_LOOP_CD_REF       Optional ``prev`` (default) or ``first``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

BASE_NUM_LAYERS = 40
CORE_START = 24
CORE_END = 35
CORE_LEN = 12  # layers 24..35 inclusive
CODA_START = 36
CODA_END = 39

# Checkpoint projection suffix -> sushi-dsv41-loop-v1 LoRA key suffix
_CKPT_TO_SUSHI: dict[str, str] = {
    "attn.wq_a": "attn.linears.wq_a",
    "attn.wq_b": "attn.linears.wq_b",
    "attn.wkv": "attn.linears.wkv",
    "attn.wo_b": "attn.linears.wo_b",
    "ffn.shared_experts.w1": "ffn.shared_experts.w1",
    "ffn.shared_experts.w2": "ffn.shared_experts.w2",
    "ffn.shared_experts.w3": "ffn.shared_experts.w3",
}

# Parameter suffixes (after ``layers.<idx>.``) that are LoRA-adapted in Pass 1
# and therefore NOT pointer-shared between Pass 0 (24..35) and Pass 1 (36..47).
_CORE_LORA_REST_PREFIXES: tuple[str, ...] = (
    "attn.wq_a.",
    "attn.wkv.",
    "attn.fused_wqa_wkv.",
    "attn.wq_b.",
    "attn.wo_a.",
    "attn.wo_b.",
    "ffn.shared_experts.w1.",
    "ffn.shared_experts.w2.",
    "ffn.shared_experts.w3.",
    "ffn.shared_experts.gate_up_proj.",
    "ffn.shared_experts.down_proj.",
)

_MHC_PARAM_ATTRS: tuple[str, ...] = (
    "hc_attn_fn",
    "hc_ffn_fn",
    "hc_attn_base",
    "hc_ffn_base",
    "hc_attn_scale",
    "hc_ffn_scale",
)


def get_loop_adapter_dir() -> Path | None:
    """Return the validated loop adapter directory if ``DSV41_LOOP_ADAPTER_DIR`` is set."""
    raw = os.environ.get("DSV41_LOOP_ADAPTER_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not (p / "loop.json").is_file():
        raise FileNotFoundError(
            f"DSV41_LOOP_ADAPTER_DIR={raw!r} is missing loop.json"
        )
    return p


def get_loop_depth(adapter_dir: Path | None = None) -> int:
    """Return active loop depth (1, 2, or 3).

    Reads ``DSV41_LOOP_DEPTH`` if explicitly set; otherwise reads ``passes`` from
    ``loop.json`` (defaulting to 2).
    """
    raw = os.environ.get("DSV41_LOOP_DEPTH", "").strip()
    if raw:
        depth = int(raw)
    else:
        ad = adapter_dir if adapter_dir is not None else get_loop_adapter_dir()
        if ad is not None and (ad / "loop.json").is_file():
            cfg = json.loads((ad / "loop.json").read_text(encoding="utf-8"))
            depth = int(cfg.get("passes", 2))
        else:
            depth = 2
    if depth not in (1, 2, 3):
        raise ValueError(
            f"DSV41_LOOP_DEPTH must be 1, 2, or 3, got {depth}"
        )
    return depth


def get_loop_cd_omega() -> float:
    """Return LoopCD-Hidden weight omega (default 0.0; 0.3 for v41-000060 T=3)."""
    raw = os.environ.get("DSV41_LOOP_CD_OMEGA", "0.0").strip()
    return float(raw) if raw else 0.0


def get_loop_cd_ref() -> str:
    """Return LoopCD-Hidden reference state selector: ``'prev'`` or ``'first'``."""
    raw = os.environ.get("DSV41_LOOP_CD_REF", "prev").strip().lower() or "prev"
    if raw not in ("prev", "first"):
        raise ValueError(
            f"DSV41_LOOP_CD_REF must be 'prev' or 'first', got {raw!r}"
        )
    return raw


def expand_text_config_for_loop(
    text: dict[str, Any], *, loop_depth: int | None = None
) -> dict[str, Any]:
    """Expand a 40-layer DeepSeek-V4.1 text config dict to static-unrolled T=1/2/3.

    Idempotent: if ``text["num_hidden_layers"]`` already equals the target layer
    count, returns a shallow copy without double-expanding.
    """
    depth = get_loop_depth() if loop_depth is None else int(loop_depth)
    if depth not in (1, 2, 3):
        raise ValueError(f"loop_depth must be 1, 2, or 3, got {depth}")
    extra_layers = (depth - 1) * CORE_LEN
    target_layers = BASE_NUM_LAYERS + extra_layers
    cur_layers = text.get("num_hidden_layers")
    if cur_layers == target_layers:
        return dict(text)
    if cur_layers is not None and cur_layers != BASE_NUM_LAYERS:
        raise ValueError(
            f"Expected {BASE_NUM_LAYERS}-layer DeepSeek-V4.1 config before loop "
            f"expansion, got num_hidden_layers={cur_layers}"
        )
    out = dict(text)
    out["num_hidden_layers"] = target_layers
    # L0..1 (0), L2..19 (ratio 2), L20..(target_layers-1) (ratio 1), mtp 0..2 (0)
    num_mtp = int(out.get("num_nextn_predict_layers", 3))
    out["compress_ratios"] = (
        [0, 0] + [2] * 18 + [1] * (target_layers - 20) + [0] * num_mtp
    )
    out["kv_source_layer_ids"] = [2, 8, 14, 20]
    coda_virtual_start = CODA_START + extra_layers
    out["index_source_layer_ids"] = [2, 8, 14, 20] + list(
        range(CORE_START, coda_virtual_start + 1, 4)
    )
    out["candidate_source_layer_id"] = 20
    out["dspark_target_layer_ids"] = [
        coda_virtual_start + 1,
        coda_virtual_start + 2,
        coda_virtual_start + 3,
    ]
    return out


def expand_hf_config_for_loop(
    hf_config: Any, *, loop_depth: int | None = None
) -> Any:
    """Idempotently expand a flattened ``DeepseekV41Config`` instance in-place."""
    depth = get_loop_depth() if loop_depth is None else int(loop_depth)
    snapshot = {
        "num_hidden_layers": getattr(hf_config, "num_hidden_layers", None),
        "num_nextn_predict_layers": getattr(
            hf_config, "num_nextn_predict_layers", 3
        ),
        "compress_ratios": getattr(hf_config, "compress_ratios", None),
        "kv_source_layer_ids": getattr(hf_config, "kv_source_layer_ids", None),
        "index_source_layer_ids": getattr(
            hf_config, "index_source_layer_ids", None
        ),
        "candidate_source_layer_id": getattr(
            hf_config, "candidate_source_layer_id", 20
        ),
        "dspark_target_layer_ids": getattr(
            hf_config, "dspark_target_layer_ids", None
        ),
    }
    expanded = expand_text_config_for_loop(snapshot, loop_depth=depth)
    for key in (
        "num_hidden_layers",
        "compress_ratios",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "candidate_source_layer_id",
        "dspark_target_layer_ids",
    ):
        setattr(hf_config, key, expanded[key])
    return hf_config


def map_virtual_layer(
    virtual_idx: int, *, loop_depth: int | None = None
) -> tuple[int, str | None]:
    """Map virtual layer index -> ``(checkpoint_layer_idx, lora_scope)``.

    Scopes:
      - ``None``: untouched base layer (Prelude L0..23, or Pass-0 Core L24..35 for T>=2)
      - ``"core"``: Core LoRA applied (L24..35 for T=1; Pass-1 L36..47 for T>=2)
      - ``"core_p2"``: Pass-2 Core L48..59 for T=3 (pointer-shares Pass-1 folded weights)
      - ``"coda"``: Coda LoRA applied (L36..39 for T=1; L48..51 for T=2; L60..63 for T=3)
    """
    depth = get_loop_depth() if loop_depth is None else int(loop_depth)
    if depth not in (1, 2, 3):
        raise ValueError(f"loop_depth must be 1, 2, or 3, got {depth}")
    total_layers = BASE_NUM_LAYERS + (depth - 1) * CORE_LEN
    if not (0 <= virtual_idx < total_layers):
        raise ValueError(
            f"virtual_idx={virtual_idx} out of range [0, {total_layers}) for depth={depth}"
        )
    if depth == 1:
        if virtual_idx < CORE_START:
            return virtual_idx, None
        if virtual_idx < CODA_START:
            return virtual_idx, "core"
        return virtual_idx, "coda"
    if virtual_idx < CODA_START:
        return virtual_idx, None
    if virtual_idx < CODA_START + CORE_LEN:
        return virtual_idx - CORE_LEN, "core"
    if depth == 3 and virtual_idx < CODA_START + 2 * CORE_LEN:
        return virtual_idx - 2 * CORE_LEN, "core_p2"
    extra = (depth - 1) * CORE_LEN
    return virtual_idx - extra, "coda"


def is_core_lora_weight_rest(rest: str) -> bool:
    """Return True iff the post-``layers.<L>.`` suffix is a LoRA-adapted dense weight."""
    return rest.startswith(_CORE_LORA_REST_PREFIXES)


def expand_checkpoint_weight_targets(
    name: str, *, loop_depth: int
) -> tuple[str, ...]:
    """Map a checkpoint weight name in ``DeepseekV4Model`` namespace to virtual targets.

    - ``loop_depth == 1``: 1-to-1 ``(name,)``.
    - ``loop_depth in (2, 3)``:
      * ``layers.0..23.*`` -> ``(name,)``
      * ``layers.24..35.*``:
          - LoRA-adapted dense projections -> ``(Pass 0, Pass 1)``
          - Everything else (routed experts, gate, mHC, norms, indexer, attn_sink) ->
            ``(Pass 0,)`` only (Pass 1 & Pass 2 share Pass 0's objects by pointer).
      * ``layers.36..39.*`` -> ``(layers.{36..39 + (T-1)*12}.*,)`` (virtual Coda).
    """
    if loop_depth <= 1 or not name.startswith("layers."):
        return (name,)
    parts = name.split(".", 2)
    if len(parts) < 3 or not parts[1].isdigit():
        return (name,)
    src_idx = int(parts[1])
    rest = parts[2]
    if src_idx < CORE_START:
        return (name,)
    if src_idx <= CORE_END:
        if is_core_lora_weight_rest(rest):
            return (name, f"layers.{src_idx + CORE_LEN}.{rest}")
        return (name,)
    if src_idx <= CODA_END:
        dst_idx = src_idx + (loop_depth - 1) * CORE_LEN
        return (f"layers.{dst_idx}.{rest}",)
    return (name,)


def share_loop_layer_weights(
    dst_layer: Any,
    pass0_layer: Any,
    pass1_layer: Any | None = None,
    *,
    lora_scope: str,
) -> None:
    """Pointer-share non-adapted (and Pass-2 dense) weights across static-unrolled layers.

    Keeps per-virtual-layer stateful modules isolated:
      - ``dst_layer.attn`` (owns ``swa_cache_layer``, ``prefix``, ``layer_id``,
        ``_wo_projection_weights``, ``_l2pf_*``)
      - ``dst_layer.ffn.experts`` (``MoERunner``, owns ``layer_name``,
        ``static_forward_context`` slot, ``_l2_prefetch_pre_reduce_hook``, and
        reference to the pass's own ``shared_experts``)
      - ``dst_layer.attn.indexer`` (owns ``prefix`` and ``k_cache`` reference)
    """
    if lora_scope not in ("core", "core_p2"):
        return

    # 1. Share 100% of MXFP4 routed experts (+0 GB MXFP4 VRAM) and router/gate.
    if hasattr(dst_layer.ffn.experts, "routed_experts") and hasattr(
        pass0_layer.ffn.experts, "routed_experts"
    ):
        dst_layer.ffn.experts.routed_experts = (
            pass0_layer.ffn.experts.routed_experts
        )
    dst_layer.ffn.gate = pass0_layer.ffn.gate
    if hasattr(dst_layer.ffn.experts, "router") and hasattr(
        pass0_layer.ffn.experts, "router"
    ):
        dst_layer.ffn.experts.router = pass0_layer.ffn.experts.router
    if hasattr(dst_layer.ffn.experts, "gate") and hasattr(
        pass0_layer.ffn.experts, "gate"
    ):
        dst_layer.ffn.experts.gate = pass0_layer.ffn.experts.gate

    # 2. Share norms, attn_sink, mHC params, and indexer projections with Pass 0.
    dst_layer.attn_norm = pass0_layer.attn_norm
    dst_layer.ffn_norm = pass0_layer.ffn_norm
    dst_layer.attn.q_norm = pass0_layer.attn.q_norm
    dst_layer.attn.kv_norm = pass0_layer.attn.kv_norm
    dst_layer.attn.attn_sink = pass0_layer.attn.attn_sink
    if (
        getattr(dst_layer.attn, "indexer", None) is not None
        and getattr(pass0_layer.attn, "indexer", None) is not None
    ):
        dst_layer.attn.indexer.wq_b = pass0_layer.attn.indexer.wq_b
        dst_layer.attn.indexer.weights_proj = (
            pass0_layer.attn.indexer.weights_proj
        )
    for attr in _MHC_PARAM_ATTRS:
        if hasattr(dst_layer, attr) and hasattr(pass0_layer, attr):
            setattr(dst_layer, attr, getattr(pass0_layer, attr))

    # 3. For T=3 Pass 2 ("core_p2"), ALSO share Pass 1's LoRA-folded dense weights
    #    (+0 GB dense VRAM for Pass 2!).
    if lora_scope == "core_p2":
        if pass1_layer is None:
            raise ValueError("pass1_layer is required when lora_scope='core_p2'")
        dst_layer.attn.fused_wqa_wkv = pass1_layer.attn.fused_wqa_wkv
        dst_layer.attn.wq_b = pass1_layer.attn.wq_b
        dst_layer.attn.wo_a = pass1_layer.attn.wo_a
        dst_layer.attn.wo_b = pass1_layer.attn.wo_b
        dst_layer.ffn.shared_experts = pass1_layer.ffn.shared_experts
        if hasattr(dst_layer.ffn.experts, "shared_experts"):
            dst_layer.ffn.experts.shared_experts = (
                pass1_layer.ffn.shared_experts
            )
        dst_se = getattr(dst_layer.ffn.experts, "_shared_experts", None)
        pass1_se = getattr(pass1_layer.ffn.experts, "_shared_experts", None)
        if dst_se is not None:
            if hasattr(dst_se, "_layer"):
                dst_se._layer = pass1_layer.ffn.shared_experts
            if pass1_se is not None and hasattr(pass1_se, "_workspace_layers"):
                dst_se._workspace_layers = pass1_se._workspace_layers


class SushiLoopAdapterBank:
    """CPU-staged ``sushi-dsv41-loop-v1`` LoRA + WorkspaceEntry tensors for GPU folding."""

    def __init__(self, adapter_dir: Path | str) -> None:
        from safetensors.torch import load_file

        self.adapter_dir = Path(adapter_dir)
        cfg_path = self.adapter_dir / "loop.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing loop.json in {self.adapter_dir}")
        self.cfg: dict[str, Any] = json.loads(
            cfg_path.read_text(encoding="utf-8")
        )
        if self.cfg.get("format") != "sushi-dsv41-loop-v1":
            raise ValueError(
                f"Unsupported loop adapter format: {self.cfg.get('format')!r}"
            )
        self.lora_scale = float(self.cfg.get("lora_scale", 2.0))
        self.delta_rms_match = bool(self.cfg.get("delta_rms_match", False))
        self.entry_eps = float(self.cfg.get("entry_eps", 1e-6))
        self.hc_mult = int(self.cfg.get("hc_mult", 4))
        self.hidden = int(self.cfg.get("hidden", 5120))

        entry_path = self.adapter_dir / "entry.safetensors"
        self.entry: dict[str, torch.Tensor] = (
            load_file(str(entry_path), device="cpu")
            if entry_path.is_file()
            else {}
        )
        self.core: dict[str, torch.Tensor] = {}
        self.coda: dict[str, torch.Tensor] = {}
        core_dir = self.adapter_dir / "core"
        if core_dir.is_dir():
            for sf in sorted(core_dir.glob("*.safetensors")):
                self.core.update(load_file(str(sf), device="cpu"))
        coda_dir = self.adapter_dir / "coda"
        if coda_dir.is_dir():
            for sf in sorted(coda_dir.glob("*.safetensors")):
                self.coda.update(load_file(str(sf), device="cpu"))

    def _entry_prefix(self, slot: str) -> str:
        for prefix in (f"entry.{slot}", f"loop.entry.{slot}"):
            if f"{prefix}.gs" in self.entry:
                return prefix
        raise KeyError(
            f"entry.safetensors in {self.adapter_dir} lacks entry.{slot}.gs"
        )

    def _build_entry_slot(
        self, slot: str, device: torch.device | str
    ) -> dict[str, Any]:
        pfx = self._entry_prefix(slot)
        gs_tanh = (
            torch.tanh(self.entry[f"{pfx}.gs"].float())
            .view(1, self.hc_mult, self.hidden)
            .contiguous()
            .to(device=device)
        )
        gm_raw = (
            self.entry[f"{pfx}.gm"]
            .float()
            .view(1, self.hc_mult, self.hidden)
            .contiguous()
        )
        gm = (
            torch.tanh(gm_raw) if self.delta_rms_match else gm_raw
        ).to(device=device)
        mat_a = (
            self.entry[f"{pfx}.a"]
            .to(dtype=torch.bfloat16)
            .contiguous()
            .to(device=device)
        )
        mat_b = (
            self.entry[f"{pfx}.b"]
            .to(dtype=torch.bfloat16)
            .contiguous()
            .to(device=device)
        )
        return {
            "gs_tanh": gs_tanh,
            "gm": gm,
            "a": mat_a,
            "b": mat_b,
            "delta_rms_match": self.delta_rms_match,
            "eps": self.entry_eps,
        }

    def build_entry_gates(
        self, device: torch.device | str, *, loop_depth: int | None = None
    ) -> dict[str, dict[str, Any]] | None:
        """Build persistent GPU entry gate dicts (``p1``, and ``p2`` for T=3)."""
        depth = (
            get_loop_depth(self.adapter_dir)
            if loop_depth is None
            else int(loop_depth)
        )
        if depth <= 1:
            return None
        gates: dict[str, dict[str, Any]] = {
            "p1": self._build_entry_slot("p1", device)
        }
        if depth >= 3:
            gates["p2"] = self._build_entry_slot("p2", device)
        return gates

    def _compute_ab_slice(
        self,
        a_full: torch.Tensor,
        b_full: torch.Tensor,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Compute exact float32 ``scale * dW[r0:r1, c0:c1]`` for sushi or PEFT layout."""
        # Standard sushi-dsv41-loop-v1 layout: A is [in, r], B is [r, out].
        if a_full.shape[1] == b_full.shape[0] and a_full.shape[0] >= c1 and b_full.shape[1] >= r1:
            a_t = a_full[c0:c1, :].to(device=device, dtype=torch.float32)
            b_t = b_full[:, r0:r1].to(device=device, dtype=torch.float32)
            return (a_t @ b_t).t() * self.lora_scale
        # PEFT fallback layout: A is [r, in], B is [out, r].
        if a_full.shape[0] == b_full.shape[1] and a_full.shape[1] >= c1 and b_full.shape[0] >= r1:
            a_t = a_full[:, c0:c1].to(device=device, dtype=torch.float32)
            b_t = b_full[r0:r1, :].to(device=device, dtype=torch.float32)
            return (b_t @ a_t) * self.lora_scale
        raise ValueError(
            f"Incompatible LoRA shapes A={tuple(a_full.shape)}, B={tuple(b_full.shape)} "
            f"for slice rows=[{r0}:{r1}], cols=[{c0}:{c1}]"
        )

    def compute_lora_delta_slice(
        self,
        scope: str,
        src_layer: int,
        ckpt_suffix_or_prefix: str,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        device: torch.device | str,
        *,
        o_groups: int = 8,
        o_lora_rank: int = 1024,
    ) -> torch.Tensor | None:
        """Compute exact float32 LoRA delta ``[r1-r0, c1-c0]`` on ``device``."""
        bag = self.core if scope in ("core", "core_p2") else self.coda
        if ckpt_suffix_or_prefix.startswith("layers."):
            parts = ckpt_suffix_or_prefix.split(".", 2)
            if len(parts) < 3:
                return None
            suffix = parts[2]
        else:
            suffix = ckpt_suffix_or_prefix

        if suffix == "attn.wo_a":
            delta = torch.zeros(
                (r1 - r0, c1 - c0), dtype=torch.float32, device=device
            )
            found = False
            for g in range(o_groups):
                g_start, g_end = g * o_lora_rank, (g + 1) * o_lora_rank
                ov0, ov1 = max(r0, g_start), min(r1, g_end)
                if ov0 >= ov1:
                    continue
                ka = f"blocks.{src_layer}.attn.linears.wo_a.g{g}.lora_a"
                kb = f"blocks.{src_layer}.attn.linears.wo_a.g{g}.lora_b"
                if ka not in bag or kb not in bag:
                    continue
                found = True
                delta[ov0 - r0 : ov1 - r0, :] = self._compute_ab_slice(
                    bag[ka],
                    bag[kb],
                    ov0 - g_start,
                    ov1 - g_start,
                    c0,
                    c1,
                    device,
                )
            return delta if found else None

        sushi_sfx = _CKPT_TO_SUSHI.get(suffix)
        if sushi_sfx is None:
            return None
        ka = f"blocks.{src_layer}.{sushi_sfx}.lora_a"
        kb = f"blocks.{src_layer}.{sushi_sfx}.lora_b"
        if ka not in bag or kb not in bag:
            return None
        return self._compute_ab_slice(bag[ka], bag[kb], r0, r1, c0, c1, device)


def fold_lora_into_mxfp8_gpu(
    values_fp8: torch.Tensor,
    scales_e8m0: torch.Tensor,
    delta_f32: torch.Tensor,
    *,
    r_offset: int = 0,
    c_offset: int = 0,
    nr: int | None = None,
    nc: int | None = None,
    block: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize block-[32,32] MXFP8 slice, add ``delta_f32``, and requantize in-place.

    Accepts ``scales_e8m0`` in either ``torch.float8_e8m0fnu`` or ``torch.uint8``
    storage and updates both ``values_fp8`` and ``scales_e8m0`` in-place.
    """
    if r_offset % block != 0 or c_offset % block != 0:
        raise ValueError(
            f"r_offset={r_offset}, c_offset={c_offset} must be multiples of block={block}"
        )
    nr_eff = int(delta_f32.shape[0]) if nr is None else int(nr)
    nc_eff = int(delta_f32.shape[1]) if nc is None else int(nc)
    if nr_eff == 0 or nc_eff == 0:
        return values_fp8, scales_e8m0

    scales_u8 = (
        scales_e8m0.view(torch.uint8)
        if scales_e8m0.dtype != torch.uint8
        else scales_e8m0
    )
    sr0, sc0 = r_offset // block, c_offset // block
    sr, sc = -(-nr_eff // block), -(-nc_eff // block)

    sub_v = values_fp8[r_offset : r_offset + nr_eff, c_offset : c_offset + nc_eff].float()
    s_u8 = scales_u8[sr0 : sr0 + sr, sc0 : sc0 + sc]
    s_exp = s_u8.to(torch.int32) - 127
    s_f32 = torch.where(
        s_u8 == 255,
        torch.zeros_like(s_exp, dtype=torch.float32),
        torch.ldexp(torch.ones_like(s_exp, dtype=torch.float32), s_exp),
    )
    s_expanded = (
        s_f32.repeat_interleave(block, dim=0)
        .repeat_interleave(block, dim=1)[:nr_eff, :nc_eff]
    )
    w_f32 = sub_v * s_expanded + delta_f32[:nr_eff, :nc_eff].to(
        device=sub_v.device, dtype=torch.float32
    )

    pad_r = sr * block - nr_eff
    pad_c = sc * block - nc_eff
    if pad_r or pad_c:
        w_pad = torch.nn.functional.pad(w_f32, (0, pad_c, 0, pad_r))
    else:
        w_pad = w_f32
    blocks = w_pad.view(sr, block, sc, block).permute(0, 2, 1, 3)  # [sr, sc, b, b]
    amax = blocks.abs().amax(dim=(2, 3))
    safe_amax = amax.clamp(min=1e-30)
    raw_exp = torch.ceil(torch.log2(safe_amax / 448.0)).to(torch.int32).clamp(-127, 127)
    new_s_u8 = torch.where(
        amax == 0.0, torch.full_like(raw_exp, 127), raw_exp + 127
    ).to(torch.uint8)
    new_s_f32 = torch.ldexp(
        torch.ones_like(raw_exp, dtype=torch.float32), raw_exp
    )
    inv_s = torch.where(amax == 0.0, torch.zeros_like(new_s_f32), 1.0 / new_s_f32)
    scaled = (blocks * inv_s[:, :, None, None]).clamp(-448.0, 448.0)
    q_fp8 = (
        scaled.to(torch.float8_e4m3fn)
        .permute(0, 2, 1, 3)
        .reshape(sr * block, sc * block)[:nr_eff, :nc_eff]
    )
    values_fp8[r_offset : r_offset + nr_eff, c_offset : c_offset + nc_eff].copy_(q_fp8)
    scales_u8[sr0 : sr0 + sr, sc0 : sc0 + sc].copy_(new_s_u8)
    return values_fp8, scales_e8m0


def _linear_tp_info(
    linear: Any, fallback_rank: int, fallback_size: int
) -> tuple[int, int]:
    tp_size = int(getattr(linear, "tp_size", fallback_size))
    tp_rank = int(getattr(linear, "tp_rank", fallback_rank)) if tp_size > 1 else 0
    return tp_rank, tp_size


@torch.no_grad()
def fold_model_loop_loras(
    model: Any,
    bank: SushiLoopAdapterBank,
    *,
    loop_depth: int,
    tp_rank: int | None = None,
    tp_size: int | None = None,
) -> int:
    """Fold ``core/`` and ``coda/`` LoRAs into DeepSeek-V4.1 block-32 MXFP8 parameters.

    Must run AFTER checkpoint weight transfers complete (``finish_weight_transfers``)
    and BEFORE ``TileLangFP8LinearMethod.process_weights_after_loading`` packs
    scales or weight tiles.

    Returns the number of folded logical projections.
    """
    if tp_rank is None or tp_size is None:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if tp_rank is None:
            tp_rank = get_tensor_model_parallel_rank()
        if tp_size is None:
            tp_size = get_tensor_model_parallel_world_size()

    cfg = model.config
    hidden_size = int(cfg.hidden_size)
    q_lora_rank = int(cfg.q_lora_rank)
    kv_lora_rank = 512
    full_wq_b_out = int(cfg.num_attention_heads) * int(cfg.head_dim)
    o_groups = int(cfg.o_groups)
    o_lora_rank = int(cfg.o_lora_rank)
    full_wo_a_out = o_groups * o_lora_rank
    full_wo_a_in = full_wq_b_out // o_groups
    full_shared_inter = int(
        getattr(
            cfg,
            "original_moe_intermediate_size",
            cfg.moe_intermediate_size,
        )
    ) * int(cfg.n_shared_experts or 1)

    start_layer = getattr(model, "start_layer", 0)
    end_layer = getattr(model, "end_layer", len(model.layers))
    folded_modules: set[int] = set()
    folded_count = 0

    for idx in range(start_layer, end_layer):
        src_layer, lora_scope = map_virtual_layer(idx, loop_depth=loop_depth)
        # Pass 0 / Prelude: untouched. Pass 2 ("core_p2"): pointer-shares Pass 1.
        if lora_scope not in ("core", "coda"):
            continue
        layer = model.layers[idx]
        attn = getattr(layer, "attn", None)
        if attn is None:
            continue

        # 1. attn.fused_wqa_wkv: ALWAYS replicated full [q_lora_rank + 512, hidden]
        fused = attn.fused_wqa_wkv
        if id(fused) not in folded_modules:
            folded_modules.add(id(fused))
            dev = fused.weight.device
            d_wqa = bank.compute_lora_delta_slice(
                lora_scope, src_layer, "attn.wq_a", 0, q_lora_rank, 0, hidden_size, dev
            )
            if d_wqa is not None:
                fold_lora_into_mxfp8_gpu(
                    fused.weight.data,
                    fused.weight_scale_inv.data,
                    d_wqa,
                    r_offset=0,
                    c_offset=0,
                    nr=q_lora_rank,
                    nc=hidden_size,
                )
                folded_count += 1
            d_wkv = bank.compute_lora_delta_slice(
                lora_scope, src_layer, "attn.wkv", 0, kv_lora_rank, 0, hidden_size, dev
            )
            if d_wkv is not None:
                fold_lora_into_mxfp8_gpu(
                    fused.weight.data,
                    fused.weight_scale_inv.data,
                    d_wkv,
                    r_offset=q_lora_rank,
                    c_offset=0,
                    nr=kv_lora_rank,
                    nc=hidden_size,
                )
                folded_count += 1
            if hasattr(fused, "_refresh_views"):
                fused._refresh_views()

        # 2. attn.wq_b: ColumnParallelLinear [full_wq_b_out / tp, q_lora_rank]
        wq_b = attn.wq_b
        if id(wq_b) not in folded_modules:
            folded_modules.add(id(wq_b))
            r, _s = _linear_tp_info(wq_b, tp_rank, tp_size)
            part = int(wq_b.weight.shape[0])
            r0 = r * part
            nr = max(0, min(full_wq_b_out - r0, part))
            if nr > 0:
                d_wqb = bank.compute_lora_delta_slice(
                    lora_scope,
                    src_layer,
                    "attn.wq_b",
                    r0,
                    r0 + nr,
                    0,
                    q_lora_rank,
                    wq_b.weight.device,
                )
                if d_wqb is not None:
                    fold_lora_into_mxfp8_gpu(
                        wq_b.weight.data,
                        wq_b.weight_scale_inv.data,
                        d_wqb,
                        nr=nr,
                        nc=q_lora_rank,
                    )
                    folded_count += 1

        # 3. attn.wo_a: ColumnParallelLinear [full_wo_a_out / tp, full_wo_a_in] (8 groups)
        wo_a = attn.wo_a
        if id(wo_a) not in folded_modules:
            folded_modules.add(id(wo_a))
            r, _s = _linear_tp_info(wo_a, tp_rank, tp_size)
            part = int(wo_a.weight.shape[0])
            r0 = r * part
            nr = max(0, min(full_wo_a_out - r0, part))
            if nr > 0:
                d_woa = bank.compute_lora_delta_slice(
                    lora_scope,
                    src_layer,
                    "attn.wo_a",
                    r0,
                    r0 + nr,
                    0,
                    full_wo_a_in,
                    wo_a.weight.device,
                    o_groups=o_groups,
                    o_lora_rank=o_lora_rank,
                )
                if d_woa is not None:
                    fold_lora_into_mxfp8_gpu(
                        wo_a.weight.data,
                        wo_a.weight_scale_inv.data,
                        d_woa,
                        nr=nr,
                        nc=full_wo_a_in,
                    )
                    folded_count += 1

        # 4. attn.wo_b: RowParallelLinear [hidden_size, full_wo_a_out / tp]
        wo_b = attn.wo_b
        if id(wo_b) not in folded_modules:
            folded_modules.add(id(wo_b))
            r, _s = _linear_tp_info(wo_b, tp_rank, tp_size)
            part = int(wo_b.weight.shape[1])
            c0 = r * part
            nc = max(0, min(full_wo_a_out - c0, part))
            if nc > 0:
                d_wob = bank.compute_lora_delta_slice(
                    lora_scope,
                    src_layer,
                    "attn.wo_b",
                    0,
                    hidden_size,
                    c0,
                    c0 + nc,
                    wo_b.weight.device,
                )
                if d_wob is not None:
                    fold_lora_into_mxfp8_gpu(
                        wo_b.weight.data,
                        wo_b.weight_scale_inv.data,
                        d_wob,
                        nr=hidden_size,
                        nc=nc,
                    )
                    folded_count += 1

        # 5 & 6. ffn.shared_experts.{gate_up_proj (w1, w3), down_proj (w2)}
        shared = getattr(getattr(layer, "ffn", None), "shared_experts", None)
        if shared is not None:
            gu = shared.gate_up_proj
            if id(gu) not in folded_modules:
                folded_modules.add(id(gu))
                r, _s = _linear_tp_info(gu, tp_rank, tp_size)
                part = int(gu.weight.shape[0]) // 2
                r0 = r * part
                nr = max(0, min(full_shared_inter - r0, part))
                if nr > 0:
                    dev = gu.weight.device
                    d_w1 = bank.compute_lora_delta_slice(
                        lora_scope,
                        src_layer,
                        "ffn.shared_experts.w1",
                        r0,
                        r0 + nr,
                        0,
                        hidden_size,
                        dev,
                    )
                    if d_w1 is not None:
                        fold_lora_into_mxfp8_gpu(
                            gu.weight.data,
                            gu.weight_scale_inv.data,
                            d_w1,
                            r_offset=0,
                            c_offset=0,
                            nr=nr,
                            nc=hidden_size,
                        )
                        folded_count += 1
                    d_w3 = bank.compute_lora_delta_slice(
                        lora_scope,
                        src_layer,
                        "ffn.shared_experts.w3",
                        r0,
                        r0 + nr,
                        0,
                        hidden_size,
                        dev,
                    )
                    if d_w3 is not None:
                        fold_lora_into_mxfp8_gpu(
                            gu.weight.data,
                            gu.weight_scale_inv.data,
                            d_w3,
                            r_offset=part,
                            c_offset=0,
                            nr=nr,
                            nc=hidden_size,
                        )
                        folded_count += 1

            dp = shared.down_proj
            if id(dp) not in folded_modules:
                folded_modules.add(id(dp))
                r, _s = _linear_tp_info(dp, tp_rank, tp_size)
                part = int(dp.weight.shape[1])
                c0 = r * part
                nc = max(0, min(full_shared_inter - c0, part))
                if nc > 0:
                    d_w2 = bank.compute_lora_delta_slice(
                        lora_scope,
                        src_layer,
                        "ffn.shared_experts.w2",
                        0,
                        hidden_size,
                        c0,
                        c0 + nc,
                        dp.weight.device,
                    )
                    if d_w2 is not None:
                        fold_lora_into_mxfp8_gpu(
                            dp.weight.data,
                            dp.weight_scale_inv.data,
                            d_w2,
                            nr=hidden_size,
                            nc=nc,
                        )
                        folded_count += 1

    return folded_count


def apply_workspace_entry(
    anchor: torch.Tensor,
    state: torch.Tensor,
    loop_entry: dict[str, Any],
    *,
    eps: float | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe WorkspaceEntry gate (``entry.p1`` or ``entry.p2``) on ``[N, 4, 5120]``."""
    eff_eps = float(loop_entry.get("eps", 1e-6)) if eps is None else float(eps)
    a_f = anchor.float()
    s_f = state.float()
    a_rms = torch.sqrt(a_f.pow(2).mean(dim=-1, keepdim=True) + eff_eps)
    s_inv_rms = torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + eff_eps)
    s_norm = s_f * s_inv_rms
    a_norm = a_f / a_rms
    s_matched = s_norm * a_rms

    concat = torch.cat((s_norm, a_norm), dim=-1).to(dtype=loop_entry["a"].dtype)
    mlp_delta = torch.matmul(
        torch.matmul(concat, loop_entry["a"]), loop_entry["b"]
    ).float()
    if loop_entry.get("delta_rms_match", False):
        d_inv_rms = torch.rsqrt(
            mlp_delta.pow(2).mean(dim=-1, keepdim=True) + eff_eps
        )
        gm_term = loop_entry["gm"] * (mlp_delta * d_inv_rms * a_rms)
    else:
        gm_term = loop_entry["gm"] * mlp_delta
    out = a_f + loop_entry["gs_tanh"] * (s_matched - a_f) + gm_term
    return out.to(dtype=anchor.dtype)


def apply_loop_cd_hidden(
    final_state: torch.Tensor,
    ref_state: torch.Tensor,
    omega: float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-graph-safe LoopCD-Hidden (arXiv:2610.02185) with FP32 RMS rescaling."""
    if omega == 0.0:
        return final_state
    mf = final_state.float()
    rf = ref_state.float()
    pushed = mf + float(omega) * (mf - rf)
    rms_mf = torch.sqrt(mf.pow(2).mean(dim=-1, keepdim=True) + eps)
    rms_pushed = torch.sqrt(pushed.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = pushed * (rms_mf / rms_pushed)
    return out.to(dtype=final_state.dtype)
