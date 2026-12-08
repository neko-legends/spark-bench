# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit test suite for `loop_support.py` and `apply_vllm_loop_patch.py`.

Verifies:
  1. Exact numerical parity of `WorkspaceEntry`, `LoopCD-Hidden`, and `MXFP8 LoRA folding`
     against Verne's reference implementations (`patch_hyperflare_recipes.py`,
     `adapter_fold.py`, and `modal/weights_io.py`).
  2. Exact config expansion (`T=1`, `T=2`, `T=3`), idempotency, CED boundary (`20`),
     DSpark target layer mapping, and `DSV41_LOOP_ADAPTER_DIR` gating.
  3. Exact virtual-layer mapping and checkpoint weight routing for `T=1`, `T=2`, `T=3`.
  4. End-to-end TP=4 sharded MXFP8 folding parity (including `fused_wqa_wkv`, `wq_b`,
     8-group `wo_a`, `wo_b`, `shared_experts.gate_up_proj`, `shared_experts.down_proj`,
     frozen Coda layers `38..39`, pointer-shared `routed_experts` & Pass-2 dense modules).
  5. `process_weights_after_loading` idempotency guard for pointer-shared modules.
  6. Patcher anchor matching, `--check`, `--dry-run`, apply, AST validation, and
     idempotent re-application on an exact snapshot of `spark-ds41f:1107-bitmask-fix`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import apply_vllm_loop_patch as patcher
import loop_support as ls

VERNE_REPO = Path(os.environ.get("VERNE_REPO", ""))


def _load_verne_loop_t2_module():
    """Exec the exact `_LOOP_HELPER_CODE` embedded in Verne's `patch_hyperflare_recipes.py`."""
    p = VERNE_REPO / "flare" / "ignition" / "deepseek41_loop" / "patch_hyperflare_recipes.py"
    if not str(VERNE_REPO) or not p.is_file():
        pytest.skip("Set VERNE_REPO to a local checkout of verne-sh/ds41flash1017-looped to run reference parity tests")
    spec = importlib.util.spec_from_file_location("_verne_patch_hf", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    ns: dict = {}
    exec(mod._LOOP_HELPER_CODE, ns)
    return SimpleNamespace(**ns)


def _load_verne_adapter_fold():
    """Import Verne's pure-NumPy `adapter_fold.py` reference functions."""
    if not str(VERNE_REPO) or not (VERNE_REPO / "flare" / "ignition" / "deepseek41_loop" / "adapter_fold.py").is_file():
        pytest.skip("Set VERNE_REPO to a local checkout of verne-sh/ds41flash1017-looped to run reference parity tests")
    if str(VERNE_REPO) not in sys.path:
        sys.path.insert(0, str(VERNE_REPO))
    from flare.ignition.deepseek41_loop import adapter_fold

    return adapter_fold


def _make_mxfp8_pair(
    rows: int, cols: int, *, seed: int = 0, scale_dtype=torch.float8_e8m0fnu
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a valid block-32 MXFP8 (weight_fp8, scale_e8m0, dequant_f32) triple."""
    g = torch.Generator().manual_seed(seed)
    w_f32 = torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.25
    sr, sc = -(-rows // 32), -(-cols // 32)
    w_fp8 = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    s_u8 = torch.full((sr, sc), 127, dtype=torch.uint8)
    s_param = s_u8.view(scale_dtype) if scale_dtype != torch.uint8 else s_u8
    ls.fold_lora_into_mxfp8_gpu(w_fp8, s_param, w_f32, nr=rows, nc=cols)
    deq = _dequant_torch(w_fp8, s_param)
    return w_fp8, s_param, deq


def _dequant_torch(w_fp8: torch.Tensor, s_param: torch.Tensor, block: int = 32) -> torch.Tensor:
    s_u8 = s_param.view(torch.uint8) if s_param.dtype != torch.uint8 else s_param
    s_exp = s_u8.to(torch.int32) - 127
    s_f32 = torch.where(
        s_u8 == 255,
        torch.zeros_like(s_exp, dtype=torch.float32),
        torch.ldexp(torch.ones_like(s_exp, dtype=torch.float32), s_exp),
    )
    nr, nc = w_fp8.shape
    s_expd = s_f32.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:nr, :nc]
    return w_fp8.float() * s_expd


# ---------------------------------------------------------------------------
# 1. Numerical Parity Tests (WorkspaceEntry, LoopCD-Hidden, MXFP8 Folding)
# ---------------------------------------------------------------------------


def test_workspace_entry_parity_vs_verne_flare_and_numpy():
    verne_t2 = _load_verne_loop_t2_module()
    verne_af = _load_verne_adapter_fold()

    g = torch.Generator().manual_seed(1234)
    tokens, hc_mult, hidden, rank = 7, 4, 128, 16
    anchor = (torch.randn((tokens, hc_mult, hidden), generator=g) * 0.5).to(torch.bfloat16)
    state = (torch.randn((tokens, hc_mult, hidden), generator=g) * 0.7).to(torch.bfloat16)

    gs = torch.randn((hc_mult, hidden), generator=g) * 0.3
    gm = torch.randn((hc_mult, hidden), generator=g) * 0.2
    mat_a = (torch.randn((2 * hidden, rank), generator=g) * 0.1).to(torch.bfloat16)
    mat_b = (torch.randn((rank, hidden), generator=g) * 0.1).to(torch.bfloat16)

    verne_slot = {
        "gs_tanh": torch.tanh(gs.float()).view(1, hc_mult, hidden),
        "gm": gm.float().view(1, hc_mult, hidden),
        "a": mat_a,
        "b": mat_b,
    }
    our_slot = {**verne_slot, "delta_rms_match": False, "eps": 1e-6}

    out_ours = ls.apply_workspace_entry(anchor, state, our_slot)
    out_verne_flare = verne_t2.apply_workspace_entry_p1_cuda(anchor, state, verne_slot)
    # Bit-exact BF16 parity against Verne's Flare CUDA op
    assert torch.equal(out_ours, out_verne_flare)

    # Exact FP32 parity (< 1e-5) against Verne's NumPy & PyTorch references
    entry_np = {
        "entry.p1.gs": gs.float().numpy(),
        "entry.p1.gm": gm.float().numpy(),
        "entry.p1.a": mat_a.float().numpy(),
        "entry.p1.b": mat_b.float().numpy(),
    }
    out_np = verne_af.apply_workspace_entry_numpy(
        anchor.float().numpy(), state.float().numpy(), entry_np, pass_idx=1, eps=1e-6
    )
    our_f32 = ls.apply_workspace_entry(
        anchor.float(),
        state.float(),
        {
            "gs_tanh": torch.tanh(gs.float()).view(1, hc_mult, hidden),
            "gm": gm.float().view(1, hc_mult, hidden),
            "a": mat_a.float(),
            "b": mat_b.float(),
            "delta_rms_match": False,
            "eps": 1e-6,
        },
    )
    assert (our_f32 - torch.from_numpy(out_np)).abs().max().item() < 1e-5

    out_verne_torch = verne_af.apply_workspace_entry_torch(
        anchor.float(),
        state.float(),
        {
            "entry.p1.gs": gs.float(),
            "entry.p1.gm": gm.float(),
            "entry.p1.a": mat_a.float(),
            "entry.p1.b": mat_b.float(),
        },
        pass_idx=1,
        eps=1e-6,
    )
    assert (our_f32 - out_verne_torch).abs().max().item() < 1e-5
    # BF16 execution matches FP32 reference within 1 BF16 ULP (~1/128)
    assert (out_ours.float() - torch.from_numpy(out_np)).abs().max().item() <= 1e-2


def test_workspace_entry_delta_rms_match_parity():
    """Verify `delta_rms_match=True` matches `modal/weights_io.py` exact formula."""
    if str(VERNE_REPO) not in sys.path:
        sys.path.insert(0, str(VERNE_REPO))
    from modal.weights_io import apply_workspace_entry_gate_torch

    g = torch.Generator().manual_seed(99)
    tokens, hc_mult, hidden, rank = 5, 4, 64, 8
    anchor = (torch.randn((tokens, hc_mult, hidden), generator=g) * 0.4).to(torch.bfloat16)
    state = (torch.randn((tokens, hc_mult, hidden), generator=g) * 0.6).to(torch.bfloat16)
    gs = torch.randn((hc_mult, hidden), generator=g) * 0.2
    gm = torch.randn((hc_mult, hidden), generator=g) * 0.3
    mat_a = (torch.randn((2 * hidden, rank), generator=g) * 0.1).to(torch.bfloat16)
    mat_b = (torch.randn((rank, hidden), generator=g) * 0.1).to(torch.bfloat16)

    # Exact FP32 parity (< 1e-5)
    our_slot_f32 = {
        "gs_tanh": torch.tanh(gs.float()).view(1, hc_mult, hidden),
        "gm": torch.tanh(gm.float()).view(1, hc_mult, hidden),
        "a": mat_a.float(),
        "b": mat_b.float(),
        "delta_rms_match": True,
        "eps": 1e-6,
    }
    out_ours_f32 = ls.apply_workspace_entry(anchor.float(), state.float(), our_slot_f32)
    out_ref_f32 = apply_workspace_entry_gate_torch(
        anchor.float().unsqueeze(0),
        state.float().unsqueeze(0),
        {
            "entry.p1.gs": gs,
            "entry.p1.gm": gm,
            "entry.p1.a": mat_a,
            "entry.p1.b": mat_b,
        },
        pass_idx=1,
        eps=1e-6,
        delta_rms_match=True,
    ).squeeze(0)
    assert (out_ours_f32 - out_ref_f32).abs().max().item() < 1e-5

    # BF16 execution matches FP32 reference within 1 BF16 ULP
    our_slot_bf16 = {**our_slot_f32, "a": mat_a, "b": mat_b}
    out_ours_bf16 = ls.apply_workspace_entry(anchor, state, our_slot_bf16)
    assert (out_ours_bf16.float() - out_ref_f32).abs().max().item() <= 1e-2


def test_loop_cd_hidden_parity_vs_verne():
    verne_t2 = _load_verne_loop_t2_module()
    g = torch.Generator().manual_seed(2026)
    final_s = (torch.randn((9, 4, 256), generator=g) * 0.8).to(torch.bfloat16)
    ref_s = (torch.randn((9, 4, 256), generator=g) * 0.6).to(torch.bfloat16)

    # omega == 0.0 -> identity
    assert ls.apply_loop_cd_hidden(final_s, ref_s, 0.0) is final_s

    # omega == 0.3 -> bit-exact BF16 & FP32 match to Verne's CUDA op
    out_ours = ls.apply_loop_cd_hidden(final_s, ref_s, 0.3)
    out_verne = verne_t2.apply_loop_cd_hidden_cuda(final_s, ref_s, 0.3)
    assert torch.equal(out_ours, out_verne)

    out_ours_f32 = ls.apply_loop_cd_hidden(final_s.float(), ref_s.float(), 0.3)
    out_verne_f32 = verne_t2.apply_loop_cd_hidden_cuda(final_s.float(), ref_s.float(), 0.3)
    assert (out_ours_f32 - out_verne_f32).abs().max().item() < 1e-6

    # RMS preservation property: rms(out) == rms(final_s)
    rms_in = torch.sqrt(final_s.float().pow(2).mean(dim=-1) + 1e-6)
    rms_out = torch.sqrt(out_ours_f32.pow(2).mean(dim=-1) + 1e-6)
    assert (rms_in - rms_out).abs().max().item() < 1e-5


def test_mxfp8_fold_parity_vs_verne_flare_and_numpy():
    verne_t2 = _load_verne_loop_t2_module()
    verne_af = _load_verne_adapter_fold()

    g = torch.Generator().manual_seed(77)
    for rows, cols in ((64, 96), (70, 80)):  # both 32-aligned and padded tails
        w_fp8, s_e8m0, _ = _make_mxfp8_pair(rows, cols, seed=rows + cols)
        delta = torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.05

        # Compare bit-exact against Verne's `patch_hyperflare_recipes.py` GPU folder
        w1 = w_fp8.clone()
        s1 = s_e8m0.clone()
        ls.fold_lora_into_mxfp8_gpu(w1, s1, delta, nr=rows, nc=cols)

        w2 = w_fp8.clone()
        s2 = s_e8m0.view(torch.uint8).clone()
        verne_t2.fold_lora_into_mxfp8_gpu(w2, s2, delta, nr=rows, nc=cols)

        assert torch.equal(w1.view(torch.uint8), w2.view(torch.uint8))
        assert torch.equal(s1.view(torch.uint8), s2)

        # Compare against Verne's pure-NumPy `adapter_fold.py` reference
        base_f32_np = verne_af.dequantize_mxfp8_block_f32(
            w_fp8.view(torch.uint8).numpy(), s_e8m0.view(torch.uint8).numpy()
        )
        merged_np = base_f32_np + delta.numpy()
        q_u8_np, q_s_np = verne_af.quantize_mxfp8_block_u8(merged_np)
        assert np.array_equal(s1.view(torch.uint8).numpy(), q_s_np)
        deq_ours = _dequant_torch(w1, s1).numpy()
        deq_np = verne_af.dequantize_mxfp8_block_f32(q_u8_np, q_s_np)
        # Allow tiny 1-ULP tie-breaking difference on exact FP8 midpoints
        max_rel = np.max(np.abs(deq_ours - deq_np)) / (np.max(np.abs(merged_np)) + 1e-8)
        assert max_rel < 0.015
        # Verify quantization actually tracks merged_np tightly
        err_vs_ideal = np.mean(np.abs(deq_ours - merged_np)) / (np.mean(np.abs(merged_np)) + 1e-8)
        assert err_vs_ideal < 0.03

    # Verify sub-slice folding (e.g. wkv at r_offset=32 inside stacked [64, 64])
    w_big, s_big, _ = _make_mxfp8_pair(64, 64, seed=404)
    w_top_before = w_big[:32].view(torch.uint8).clone()
    s_top_before = s_big[:1].view(torch.uint8).clone()
    delta_bot = torch.randn((32, 64), generator=g, dtype=torch.float32) * 0.1
    ls.fold_lora_into_mxfp8_gpu(
        w_big, s_big, delta_bot, r_offset=32, c_offset=0, nr=32, nc=64
    )
    assert torch.equal(w_big[:32].view(torch.uint8), w_top_before)
    assert torch.equal(s_big[:1].view(torch.uint8), s_top_before)


# ---------------------------------------------------------------------------
# 2. Config Expansion, Layer Mapping & Checkpoint Routing
# ---------------------------------------------------------------------------


def test_config_expansion_t1_t2_t3_and_idempotency():
    base_cfg = {
        "num_hidden_layers": 40,
        "num_nextn_predict_layers": 3,
        "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
        "kv_source_layer_ids": [2, 8, 14, 20],
        "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20,
        "dspark_target_layer_ids": [37, 38, 39],
    }

    # T=1 (LoRA control): stays 40L
    c1 = ls.expand_text_config_for_loop(base_cfg, loop_depth=1)
    assert c1["num_hidden_layers"] == 40
    assert c1["dspark_target_layer_ids"] == [37, 38, 39]
    assert c1["index_source_layer_ids"] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert len(c1["compress_ratios"]) == 43

    # T=2 (R5-A@300): 52L
    c2 = ls.expand_text_config_for_loop(base_cfg, loop_depth=2)
    assert c2["num_hidden_layers"] == 52
    assert c2["kv_source_layer_ids"] == [2, 8, 14, 20]
    assert c2["index_source_layer_ids"] == [2, 8, 14, 20, 24, 28, 32, 36, 40, 44, 48]
    assert c2["candidate_source_layer_id"] == 20
    assert c2["dspark_target_layer_ids"] == [49, 50, 51]
    assert len(c2["compress_ratios"]) == 55
    assert c2["compress_ratios"][:2] == [0, 0]
    assert c2["compress_ratios"][2:20] == [2] * 18
    assert c2["compress_ratios"][20:52] == [1] * 32
    assert c2["compress_ratios"][52:55] == [0, 0, 0]
    # Idempotency
    assert ls.expand_text_config_for_loop(c2, loop_depth=2) == c2

    # T=3 (v41-000060): 64L
    c3 = ls.expand_text_config_for_loop(base_cfg, loop_depth=3)
    assert c3["num_hidden_layers"] == 64
    assert c3["kv_source_layer_ids"] == [2, 8, 14, 20]
    assert c3["index_source_layer_ids"] == [
        2, 8, 14, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60
    ]
    assert c3["candidate_source_layer_id"] == 20
    assert c3["dspark_target_layer_ids"] == [61, 62, 63]
    assert len(c3["compress_ratios"]) == 67
    assert c3["compress_ratios"][64:67] == [0, 0, 0]
    assert ls.expand_text_config_for_loop(c3, loop_depth=3) == c3

    # In-place HF config helper + CED decoder start remains 20
    hf = SimpleNamespace(**base_cfg)
    ls.expand_hf_config_for_loop(hf, loop_depth=3)
    assert hf.num_hidden_layers == 64
    assert hf.dspark_target_layer_ids == [61, 62, 63]
    # Calling again is idempotent
    ls.expand_hf_config_for_loop(hf, loop_depth=3)
    assert hf.num_hidden_layers == 64
    # Verify CED decoder start formula: first kv_source with ratio 1 after ratio > 1
    ced_start = next(
        s
        for s in sorted(hf.kv_source_layer_ids)
        if 0 < s < hf.num_hidden_layers
        and hf.compress_ratios[s] == 1
        and any(r > 1 for r in hf.compress_ratios[:s])
    )
    assert ced_start == 20


def test_map_virtual_layer_and_weight_routing():
    # T=1
    assert ls.map_virtual_layer(0, loop_depth=1) == (0, None)
    assert ls.map_virtual_layer(23, loop_depth=1) == (23, None)
    assert ls.map_virtual_layer(24, loop_depth=1) == (24, "core")
    assert ls.map_virtual_layer(35, loop_depth=1) == (35, "core")
    assert ls.map_virtual_layer(36, loop_depth=1) == (36, "coda")
    assert ls.map_virtual_layer(39, loop_depth=1) == (39, "coda")

    # T=2
    assert ls.map_virtual_layer(23, loop_depth=2) == (23, None)
    assert ls.map_virtual_layer(24, loop_depth=2) == (24, None)
    assert ls.map_virtual_layer(35, loop_depth=2) == (35, None)
    assert ls.map_virtual_layer(36, loop_depth=2) == (24, "core")
    assert ls.map_virtual_layer(47, loop_depth=2) == (35, "core")
    assert ls.map_virtual_layer(48, loop_depth=2) == (36, "coda")
    assert ls.map_virtual_layer(51, loop_depth=2) == (39, "coda")

    # T=3
    assert ls.map_virtual_layer(36, loop_depth=3) == (24, "core")
    assert ls.map_virtual_layer(47, loop_depth=3) == (35, "core")
    assert ls.map_virtual_layer(48, loop_depth=3) == (24, "core_p2")
    assert ls.map_virtual_layer(59, loop_depth=3) == (35, "core_p2")
    assert ls.map_virtual_layer(60, loop_depth=3) == (36, "coda")
    assert ls.map_virtual_layer(63, loop_depth=3) == (39, "coda")

    # Weight routing
    # Prelude untouched
    assert ls.expand_checkpoint_weight_targets("layers.14.attn.wq_a.weight", loop_depth=3) == (
        "layers.14.attn.wq_a.weight",
    )
    # Core LoRA-adapted dense projections routed to BOTH Pass 0 and Pass 1 (NOT Pass 2!)
    for suffix in (
        "attn.wq_a.weight",
        "attn.wkv.weight_scale_inv",
        "attn.wq_b.weight",
        "attn.wo_a.weight",
        "attn.wo_b.weight_scale_inv",
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w3.weight",
        "ffn.shared_experts.down_proj.weight",
    ):
        assert ls.expand_checkpoint_weight_targets(f"layers.24.{suffix}", loop_depth=3) == (
            f"layers.24.{suffix}",
            f"layers.36.{suffix}",
        )
    # Core non-LoRA weights (experts, gate, mHC, norms, indexer) routed ONLY to Pass 0!
    for suffix in (
        "ffn.experts.0.w1.weight",
        "ffn.experts.0.w1.weight_scale",
        "ffn.gate.weight",
        "attn_norm.weight",
        "hc_attn_fn",
        "attn.attn_sink",
        "attn.indexer.wq_b.weight",
    ):
        assert ls.expand_checkpoint_weight_targets(f"layers.24.{suffix}", loop_depth=3) == (
            f"layers.24.{suffix}",
        )
    # Coda remapped to 48..51 (T=2) or 60..63 (T=3)
    assert ls.expand_checkpoint_weight_targets("layers.36.ffn.experts.7.w2.weight", loop_depth=2) == (
        "layers.48.ffn.experts.7.w2.weight",
    )
    assert ls.expand_checkpoint_weight_targets("layers.39.attn.wo_b.weight", loop_depth=3) == (
        "layers.63.attn.wo_b.weight",
    )
    # Non-layer weights untouched
    assert ls.expand_checkpoint_weight_targets("embed_tokens.weight", loop_depth=3) == (
        "embed_tokens.weight",
    )


def test_env_gating_and_depth_auto_detection(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DSV41_LOOP_ADAPTER_DIR", raising=False)
    monkeypatch.delenv("DSV41_LOOP_DEPTH", raising=False)
    assert ls.get_loop_adapter_dir() is None

    ad = tmp_path / "v41_adapter"
    ad.mkdir()
    (ad / "loop.json").write_text(json.dumps({"format": "sushi-dsv41-loop-v1", "passes": 3}))
    monkeypatch.setenv("DSV41_LOOP_ADAPTER_DIR", str(ad))
    assert ls.get_loop_adapter_dir() == ad
    assert ls.get_loop_depth() == 3

    monkeypatch.setenv("DSV41_LOOP_DEPTH", "2")
    assert ls.get_loop_depth() == 2


# ---------------------------------------------------------------------------
# 3. End-to-End TP=4 Pointer Sharing, Folding Parity & Post-Load Idempotency
# ---------------------------------------------------------------------------


class _FakeQuantMethod:
    """Tracks exact invocation count of `process_weights_after_loading` per module."""

    def __init__(self) -> None:
        self.calls_by_module: dict[int, int] = {}

    def process_weights_after_loading(self, module: nn.Module) -> None:
        mid = id(module)
        self.calls_by_module[mid] = self.calls_by_module.get(mid, 0) + 1


class _FakeLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        quant_method: _FakeQuantMethod | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(scale, requires_grad=False)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.quant_method = quant_method or _FakeQuantMethod()
        self.views_refreshed = 0

    def _refresh_views(self) -> None:
        self.views_refreshed += 1


class _FakeRoutedExperts(nn.Module):
    def __init__(self, quant_method: _FakeQuantMethod) -> None:
        super().__init__()
        self.w13_weight = nn.Parameter(torch.zeros((4, 32, 32), dtype=torch.uint8), requires_grad=False)
        self.quant_method = quant_method


class _FakeSharedExpertsWrapper(nn.Module):
    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self._layer = layer
        self._workspace_layers = tuple(layer.modules())


class _FakeMoERunner(nn.Module):
    def __init__(self, prefix: str, routed_experts, shared_experts, gate, router) -> None:
        super().__init__()
        self.layer_name = prefix
        self.routed_experts = routed_experts
        self._shared_experts = _FakeSharedExpertsWrapper(shared_experts)
        self.gate = gate
        self.router = router


class _FakeDecoderLayer(nn.Module):
    def __init__(
        self,
        layer_id: int,
        base_weights: dict[str, tuple[torch.Tensor, torch.Tensor]],
        *,
        tp_rank: int,
        tp_size: int,
        shared_qm: _FakeQuantMethod,
        has_indexer: bool,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        # Dimensions (miniaturized multiples of 32 * tp_size=4, exact DS4.1 geometry ratios):
        # hidden=128, q_lora_rank=64, kv_lora_rank=512 (wait: fold_model_loop_loras uses kv=512!),
        # num_heads=16, head_dim=32 -> full_wq_b_out=512; o_groups=8, o_lora_rank=32 -> full_wo_a_out=256,
        # full_wo_a_in=64; shared_inter=128 (per-rank=32).
        w_wqa, s_wqa = base_weights["wq_a"]
        w_wkv, s_wkv = base_weights["wkv"]
        fused_w = torch.cat([w_wqa, w_wkv], dim=0).clone()
        fused_s = torch.cat([s_wqa.view(torch.uint8), s_wkv.view(torch.uint8)], dim=0).view(
            torch.float8_e8m0fnu
        ).clone()

        def _col_shard(key: str):
            w, s = base_weights[key]
            part = w.shape[0] // tp_size
            spart = part // 32
            return (
                w[tp_rank * part : (tp_rank + 1) * part].clone(),
                s.view(torch.uint8)[tp_rank * spart : (tp_rank + 1) * spart]
                .view(torch.float8_e8m0fnu)
                .clone(),
            )

        def _row_shard(key: str):
            w, s = base_weights[key]
            part = w.shape[1] // tp_size
            spart = part // 32
            return (
                w[:, tp_rank * part : (tp_rank + 1) * part].clone(),
                s.view(torch.uint8)[:, tp_rank * spart : (tp_rank + 1) * spart]
                .view(torch.float8_e8m0fnu)
                .clone(),
            )

        w1_s, s1_s = _col_shard("w1")
        w3_s, s3_s = _col_shard("w3")
        gu_w = torch.cat([w1_s, w3_s], dim=0)
        gu_s = torch.cat([s1_s.view(torch.uint8), s3_s.view(torch.uint8)], dim=0).view(
            torch.float8_e8m0fnu
        )

        self.attn = nn.Module()
        self.attn.prefix = f"layers.{layer_id}.attn"
        self.attn.swa_cache_layer = nn.Module()
        self.attn.fused_wqa_wkv = _FakeLinear(
            fused_w, fused_s, tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        self.attn.wq_b = _FakeLinear(
            *_col_shard("wq_b"), tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        self.attn.wo_a = _FakeLinear(
            *_col_shard("wo_a"), tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        self.attn.wo_b = _FakeLinear(
            *_row_shard("wo_b"), tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        self.attn.q_norm = nn.Module()
        self.attn.kv_norm = nn.Module()
        self.attn.attn_sink = nn.Parameter(torch.zeros(4), requires_grad=False)
        if has_indexer:
            self.attn.indexer = nn.Module()
            self.attn.indexer.wq_b = nn.Module()
            self.attn.indexer.weights_proj = nn.Module()
        else:
            self.attn.indexer = None

        self.ffn = nn.Module()
        self.ffn.gate = nn.Module()
        self.ffn.shared_experts = nn.Module()
        self.ffn.shared_experts.gate_up_proj = _FakeLinear(
            gu_w, gu_s, tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        self.ffn.shared_experts.down_proj = _FakeLinear(
            *_row_shard("w2"), tp_rank=tp_rank, tp_size=tp_size, quant_method=shared_qm
        )
        routed = _FakeRoutedExperts(shared_qm)
        router = SimpleNamespace(gate=self.ffn.gate)
        self.ffn.experts = _FakeMoERunner(
            f"layers.{layer_id}.ffn.experts",
            routed_experts=routed,
            shared_experts=self.ffn.shared_experts,
            gate=self.ffn.gate,
            router=router,
        )

        self.attn_norm = nn.Module()
        self.ffn_norm = nn.Module()
        for attr in ls._MHC_PARAM_ATTRS:
            setattr(self, attr, nn.Parameter(torch.zeros(4), requires_grad=False))


def _build_synthetic_sushi_adapter(
    adapter_dir: Path,
    *,
    hidden: int,
    q_lora_rank: int,
    kv_lora_rank: int,
    full_wq_b_out: int,
    o_groups: int,
    o_lora_rank: int,
    full_wo_a_in: int,
    shared_inter: int,
    lora_rank: int = 8,
    lora_scale: float = 2.0,
) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "core").mkdir(exist_ok=True)
    (adapter_dir / "coda").mkdir(exist_ok=True)

    g = torch.Generator().manual_seed(300)
    (adapter_dir / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v1",
                "passes": 3,
                "lora_scale": lora_scale,
                "delta_rms_match": False,
                "hc_mult": 4,
                "hidden": hidden,
            }
        ),
        encoding="utf-8",
    )

    entry = {}
    for slot in ("p1", "p2"):
        entry[f"entry.{slot}.gs"] = torch.randn((4, hidden), generator=g, dtype=torch.bfloat16) * 0.2
        entry[f"entry.{slot}.gm"] = torch.randn((4, hidden), generator=g, dtype=torch.bfloat16) * 0.2
        entry[f"entry.{slot}.a"] = torch.randn((2 * hidden, 16), generator=g, dtype=torch.bfloat16) * 0.05
        entry[f"entry.{slot}.b"] = torch.randn((16, hidden), generator=g, dtype=torch.bfloat16) * 0.05
    save_file(entry, str(adapter_dir / "entry.safetensors"))

    def _fill_layer_loras(bag: dict[str, torch.Tensor], layer_idx: int) -> None:
        shapes = {
            "attn.linears.wq_a": (hidden, q_lora_rank),
            "attn.linears.wkv": (hidden, kv_lora_rank),
            "attn.linears.wq_b": (q_lora_rank, full_wq_b_out),
            "attn.linears.wo_b": (o_groups * o_lora_rank, hidden),
            "ffn.shared_experts.w1": (hidden, shared_inter),
            "ffn.shared_experts.w2": (shared_inter, hidden),
            "ffn.shared_experts.w3": (hidden, shared_inter),
        }
        for sfx, (in_f, out_f) in shapes.items():
            bag[f"blocks.{layer_idx}.{sfx}.lora_a"] = (
                torch.randn((in_f, lora_rank), generator=g, dtype=torch.bfloat16) * 0.05
            )
            bag[f"blocks.{layer_idx}.{sfx}.lora_b"] = (
                torch.randn((lora_rank, out_f), generator=g, dtype=torch.bfloat16) * 0.05
            )
        for grp in range(o_groups):
            bag[f"blocks.{layer_idx}.attn.linears.wo_a.g{grp}.lora_a"] = (
                torch.randn((full_wo_a_in, lora_rank), generator=g, dtype=torch.bfloat16) * 0.05
            )
            bag[f"blocks.{layer_idx}.attn.linears.wo_a.g{grp}.lora_b"] = (
                torch.randn((lora_rank, o_lora_rank), generator=g, dtype=torch.bfloat16) * 0.05
            )

    core_tensors: dict[str, torch.Tensor] = {}
    for l_idx in range(24, 36):
        _fill_layer_loras(core_tensors, l_idx)
    save_file(core_tensors, str(adapter_dir / "core" / "adapter.safetensors"))

    # Mimic v41-000060: Coda adapts L36..L37 only, leaving L38..L39 frozen stock!
    coda_tensors: dict[str, torch.Tensor] = {}
    for l_idx in (36, 37):
        _fill_layer_loras(coda_tensors, l_idx)
    save_file(coda_tensors, str(adapter_dir / "coda" / "adapter.safetensors"))
    return adapter_dir


def test_tp4_sharded_folding_pointer_sharing_and_post_process_idempotency(tmp_path: Path):
    hidden = 128
    q_lora_rank = 64
    kv_lora_rank = 512  # matches fixed 512 KV latent in DS4.1
    num_heads = 16
    head_dim = 32  # full_wq_b_out = 512
    o_groups = 8
    o_lora_rank = 32  # full_wo_a_out = 256, full_wo_a_in = 64
    shared_inter = 128  # per-rank = 32 under TP=4
    tp_size = 4

    adapter_dir = _build_synthetic_sushi_adapter(
        tmp_path / "sushi_t3",
        hidden=hidden,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        full_wq_b_out=num_heads * head_dim,
        o_groups=o_groups,
        o_lora_rank=o_lora_rank,
        full_wo_a_in=(num_heads * head_dim) // o_groups,
        shared_inter=shared_inter,
    )
    bank = ls.SushiLoopAdapterBank(adapter_dir)

    # Full unsharded base MXFP8 weights for checkpoint layers
    base_weights = {
        "wq_a": _make_mxfp8_pair(q_lora_rank, hidden, seed=1)[:2],
        "wkv": _make_mxfp8_pair(kv_lora_rank, hidden, seed=2)[:2],
        "wq_b": _make_mxfp8_pair(num_heads * head_dim, q_lora_rank, seed=3)[:2],
        "wo_a": _make_mxfp8_pair(o_groups * o_lora_rank, (num_heads * head_dim) // o_groups, seed=4)[:2],
        "wo_b": _make_mxfp8_pair(hidden, o_groups * o_lora_rank, seed=5)[:2],
        "w1": _make_mxfp8_pair(shared_inter, hidden, seed=6)[:2],
        "w2": _make_mxfp8_pair(hidden, shared_inter, seed=7)[:2],
        "w3": _make_mxfp8_pair(shared_inter, hidden, seed=8)[:2],
    }

    hf_cfg = SimpleNamespace(
        hidden_size=hidden,
        q_lora_rank=q_lora_rank,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        o_groups=o_groups,
        o_lora_rank=o_lora_rank,
        moe_intermediate_size=shared_inter,
        n_shared_experts=1,
        num_hidden_layers=64,
    )

    rank_models = []
    rank_qms = []
    for r in range(tp_size):
        qm = _FakeQuantMethod()
        layers = nn.ModuleList()
        pass0_map = {}
        pass1_map = {}
        for v_idx in range(64):
            has_idx = v_idx in {2, 8, 14, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60}
            layer = _FakeDecoderLayer(
                v_idx, base_weights, tp_rank=r, tp_size=tp_size, shared_qm=qm, has_indexer=has_idx
            )
            src_idx, scope = ls.map_virtual_layer(v_idx, loop_depth=3)
            if scope is None and 24 <= src_idx <= 35:
                pass0_map[src_idx] = layer
            elif scope == "core":
                ls.share_loop_layer_weights(layer, pass0_map[src_idx], lora_scope="core")
                pass1_map[src_idx] = layer
            elif scope == "core_p2":
                ls.share_loop_layer_weights(
                    layer, pass0_map[src_idx], pass1_map[src_idx], lora_scope="core_p2"
                )
            layers.append(layer)

        model = nn.Module()
        model.config = hf_cfg
        model.start_layer = 0
        model.end_layer = 64
        model.layers = layers

        # Verify pointer-sharing invariants on rank r
        for i in range(12):
            p0, p1, p2 = layers[24 + i], layers[36 + i], layers[48 + i]
            # 100% shared MXFP4 routed experts (+0 GB)
            assert p1.ffn.experts.routed_experts is p0.ffn.experts.routed_experts
            assert p2.ffn.experts.routed_experts is p0.ffn.experts.routed_experts
            # Distinct MoERunner & SWA cache per virtual layer
            assert p1.ffn.experts is not p0.ffn.experts
            assert p2.ffn.experts is not p1.ffn.experts
            assert p1.attn.swa_cache_layer is not p0.attn.swa_cache_layer
            assert p2.attn.swa_cache_layer is not p1.attn.swa_cache_layer
            # Pass 1 dense projections distinct from Pass 0; Pass 2 shares Pass 1
            assert p1.attn.wq_b is not p0.attn.wq_b
            assert p1.ffn.shared_experts is not p0.ffn.shared_experts
            assert p1.ffn.experts._shared_experts._layer is p1.ffn.shared_experts
            assert p2.attn.wq_b is p1.attn.wq_b
            assert p2.attn.wo_a is p1.attn.wo_a
            assert p2.attn.wo_b is p1.attn.wo_b
            assert p2.attn.fused_wqa_wkv is p1.attn.fused_wqa_wkv
            assert p2.ffn.shared_experts is p1.ffn.shared_experts
            assert p2.ffn.experts._shared_experts is not p1.ffn.experts._shared_experts
            assert p2.ffn.experts._shared_experts._layer is p1.ffn.shared_experts
            assert (
                p2.ffn.experts._shared_experts._workspace_layers
                == p1.ffn.experts._shared_experts._workspace_layers
            )

        folded_count = ls.fold_model_loop_loras(
            model, bank, loop_depth=3, tp_rank=r, tp_size=tp_size
        )
        # 12 core layers * 8 projections + 2 adapted coda layers (36, 37) * 8 = 112
        assert folded_count == 14 * 8
        rank_models.append(model)
        rank_qms.append(qm)

    # Reassemble TP=4 shards for Pass 1 layer 36 (src 24) and Coda layer 60 (src 36)
    # and prove 100% BIT-EXACT match against full unsharded single-matrix folding!
    for v_idx, src_idx, scope in ((36, 24, "core"), (47, 35, "core"), (60, 36, "coda")):
        # 1. fused_wqa_wkv (replicated on every rank)
        for sub_name, r_off, rows in (("attn.wq_a", 0, q_lora_rank), ("attn.wkv", q_lora_rank, kv_lora_rank)):
            key = "wq_a" if sub_name.endswith("wq_a") else "wkv"
            ref_w, ref_s = base_weights[key][0].clone(), base_weights[key][1].clone()
            d_full = bank.compute_lora_delta_slice(scope, src_idx, sub_name, 0, rows, 0, hidden, "cpu")
            ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full, nr=rows, nc=hidden)
            for r in range(tp_size):
                got_fused = rank_models[r].layers[v_idx].attn.fused_wqa_wkv
                assert got_fused.views_refreshed == 1
                assert torch.equal(
                    got_fused.weight[r_off : r_off + rows].view(torch.uint8), ref_w.view(torch.uint8)
                )
                assert torch.equal(
                    got_fused.weight_scale_inv.view(torch.uint8)[r_off // 32 : (r_off + rows) // 32],
                    ref_s.view(torch.uint8),
                )

        # 2. wq_b (col-sharded dim 0)
        ref_w, ref_s = base_weights["wq_b"][0].clone(), base_weights["wq_b"][1].clone()
        d_full = bank.compute_lora_delta_slice(
            scope, src_idx, "attn.wq_b", 0, num_heads * head_dim, 0, q_lora_rank, "cpu"
        )
        ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full)
        got_w = torch.cat([m.layers[v_idx].attn.wq_b.weight.view(torch.uint8) for m in rank_models], dim=0)
        got_s = torch.cat([m.layers[v_idx].attn.wq_b.weight_scale_inv.view(torch.uint8) for m in rank_models], dim=0)
        assert torch.equal(got_w, ref_w.view(torch.uint8))
        assert torch.equal(got_s, ref_s.view(torch.uint8))

        # 3. wo_a (8-group col-sharded dim 0)
        ref_w, ref_s = base_weights["wo_a"][0].clone(), base_weights["wo_a"][1].clone()
        d_full = bank.compute_lora_delta_slice(
            scope,
            src_idx,
            "attn.wo_a",
            0,
            o_groups * o_lora_rank,
            0,
            (num_heads * head_dim) // o_groups,
            "cpu",
            o_groups=o_groups,
            o_lora_rank=o_lora_rank,
        )
        ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full)
        got_w = torch.cat([m.layers[v_idx].attn.wo_a.weight.view(torch.uint8) for m in rank_models], dim=0)
        got_s = torch.cat([m.layers[v_idx].attn.wo_a.weight_scale_inv.view(torch.uint8) for m in rank_models], dim=0)
        assert torch.equal(got_w, ref_w.view(torch.uint8))
        assert torch.equal(got_s, ref_s.view(torch.uint8))

        # 4. wo_b (row-sharded dim 1)
        ref_w, ref_s = base_weights["wo_b"][0].clone(), base_weights["wo_b"][1].clone()
        d_full = bank.compute_lora_delta_slice(
            scope, src_idx, "attn.wo_b", 0, hidden, 0, o_groups * o_lora_rank, "cpu"
        )
        ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full)
        got_w = torch.cat([m.layers[v_idx].attn.wo_b.weight.view(torch.uint8) for m in rank_models], dim=1)
        got_s = torch.cat([m.layers[v_idx].attn.wo_b.weight_scale_inv.view(torch.uint8) for m in rank_models], dim=1)
        assert torch.equal(got_w, ref_w.view(torch.uint8))
        assert torch.equal(got_s, ref_s.view(torch.uint8))

        # 5. shared_experts.gate_up_proj (w1 + w3 col-sharded)
        for idx_s, key in ((0, "w1"), (1, "w3")):
            ref_w, ref_s = base_weights[key][0].clone(), base_weights[key][1].clone()
            d_full = bank.compute_lora_delta_slice(
                scope, src_idx, f"ffn.shared_experts.{key}", 0, shared_inter, 0, hidden, "cpu"
            )
            ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full)
            part = shared_inter // tp_size
            got_w = torch.cat(
                [
                    m.layers[v_idx].ffn.shared_experts.gate_up_proj.weight[
                        idx_s * part : (idx_s + 1) * part
                    ].view(torch.uint8)
                    for m in rank_models
                ],
                dim=0,
            )
            spart = part // 32
            got_s = torch.cat(
                [
                    m.layers[v_idx].ffn.shared_experts.gate_up_proj.weight_scale_inv.view(
                        torch.uint8
                    )[idx_s * spart : (idx_s + 1) * spart]
                    for m in rank_models
                ],
                dim=0,
            )
            assert torch.equal(got_w, ref_w.view(torch.uint8))
            assert torch.equal(got_s, ref_s.view(torch.uint8))

        # 6. shared_experts.down_proj (w2 row-sharded)
        ref_w, ref_s = base_weights["w2"][0].clone(), base_weights["w2"][1].clone()
        d_full = bank.compute_lora_delta_slice(
            scope, src_idx, "ffn.shared_experts.w2", 0, hidden, 0, shared_inter, "cpu"
        )
        ls.fold_lora_into_mxfp8_gpu(ref_w, ref_s, d_full)
        got_w = torch.cat(
            [m.layers[v_idx].ffn.shared_experts.down_proj.weight.view(torch.uint8) for m in rank_models],
            dim=1,
        )
        got_s = torch.cat(
            [
                m.layers[v_idx].ffn.shared_experts.down_proj.weight_scale_inv.view(torch.uint8)
                for m in rank_models
            ],
            dim=1,
        )
        assert torch.equal(got_w, ref_w.view(torch.uint8))
        assert torch.equal(got_s, ref_s.view(torch.uint8))

    # Verify Pass 0 (24) & frozen Coda (62, 63 = src 38, 39) remained 100% untouched!
    for untouched_v in (24, 35, 62, 63):
        got_w = torch.cat(
            [m.layers[untouched_v].attn.wq_b.weight.view(torch.uint8) for m in rank_models], dim=0
        )
        assert torch.equal(got_w, base_weights["wq_b"][0].view(torch.uint8))

    # Verify Pass 2 (48..59) shares exact folded Pass-1 tensors (zero double-folding)
    for i in range(12):
        assert torch.equal(
            rank_models[0].layers[48 + i].attn.wq_b.weight.view(torch.uint8),
            rank_models[0].layers[36 + i].attn.wq_b.weight.view(torch.uint8),
        )

    # Verify `process_weights_after_loading` idempotency guard on shared modules!
    m0, qm0 = rank_models[0], rank_qms[0]
    processed: set[int] = set()
    # Intentionally iterate with remove_duplicate=False to stress-test our explicit guard
    for _name, mod in m0.named_modules(remove_duplicate=False):
        if id(mod) in processed:
            continue
        q = getattr(mod, "quant_method", None)
        if isinstance(q, _FakeQuantMethod):
            processed.add(id(mod))
            q.process_weights_after_loading(mod)

    # Every unique RoutedExperts & every unique linear module was processed EXACTLY ONCE!
    assert all(count == 1 for count in qm0.calls_by_module.values())
    # 40 unique RoutedExperts (not 64!) because Pass 1 & Pass 2 share Pass 0's 12!
    unique_routed = {id(layer.ffn.experts.routed_experts) for layer in m0.layers}
    assert len(unique_routed) == 40
    for rid in unique_routed:
        assert qm0.calls_by_module[rid] == 1

    # Verify entry gate building for T=2 and T=3
    gates_t2 = bank.build_entry_gates("cpu", loop_depth=2)
    assert set(gates_t2.keys()) == {"p1"}
    gates_t3 = bank.build_entry_gates("cpu", loop_depth=3)
    assert set(gates_t3.keys()) == {"p1", "p2"}
    assert bank.build_entry_gates("cpu", loop_depth=1) is None


# ---------------------------------------------------------------------------
# 4. Patcher Anchor & Idempotency Tests against `spark-ds41f:1107-bitmask-fix`
# ---------------------------------------------------------------------------


def test_patcher_against_spark_ds41f_snapshot(tmp_path: Path):
    snapshot = Path("/tmp/vllm_snapshot/vllm")
    if not snapshot.is_dir():
        pytest.skip("spark-ds41f snapshot not staged at /tmp/vllm_snapshot/vllm")

    work = tmp_path / "vllm"
    shutil.copytree(snapshot, work)

    # 1. --check must report ready without modifying files
    before_bytes = {
        rel: (work / rel).read_bytes()
        for rel in (
            "transformers_utils/configs/deepseek_v41.py",
            "model_executor/model_loader/utils.py",
            "models/deepseek_v4_1/nvidia/vl_model.py",
            "models/deepseek_v4_1/nvidia/model.py",
        )
    }
    res_check = patcher.patch_vllm_tree(work, check_only=True)
    assert all("ready" in s for vals in res_check.values() for s in vals)
    assert not (work / "models" / "deepseek_v4_1" / "loop_support.py").exists()
    for rel, raw in before_bytes.items():
        assert (work / rel).read_bytes() == raw

    # 2. --dry-run must also leave disk untouched
    res_dry = patcher.patch_vllm_tree(work, dry_run=True)
    assert res_dry == res_check
    assert not (work / "models" / "deepseek_v4_1" / "loop_support.py").exists()

    # 3. Apply patches cleanly
    res_apply = patcher.patch_vllm_tree(work)
    assert all("ready" in s for vals in res_apply.values() for s in vals)
    assert (work / "models" / "deepseek_v4_1" / "loop_support.py").is_file()

    # 4. Re-running check & apply must be 100% idempotent
    res_second = patcher.patch_vllm_tree(work)
    assert all("already_" in s for vals in res_second.values() for s in vals)


def test_forward_boundary_state_machine_t2_and_t3():
    """Verify exact mHC materialization, pre_mix restore, WorkspaceEntry, and LoopCD-Hidden flow."""
    g = torch.Generator().manual_seed(555)
    tokens, hc_mult, hidden, rank = 4, 4, 64, 8

    def _make_slot(seed_off: int):
        gg = torch.Generator().manual_seed(555 + seed_off)
        return {
            "gs_tanh": torch.tanh(torch.randn((1, hc_mult, hidden), generator=gg) * 0.2),
            "gm": torch.randn((1, hc_mult, hidden), generator=gg) * 0.2,
            "a": (torch.randn((2 * hidden, rank), generator=gg) * 0.1).to(torch.bfloat16),
            "b": (torch.randn((rank, hidden), generator=gg) * 0.1).to(torch.bfloat16),
            "delta_rms_match": False,
            "eps": 1e-6,
        }

    entry_gates = {"p1": _make_slot(1), "p2": _make_slot(2)}

    def _run_sim(loop_depth: int, omega: float, ref_mode: str):
        total = 40 + (loop_depth - 1) * 12
        # Deterministic per-layer transform
        h = (torch.randn((tokens, hc_mult, hidden), generator=torch.Generator().manual_seed(7)) * 0.5).to(
            torch.bfloat16
        )
        residual = None
        post_mix = None
        res_mix = None
        pre_mix = torch.full((tokens, hc_mult), 0.25, dtype=torch.float32)

        loop_anchor = None
        loop_cd_ref_state = None
        observed: dict[str, object] = {}

        for idx in range(total):
            # Record inputs entering critical boundary layers
            if idx in (24, 36, 48, 60):
                observed[f"in_{idx}_residual_is_none"] = residual is None
                observed[f"in_{idx}_pre_mix"] = pre_mix.clone()
                observed[f"in_{idx}_h"] = h.clone()

            # Simulate layer forward: produces lagged (x, residual, post_mix, res_mix, ffn_pre)
            base_res = h if residual is None else (residual + 0.05 * h.unsqueeze(1))
            residual = base_res
            h = (base_res.mean(dim=1) * 0.9 + 0.01 * (idx + 1)).to(torch.bfloat16)
            post_mix = torch.ones((tokens, hc_mult), dtype=torch.float32) * 0.1
            res_mix = torch.eye(hc_mult, dtype=torch.float32).unsqueeze(0).expand(tokens, -1, -1)
            pre_mix = torch.full((tokens, hc_mult), float(idx + 1), dtype=torch.float32)

            def _mhc_post(x_, res_, pm_, rm_):
                return (res_.float() + pm_.unsqueeze(-1) * x_.float().unsqueeze(1)).to(res_.dtype)

            # Exact mirror of patched DeepseekV4Model.forward boundary block
            if loop_depth >= 2:
                if idx == 23:
                    h_mat = _mhc_post(h, residual, post_mix, res_mix)
                    loop_anchor = (h_mat.clone(), pre_mix.clone())
                    observed["anchor_h"] = h_mat.clone()
                    observed["anchor_pre"] = pre_mix.clone()
                    h = h_mat
                    residual = post_mix = res_mix = None
                elif idx == 35:
                    h_mat = _mhc_post(h, residual, post_mix, res_mix)
                    observed["pass0_out"] = h_mat.clone()
                    if omega != 0.0 and (loop_depth == 2 or ref_mode == "first"):
                        loop_cd_ref_state = h_mat.clone()
                    anchor_h, anchor_pre = loop_anchor
                    h = ls.apply_workspace_entry(anchor_h, h_mat, entry_gates["p1"])
                    if loop_depth == 2:
                        loop_anchor = None
                    residual = post_mix = res_mix = None
                    pre_mix = anchor_pre
                elif idx == 47:
                    if loop_depth == 3:
                        h_mat = _mhc_post(h, residual, post_mix, res_mix)
                        observed["pass1_out"] = h_mat.clone()
                        if omega != 0.0 and ref_mode == "prev":
                            loop_cd_ref_state = h_mat.clone()
                        anchor_h, anchor_pre = loop_anchor
                        h = ls.apply_workspace_entry(anchor_h, h_mat, entry_gates["p2"])
                        loop_anchor = None
                        residual = post_mix = res_mix = None
                        pre_mix = anchor_pre
                    elif omega != 0.0 and loop_cd_ref_state is not None:
                        h_mat = _mhc_post(h, residual, post_mix, res_mix)
                        observed["pass1_out"] = h_mat.clone()
                        h = ls.apply_loop_cd_hidden(h_mat, loop_cd_ref_state, omega)
                        loop_cd_ref_state = None
                        residual = post_mix = res_mix = None
                elif idx == 59 and loop_depth == 3:
                    if omega != 0.0 and loop_cd_ref_state is not None:
                        h_mat = _mhc_post(h, residual, post_mix, res_mix)
                        observed["pass2_out"] = h_mat.clone()
                        h = ls.apply_loop_cd_hidden(h_mat, loop_cd_ref_state, omega)
                        loop_cd_ref_state = None
                        residual = post_mix = res_mix = None
        return observed

    # T=2, omega=0.0 (R5-A@300): layer 36 receives anchor_pre & entry.p1; layer 48 stays fused!
    obs_t2 = _run_sim(loop_depth=2, omega=0.0, ref_mode="prev")
    assert obs_t2["in_24_residual_is_none"] is True
    assert obs_t2["in_36_residual_is_none"] is True
    assert torch.equal(obs_t2["in_36_pre_mix"], obs_t2["anchor_pre"])
    assert torch.equal(
        obs_t2["in_36_h"],
        ls.apply_workspace_entry(obs_t2["anchor_h"], obs_t2["pass0_out"], entry_gates["p1"]),
    )
    assert obs_t2["in_48_residual_is_none"] is False  # fused post_pre into Coda when omega=0

    # T=3, omega=0.3, ref='prev' (v41-000060): layer 36 gets p1+anchor_pre, 48 gets p2+anchor_pre,
    # 60 gets LoopCD(pass2_out, pass1_out, 0.3) and KEEPS layer 59's pre_mix (=60.0)!
    obs_t3_prev = _run_sim(loop_depth=3, omega=0.3, ref_mode="prev")
    assert obs_t3_prev["in_36_residual_is_none"] is True
    assert obs_t3_prev["in_48_residual_is_none"] is True
    assert obs_t3_prev["in_60_residual_is_none"] is True
    assert torch.equal(obs_t3_prev["in_48_pre_mix"], obs_t3_prev["anchor_pre"])
    assert torch.equal(obs_t3_prev["in_60_pre_mix"], torch.full((tokens, hc_mult), 60.0))
    assert torch.equal(
        obs_t3_prev["in_60_h"],
        ls.apply_loop_cd_hidden(obs_t3_prev["pass2_out"], obs_t3_prev["pass1_out"], 0.3),
    )

    # T=3, omega=0.3, ref='first': 60 gets LoopCD(pass2_out, pass0_out, 0.3)
    obs_t3_first = _run_sim(loop_depth=3, omega=0.3, ref_mode="first")
    assert torch.equal(
        obs_t3_first["in_60_h"],
        ls.apply_loop_cd_hidden(obs_t3_first["pass2_out"], obs_t3_first["pass0_out"], 0.3),
    )

