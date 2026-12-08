#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Surgical, idempotent patcher adding Static-Unrolled Recurrent-Depth Looping
(`T=2` `R5-A@300` & `T=3 + LoopCD-Hidden` `v41-000060`) to `spark-ds41f` vLLM.

Touches only 4 existing files inside `vllm/` plus installs `loop_support.py`,
gated 100% behind `DSV41_LOOP_ADAPTER_DIR`:
  1. `vllm/models/deepseek_v4_1/loop_support.py` (installed standalone helper)
  2. `vllm/transformers_utils/configs/deepseek_v41.py` (40L -> 52L/64L config expansion)
  3. `vllm/model_executor/model_loader/utils.py` (`pre_process_weights_after_loading` hook
     + explicit module-id idempotency guard for pointer-shared modules)
  4. `vllm/models/deepseek_v4_1/nvidia/vl_model.py` (delegate `pre_process_weights_after_loading`)
  5. `vllm/models/deepseek_v4_1/nvidia/model.py` (pointer-sharing in `__init__`, weight
     routing in `load_weights`, GPU MXFP8 LoRA folding in `pre_process_weights_after_loading`,
     CUDA-graph-safe `WorkspaceEntry` & `LoopCD-Hidden` at loop boundaries in `forward`)

Usage:
  python3 apply_vllm_loop_patch.py /opt/spark-ds41f/candidate/vllm/vllm --check
  python3 apply_vllm_loop_patch.py /opt/spark-ds41f/candidate/vllm/vllm --dry-run
  python3 apply_vllm_loop_patch.py /opt/spark-ds41f/candidate/vllm/vllm
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

PATCH_VERSION = "DSV41_VLLM_LOOP_PATCH_V1"


@dataclass(frozen=True)
class TextEdit:
    label: str
    marker: str
    target: str
    replacement: str
    alt_variants: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FilePatch:
    rel_path: str
    edits: tuple[TextEdit, ...]


def _build_file_patches() -> tuple[FilePatch, ...]:
    return (
        FilePatch(
            rel_path="transformers_utils/configs/deepseek_v41.py",
            edits=(
                TextEdit(
                    label="deepseek_v41_config_expand",
                    marker="expand_hf_config_for_loop",
                    target=(
                        "        # Published image spans use the same causal SWA as text.\n"
                        "        self.is_mm_prefix_lm = False\n"
                        "        self.mm_prefix_clamp_sliding_window = False\n"
                        "        self.mm_prefix_span_leading_pad_modulus = 0"
                    ),
                    replacement=(
                        "        # Published image spans use the same causal SWA as text.\n"
                        "        self.is_mm_prefix_lm = False\n"
                        "        self.mm_prefix_clamp_sliding_window = False\n"
                        "        self.mm_prefix_span_leading_pad_modulus = 0\n"
                        f"        # {PATCH_VERSION}\n"
                        "        from vllm.models.deepseek_v4_1.loop_support import (\n"
                        "            expand_hf_config_for_loop,\n"
                        "            get_loop_adapter_dir,\n"
                        "        )\n"
                        "        if get_loop_adapter_dir() is not None:\n"
                        "            expand_hf_config_for_loop(self)"
                    ),
                ),
            ),
        ),
        FilePatch(
            rel_path="model_executor/model_loader/utils.py",
            edits=(
                TextEdit(
                    label="loader_utils_pre_process_and_dedup",
                    marker="pre_process_weights_after_loading",
                    target=(
                        "    # Reclaim memory when an explicit lm_head has been\n"
                        "    # loaded, but it is identical to the input embeddings.\n"
                        "    maybe_retie_word_embeddings(model, model_config)\n"
                        "\n"
                        "    for name, module in model.named_modules():\n"
                        "        quant_method = getattr(module, \"quant_method\", None)\n"
                        "        if isinstance(quant_method, QuantizeMethodBase):"
                    ),
                    replacement=(
                        "    # Reclaim memory when an explicit lm_head has been\n"
                        "    # loaded, but it is identical to the input embeddings.\n"
                        "    maybe_retie_word_embeddings(model, model_config)\n"
                        "\n"
                        f"    # {PATCH_VERSION}: pre-quant hook (e.g. MXFP8 LoRA folding) & dedup guard.\n"
                        "    if hasattr(model, \"pre_process_weights_after_loading\"):\n"
                        "        model.pre_process_weights_after_loading()\n"
                        "\n"
                        "    _processed_quant_modules: set[int] = set()\n"
                        "    for name, module in model.named_modules():\n"
                        "        if id(module) in _processed_quant_modules:\n"
                        "            continue\n"
                        "        quant_method = getattr(module, \"quant_method\", None)\n"
                        "        if isinstance(quant_method, QuantizeMethodBase):\n"
                        "            _processed_quant_modules.add(id(module))"
                    ),
                    alt_variants=(
                        (
                            "    # Reclaim memory when an explicit lm_head has been\n"
                            "    # loaded, but it is identical to the input embeddings.\n"
                            "    maybe_retie_word_embeddings(model, model_config)\n"
                            "    track_cuda_reserved = (\n"
                            "        target_device.type == \"cuda\" and torch.cuda.is_available()\n"
                            "    )\n"
                            "\n"
                            "    for name, module in model.named_modules():\n"
                            "        quant_method = getattr(module, \"quant_method\", None)\n"
                            "        if isinstance(quant_method, QuantizeMethodBase):",
                            "    # Reclaim memory when an explicit lm_head has been\n"
                            "    # loaded, but it is identical to the input embeddings.\n"
                            "    maybe_retie_word_embeddings(model, model_config)\n"
                            "    track_cuda_reserved = (\n"
                            "        target_device.type == \"cuda\" and torch.cuda.is_available()\n"
                            "    )\n"
                            "\n"
                            f"    # {PATCH_VERSION}: pre-quant hook (e.g. MXFP8 LoRA folding) & dedup guard.\n"
                            "    if hasattr(model, \"pre_process_weights_after_loading\"):\n"
                            "        model.pre_process_weights_after_loading()\n"
                            "\n"
                            "    _processed_quant_modules: set[int] = set()\n"
                            "    for name, module in model.named_modules():\n"
                            "        if id(module) in _processed_quant_modules:\n"
                            "            continue\n"
                            "        quant_method = getattr(module, \"quant_method\", None)\n"
                            "        if isinstance(quant_method, QuantizeMethodBase):\n"
                            "            _processed_quant_modules.add(id(module))",
                        ),
                    ),
                ),
            ),
        ),
        FilePatch(
            rel_path="models/deepseek_v4_1/nvidia/vl_model.py",
            edits=(
                TextEdit(
                    label="vl_model_pre_process_delegate",
                    marker="def pre_process_weights_after_loading",
                    target=(
                        "    def process_weights_after_loading(self) -> None:\n"
                        "        # Native vision and aligner declarations are collected from their loaded\n"
                        "        # owners by the worker preparation registry.\n"
                        "        self.language_model.process_weights_after_loading()"
                    ),
                    replacement=(
                        f"    # {PATCH_VERSION}\n"
                        "    def pre_process_weights_after_loading(self) -> None:\n"
                        "        self.language_model.pre_process_weights_after_loading()\n"
                        "\n"
                        "    def process_weights_after_loading(self) -> None:\n"
                        "        # Native vision and aligner declarations are collected from their loaded\n"
                        "        # owners by the worker preparation registry.\n"
                        "        self.language_model.process_weights_after_loading()"
                    ),
                ),
            ),
        ),
        FilePatch(
            rel_path="models/deepseek_v4_1/nvidia/model.py",
            edits=(
                TextEdit(
                    label="model_init_loop_and_pointer_share",
                    marker="share_loop_layer_weights",
                    target=(
                        "        self._l2pf_ready = False\n"
                        "        self.start_layer, self.end_layer, self.layers = make_layers(\n"
                        "            config.num_hidden_layers,\n"
                        "            lambda prefix: DeepseekV4DecoderLayer(\n"
                        "                vllm_config,\n"
                        "                prefix=prefix,\n"
                        "                topk_indices_buffer=self.topk_indices_buffer,\n"
                        "                aux_stream_list=aux_stream_list,\n"
                        "                engram_layout=self.engram_layout,\n"
                        "            ),\n"
                        "            prefix=f\"{prefix}.layers\",\n"
                        "        )"
                    ),
                    replacement=(
                        f"        # {PATCH_VERSION}: static-unrolled recurrent-depth loop wiring\n"
                        "        from ..loop_support import (\n"
                        "            get_loop_adapter_dir,\n"
                        "            get_loop_cd_omega,\n"
                        "            get_loop_cd_ref,\n"
                        "            get_loop_depth,\n"
                        "            map_virtual_layer,\n"
                        "            share_loop_layer_weights,\n"
                        "        )\n"
                        "\n"
                        "        self._loop_adapter_dir = get_loop_adapter_dir()\n"
                        "        self._loop_depth = (\n"
                        "            get_loop_depth(self._loop_adapter_dir)\n"
                        "            if self._loop_adapter_dir is not None\n"
                        "            else 1\n"
                        "        )\n"
                        "        self._loop_cd_omega = (\n"
                        "            get_loop_cd_omega() if self._loop_adapter_dir is not None else 0.0\n"
                        "        )\n"
                        "        self._loop_cd_ref = (\n"
                        "            get_loop_cd_ref() if self._loop_adapter_dir is not None else \"prev\"\n"
                        "        )\n"
                        "        self._loop_entry: dict | None = None\n"
                        "        self._loop_loras_folded = False\n"
                        "        _pass0_layers: dict[int, DeepseekV4DecoderLayer] = {}\n"
                        "        _pass1_layers: dict[int, DeepseekV4DecoderLayer] = {}\n"
                        "\n"
                        "        def _make_decoder_layer(prefix: str) -> DeepseekV4DecoderLayer:\n"
                        "            layer = DeepseekV4DecoderLayer(\n"
                        "                vllm_config,\n"
                        "                prefix=prefix,\n"
                        "                topk_indices_buffer=self.topk_indices_buffer,\n"
                        "                aux_stream_list=aux_stream_list,\n"
                        "                engram_layout=self.engram_layout,\n"
                        "            )\n"
                        "            if self._loop_adapter_dir is not None and self._loop_depth > 1:\n"
                        "                v_idx = extract_layer_index(prefix)\n"
                        "                src_idx, scope = map_virtual_layer(\n"
                        "                    v_idx, loop_depth=self._loop_depth\n"
                        "                )\n"
                        "                if scope is None and 24 <= src_idx <= 35:\n"
                        "                    _pass0_layers[src_idx] = layer\n"
                        "                elif scope == \"core\" and src_idx in _pass0_layers:\n"
                        "                    share_loop_layer_weights(\n"
                        "                        layer, _pass0_layers[src_idx], lora_scope=\"core\"\n"
                        "                    )\n"
                        "                    _pass1_layers[src_idx] = layer\n"
                        "                elif (\n"
                        "                    scope == \"core_p2\"\n"
                        "                    and src_idx in _pass0_layers\n"
                        "                    and src_idx in _pass1_layers\n"
                        "                ):\n"
                        "                    share_loop_layer_weights(\n"
                        "                        layer,\n"
                        "                        _pass0_layers[src_idx],\n"
                        "                        _pass1_layers[src_idx],\n"
                        "                        lora_scope=\"core_p2\",\n"
                        "                    )\n"
                        "            return layer\n"
                        "\n"
                        "        self._l2pf_ready = False\n"
                        "        self.start_layer, self.end_layer, self.layers = make_layers(\n"
                        "            config.num_hidden_layers,\n"
                        "            _make_decoder_layer,\n"
                        "            prefix=f\"{prefix}.layers\",\n"
                        "        )"
                    ),
                ),
                TextEdit(
                    label="model_forward_loop_state",
                    marker="loop_cd_ref_state: torch.Tensor | None = None",
                    target=(
                        "        aux_hidden_states: list[torch.Tensor] = []\n"
                        "        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call\n"
                        "        pending_aux_out: torch.Tensor | None = None\n"
                        "        if l2_prefetch.ENABLED and not self._l2pf_ready:\n"
                        "            self._build_l2_prefetch()\n"
                        "        for idx, layer in enumerate("
                    ),
                    replacement=(
                        "        aux_hidden_states: list[torch.Tensor] = []\n"
                        "        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call\n"
                        "        pending_aux_out: torch.Tensor | None = None\n"
                        "        loop_entry = self._loop_entry\n"
                        "        _loop_depth = self._loop_depth if loop_entry is not None else 1\n"
                        "        _loop_cd_omega = self._loop_cd_omega if loop_entry is not None else 0.0\n"
                        "        _loop_cd_ref = self._loop_cd_ref if loop_entry is not None else \"prev\"\n"
                        "        loop_anchor: tuple[torch.Tensor, torch.Tensor] | None = None\n"
                        "        loop_cd_ref_state: torch.Tensor | None = None\n"
                        "        if l2_prefetch.ENABLED and not self._l2pf_ready:\n"
                        "            self._build_l2_prefetch()\n"
                        "        for idx, layer in enumerate("
                    ),
                    alt_variants=(
                        (
                            "        aux_hidden_states: list[torch.Tensor] = []\n"
                            "        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call\n"
                            "        pending_aux_out: torch.Tensor | None = None\n"
                            "        if l2_prefetch.ENABLED and not self._l2pf_ready:\n"
                            "            self._build_l2_prefetch()\n"
                            "        encoder_only = (",
                            "        aux_hidden_states: list[torch.Tensor] = []\n"
                            "        final_aux_recon: torch.Tensor | None = None  # avoid duplicate mhc_post call\n"
                            "        pending_aux_out: torch.Tensor | None = None\n"
                            "        loop_entry = self._loop_entry\n"
                            "        _loop_depth = self._loop_depth if loop_entry is not None else 1\n"
                            "        _loop_cd_omega = self._loop_cd_omega if loop_entry is not None else 0.0\n"
                            "        _loop_cd_ref = self._loop_cd_ref if loop_entry is not None else \"prev\"\n"
                            "        loop_anchor: tuple[torch.Tensor, torch.Tensor] | None = None\n"
                            "        loop_cd_ref_state: torch.Tensor | None = None\n"
                            "        if l2_prefetch.ENABLED and not self._l2pf_ready:\n"
                            "            self._build_l2_prefetch()\n"
                            "        encoder_only = (",
                        ),
                    ),
                ),
                TextEdit(
                    label="model_forward_loop_boundaries",
                    marker="apply_loop_cd_hidden",
                    target=(
                        "            if self.glp is not None:\n"
                        "                self.glp.steer(\n"
                        "                    idx, hidden_states, residual, post_mix, res_mix, steer_rows\n"
                        "                )\n"
                        "            if idx + 1 in self.aux_hidden_state_layers:\n"
                        "                # Reconstruct the aux hidden state for draft models\n"
                        "                aux_out = (\n"
                        "                    self._graph_out(len(aux_hidden_states), full_num_tokens)\n"
                        "                    if sp is None and not decoder_compacted\n"
                        "                    else None\n"
                        "                )\n"
                        "                next_layer = (\n"
                        "                    self.layers[idx + 1] if idx + 1 < self.end_layer else None\n"
                        "                )\n"
                        "                can_fuse_into_next_pre = (\n"
                        "                    next_layer is not None\n"
                        "                    and getattr(next_layer.mhc, \"supports_fused_aux\", False)\n"
                        "                    and (\n"
                        "                        getattr(next_layer, \"engram\", None) is None\n"
                        "                        or engram_hashes is None\n"
                        "                    )\n"
                        "                    and (\n"
                        "                        ced_indices is None\n"
                        "                        or idx + 1 != self.ced_decoder_start\n"
                        "                    )\n"
                        "                )"
                    ),
                    replacement=(
                        "            if self.glp is not None:\n"
                        "                self.glp.steer(\n"
                        "                    idx, hidden_states, residual, post_mix, res_mix, steer_rows\n"
                        "                )\n"
                        "            if loop_entry is not None and _loop_depth >= 2:\n"
                        "                if idx == 23:\n"
                        "                    h_mat = layer.mhc.post(\n"
                        "                        hidden_states, residual, post_mix, res_mix\n"
                        "                    )\n"
                        "                    loop_anchor = (h_mat.clone(), pre_mix.clone())\n"
                        "                    hidden_states = h_mat\n"
                        "                    residual = post_mix = res_mix = None\n"
                        "                elif idx == 35:\n"
                        "                    from ..loop_support import apply_workspace_entry\n"
                        "\n"
                        "                    h_mat = layer.mhc.post(\n"
                        "                        hidden_states, residual, post_mix, res_mix\n"
                        "                    )\n"
                        "                    if _loop_cd_omega != 0.0 and (\n"
                        "                        _loop_depth == 2 or _loop_cd_ref == \"first\"\n"
                        "                    ):\n"
                        "                        loop_cd_ref_state = h_mat.clone()\n"
                        "                    assert loop_anchor is not None\n"
                        "                    anchor_h, anchor_pre = loop_anchor\n"
                        "                    hidden_states = apply_workspace_entry(\n"
                        "                        anchor_h, h_mat, loop_entry[\"p1\"]\n"
                        "                    )\n"
                        "                    if _loop_depth == 2:\n"
                        "                        loop_anchor = None\n"
                        "                    residual = post_mix = res_mix = None\n"
                        "                    pre_mix = anchor_pre\n"
                        "                elif idx == 47:\n"
                        "                    if _loop_depth == 3:\n"
                        "                        from ..loop_support import apply_workspace_entry\n"
                        "\n"
                        "                        h_mat = layer.mhc.post(\n"
                        "                            hidden_states, residual, post_mix, res_mix\n"
                        "                        )\n"
                        "                        if _loop_cd_omega != 0.0 and _loop_cd_ref == \"prev\":\n"
                        "                            loop_cd_ref_state = h_mat.clone()\n"
                        "                        assert loop_anchor is not None\n"
                        "                        anchor_h, anchor_pre = loop_anchor\n"
                        "                        hidden_states = apply_workspace_entry(\n"
                        "                            anchor_h, h_mat, loop_entry[\"p2\"]\n"
                        "                        )\n"
                        "                        loop_anchor = None\n"
                        "                        residual = post_mix = res_mix = None\n"
                        "                        pre_mix = anchor_pre\n"
                        "                    elif _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
                        "                        from ..loop_support import apply_loop_cd_hidden\n"
                        "\n"
                        "                        h_mat = layer.mhc.post(\n"
                        "                            hidden_states, residual, post_mix, res_mix\n"
                        "                        )\n"
                        "                        hidden_states = apply_loop_cd_hidden(\n"
                        "                            h_mat, loop_cd_ref_state, _loop_cd_omega\n"
                        "                        )\n"
                        "                        loop_cd_ref_state = None\n"
                        "                        residual = post_mix = res_mix = None\n"
                        "                elif idx == 59 and _loop_depth == 3:\n"
                        "                    if _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
                        "                        from ..loop_support import apply_loop_cd_hidden\n"
                        "\n"
                        "                        h_mat = layer.mhc.post(\n"
                        "                            hidden_states, residual, post_mix, res_mix\n"
                        "                        )\n"
                        "                        hidden_states = apply_loop_cd_hidden(\n"
                        "                            h_mat, loop_cd_ref_state, _loop_cd_omega\n"
                        "                        )\n"
                        "                        loop_cd_ref_state = None\n"
                        "                        residual = post_mix = res_mix = None\n"
                        "            if idx + 1 in self.aux_hidden_state_layers:\n"
                        "                # Reconstruct the aux hidden state for draft models\n"
                        "                aux_out = (\n"
                        "                    self._graph_out(len(aux_hidden_states), full_num_tokens)\n"
                        "                    if sp is None and not decoder_compacted\n"
                        "                    else None\n"
                        "                )\n"
                        "                next_layer = (\n"
                        "                    self.layers[idx + 1] if idx + 1 < self.end_layer else None\n"
                        "                )\n"
                        "                can_fuse_into_next_pre = (\n"
                        "                    next_layer is not None\n"
                        "                    and residual is not None\n"
                        "                    and getattr(next_layer.mhc, \"supports_fused_aux\", False)\n"
                        "                    and (\n"
                        "                        getattr(next_layer, \"engram\", None) is None\n"
                        "                        or engram_hashes is None\n"
                        "                    )\n"
                        "                    and (\n"
                        "                        ced_indices is None\n"
                        "                        or idx + 1 != self.ced_decoder_start\n"
                        "                    )\n"
                        "                )"
                    ),
                    alt_variants=(
                        (
                            "                if self.glp is not None:\n"
                            "                    if residual is not None and residual.is_cuda:\n"
                            "                        kernels.wait_sinkhorn(residual.device)\n"
                            "                    self.glp.steer(\n"
                            "                        idx, hidden_states, residual, post_mix, res_mix, steer_rows\n"
                            "                    )\n"
                            "                if idx + 1 in self.aux_hidden_state_layers:\n"
                            "                    # Reconstruct the aux hidden state for draft models\n"
                            "                    aux_out = (\n"
                            "                        self._graph_out(\n"
                            "                            getattr(self, \"_aux_slot_base_cached\", 0) + len(aux_hidden_states),\n"
                            "                            full_num_tokens,\n"
                            "                        )\n"
                            "                        if sp is None and not decoder_compacted\n"
                            "                        else None\n"
                            "                    )\n"
                            "                    next_layer = (\n"
                            "                        self.layers[idx + 1] if idx + 1 < self.end_layer else None\n"
                            "                    )\n"
                            "                    can_fuse_into_next_pre = (\n"
                            "                        next_layer is not None\n"
                            "                        and getattr(next_layer.mhc, \"supports_fused_aux\", False)\n"
                            "                        and (\n"
                            "                            getattr(next_layer, \"engram\", None) is None\n"
                            "                            or engram_hashes is None\n"
                            "                        )\n"
                            "                        and (\n"
                            "                            ced_indices is None\n"
                            "                            or idx + 1 != self.ced_decoder_start\n"
                            "                        )\n"
                            "                    )",
                            "                if self.glp is not None:\n"
                            "                    if residual is not None and residual.is_cuda:\n"
                            "                        kernels.wait_sinkhorn(residual.device)\n"
                            "                    self.glp.steer(\n"
                            "                        idx, hidden_states, residual, post_mix, res_mix, steer_rows\n"
                            "                    )\n"
                            "                if loop_entry is not None and _loop_depth >= 2:\n"
                            "                    if idx == 23:\n"
                            "                        if residual is not None and residual.is_cuda and hasattr(kernels, \"wait_sinkhorn\"):\n"
                            "                            kernels.wait_sinkhorn(residual.device)\n"
                            "                        h_mat = layer.mhc.post(\n"
                            "                            hidden_states, residual, post_mix, res_mix\n"
                            "                        )\n"
                            "                        loop_anchor = (h_mat.clone(), pre_mix.clone())\n"
                            "                        hidden_states = h_mat\n"
                            "                        residual = post_mix = res_mix = None\n"
                            "                    elif idx == 35:\n"
                            "                        from ..loop_support import apply_workspace_entry\n"
                            "\n"
                            "                        if residual is not None and residual.is_cuda and hasattr(kernels, \"wait_sinkhorn\"):\n"
                            "                            kernels.wait_sinkhorn(residual.device)\n"
                            "                        h_mat = layer.mhc.post(\n"
                            "                            hidden_states, residual, post_mix, res_mix\n"
                            "                        )\n"
                            "                        if _loop_cd_omega != 0.0 and (\n"
                            "                            _loop_depth == 2 or _loop_cd_ref == \"first\"\n"
                            "                        ):\n"
                            "                            loop_cd_ref_state = h_mat.clone()\n"
                            "                        assert loop_anchor is not None\n"
                            "                        anchor_h, anchor_pre = loop_anchor\n"
                            "                        hidden_states = apply_workspace_entry(\n"
                            "                            anchor_h, h_mat, loop_entry[\"p1\"]\n"
                            "                        )\n"
                            "                        if _loop_depth == 2:\n"
                            "                            loop_anchor = None\n"
                            "                        residual = post_mix = res_mix = None\n"
                            "                        pre_mix = anchor_pre\n"
                            "                    elif idx == 47:\n"
                            "                        if _loop_depth == 3:\n"
                            "                            from ..loop_support import apply_workspace_entry\n"
                            "\n"
                            "                            if residual is not None and residual.is_cuda and hasattr(kernels, \"wait_sinkhorn\"):\n"
                            "                                kernels.wait_sinkhorn(residual.device)\n"
                            "                            h_mat = layer.mhc.post(\n"
                            "                                hidden_states, residual, post_mix, res_mix\n"
                            "                            )\n"
                            "                            if _loop_cd_omega != 0.0 and _loop_cd_ref == \"prev\":\n"
                            "                                loop_cd_ref_state = h_mat.clone()\n"
                            "                            assert loop_anchor is not None\n"
                            "                            anchor_h, anchor_pre = loop_anchor\n"
                            "                            hidden_states = apply_workspace_entry(\n"
                            "                                anchor_h, h_mat, loop_entry[\"p2\"]\n"
                            "                            )\n"
                            "                            loop_anchor = None\n"
                            "                            residual = post_mix = res_mix = None\n"
                            "                            pre_mix = anchor_pre\n"
                            "                        elif _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
                            "                            from ..loop_support import apply_loop_cd_hidden\n"
                            "\n"
                            "                            if residual is not None and residual.is_cuda and hasattr(kernels, \"wait_sinkhorn\"):\n"
                            "                                kernels.wait_sinkhorn(residual.device)\n"
                            "                            h_mat = layer.mhc.post(\n"
                            "                                hidden_states, residual, post_mix, res_mix\n"
                            "                            )\n"
                            "                            hidden_states = apply_loop_cd_hidden(\n"
                            "                                h_mat, loop_cd_ref_state, _loop_cd_omega\n"
                            "                            )\n"
                            "                            loop_cd_ref_state = None\n"
                            "                            residual = post_mix = res_mix = None\n"
                            "                    elif idx == 59 and _loop_depth == 3:\n"
                            "                        if _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
                            "                            from ..loop_support import apply_loop_cd_hidden\n"
                            "\n"
                            "                            if residual is not None and residual.is_cuda and hasattr(kernels, \"wait_sinkhorn\"):\n"
                            "                                kernels.wait_sinkhorn(residual.device)\n"
                            "                            h_mat = layer.mhc.post(\n"
                            "                                hidden_states, residual, post_mix, res_mix\n"
                            "                            )\n"
                            "                            hidden_states = apply_loop_cd_hidden(\n"
                            "                                h_mat, loop_cd_ref_state, _loop_cd_omega\n"
                            "                            )\n"
                            "                            loop_cd_ref_state = None\n"
                            "                            residual = post_mix = res_mix = None\n"
                            "                if idx + 1 in self.aux_hidden_state_layers:\n"
                            "                    # Reconstruct the aux hidden state for draft models\n"
                            "                    aux_out = (\n"
                            "                        self._graph_out(\n"
                            "                            getattr(self, \"_aux_slot_base_cached\", 0) + len(aux_hidden_states),\n"
                            "                            full_num_tokens,\n"
                            "                        )\n"
                            "                        if sp is None and not decoder_compacted\n"
                            "                        else None\n"
                            "                    )\n"
                            "                    next_layer = (\n"
                            "                        self.layers[idx + 1] if idx + 1 < self.end_layer else None\n"
                            "                    )\n"
                            "                    can_fuse_into_next_pre = (\n"
                            "                        next_layer is not None\n"
                            "                        and residual is not None\n"
                            "                        and getattr(next_layer.mhc, \"supports_fused_aux\", False)\n"
                            "                        and (\n"
                            "                            getattr(next_layer, \"engram\", None) is None\n"
                            "                            or engram_hashes is None\n"
                            "                        )\n"
                            "                        and (\n"
                            "                            ced_indices is None\n"
                            "                            or idx + 1 != self.ced_decoder_start\n"
                            "                        )\n"
                            "                    )",
                        ),
                    ),
                ),
                TextEdit(
                    label="model_load_weights_routing",
                    marker="expand_checkpoint_weight_targets",
                    target=(
                        "        for name, loaded_weight in weights:\n"
                        "            if name.startswith((\"vision.\", \"aligner.\", \"image_\")):"
                    ),
                    replacement=(
                        "        if self._loop_adapter_dir is not None and self._loop_depth > 1:\n"
                        "            from ..loop_support import expand_checkpoint_weight_targets\n"
                        "\n"
                        "            _loop_depth = self._loop_depth\n"
                        "            weights = (\n"
                        "                (target_name, loaded_weight)\n"
                        "                for orig_name, loaded_weight in weights\n"
                        "                for target_name in expand_checkpoint_weight_targets(\n"
                        "                    orig_name, loop_depth=_loop_depth\n"
                        "                )\n"
                        "            )\n"
                        "\n"
                        "        for name, loaded_weight in weights:\n"
                        "            if name.startswith((\"vision.\", \"aligner.\", \"image_\")):"
                    ),
                ),
                TextEdit(
                    label="model_pre_process_lora_fold",
                    marker="fold_model_loop_loras",
                    target=(
                        "    def finalize_mhc_broadcast_weights(self) -> None:"
                    ),
                    replacement=(
                        "    def pre_process_weights_after_loading(self) -> None:\n"
                        "        if self._loop_adapter_dir is None or self._loop_loras_folded:\n"
                        "            return\n"
                        "        from ..loop_support import (\n"
                        "            SushiLoopAdapterBank,\n"
                        "            fold_model_loop_loras,\n"
                        "        )\n"
                        "\n"
                        "        bank = SushiLoopAdapterBank(self._loop_adapter_dir)\n"
                        "        folded = fold_model_loop_loras(\n"
                        "            self, bank, loop_depth=self._loop_depth\n"
                        "        )\n"
                        "        if self._loop_depth >= 2 and self.start_layer < self.end_layer:\n"
                        "            device = next(self.layers[self.start_layer].parameters()).device\n"
                        "            self._loop_entry = bank.build_entry_gates(\n"
                        "                device, loop_depth=self._loop_depth\n"
                        "            )\n"
                        "        self._loop_loras_folded = True\n"
                        "        logger.info(\n"
                        "            \"DeepSeek-V4.1 loop mode active: dir=%s depth=T%d omega=%.3f \"\n"
                        "            \"ref=%s folded_projections=%d entry_slots=%s\",\n"
                        "            self._loop_adapter_dir,\n"
                        "            self._loop_depth,\n"
                        "            self._loop_cd_omega,\n"
                        "            self._loop_cd_ref,\n"
                        "            folded,\n"
                        "            sorted(self._loop_entry.keys()) if self._loop_entry else [],\n"
                        "        )\n"
                        "\n"
                        "    def finalize_mhc_broadcast_weights(self) -> None:"
                    ),
                ),
                TextEdit(
                    label="llm_pre_process_and_idempotent_post_process",
                    marker="def pre_process_weights_after_loading(self) -> None:\n        self.model.pre_process_weights_after_loading()",
                    target=(
                        "    def process_weights_after_loading(self) -> None:\n"
                        "        self.model.finalize_mhc_broadcast_weights()\n"
                        "        for module in self.modules():\n"
                        "            if isinstance(module, DeepseekV4Attention):\n"
                        "                module.setup_wo_projection()\n"
                        "            if isinstance(module, Engram):\n"
                        "                module.process_weights_after_loading()"
                    ),
                    replacement=(
                        "    def pre_process_weights_after_loading(self) -> None:\n"
                        "        self.model.pre_process_weights_after_loading()\n"
                        "\n"
                        "    def process_weights_after_loading(self) -> None:\n"
                        "        self.model.finalize_mhc_broadcast_weights()\n"
                        "        seen_modules: set[int] = set()\n"
                        "        for module in self.modules():\n"
                        "            if id(module) in seen_modules:\n"
                        "                continue\n"
                        "            seen_modules.add(id(module))\n"
                        "            if isinstance(module, DeepseekV4Attention):\n"
                        "                module.setup_wo_projection()\n"
                        "            if isinstance(module, Engram):\n"
                        "                module.process_weights_after_loading()"
                    ),
                ),
            ),
        ),
    )


def _apply_edits_to_text(
    text: str, edits: Sequence[TextEdit], path_label: str
) -> tuple[str, list[str]]:
    statuses: list[str] = []
    cur = text
    for edit in edits:
        if edit.marker in cur:
            statuses.append(f"{edit.label}:already_patched")
            continue
        candidates = ((edit.target, edit.replacement), *edit.alt_variants)
        matched = None
        for tgt, rep in candidates:
            if cur.count(tgt) == 1:
                matched = (tgt, rep)
                break
        if matched is None:
            counts = [cur.count(tgt) for tgt, _ in candidates]
            raise RuntimeError(
                f"Anchor mismatch in {path_label} for '{edit.label}': "
                f"expected 1 match among {len(candidates)} variant(s), found counts={counts}"
            )
        cur = cur.replace(matched[0], matched[1], 1)
        statuses.append(f"{edit.label}:ready")
    # Validate syntax of resulting Python source before ever writing
    ast.parse(cur, filename=path_label)
    return cur, statuses


def patch_vllm_tree(
    vllm_pkg_dir: Path,
    *,
    loop_support_src: Path | None = None,
    dry_run: bool = False,
    check_only: bool = False,
) -> dict[str, list[str]]:
    """Apply or verify the DeepSeek-V4.1 static-unrolled loop patch on a `vllm/` package dir."""
    root = Path(vllm_pkg_dir)
    if not (root / "models" / "deepseek_v4_1" / "nvidia" / "model.py").is_file():
        raise FileNotFoundError(
            f"Not a spark-ds41f vllm package directory: {root} "
            "(missing models/deepseek_v4_1/nvidia/model.py)"
        )

    src_helper = (
        Path(loop_support_src)
        if loop_support_src is not None
        else Path(__file__).resolve().parent / "loop_support.py"
    )
    if not src_helper.is_file():
        raise FileNotFoundError(f"Missing loop_support.py at {src_helper}")
    helper_code = src_helper.read_text(encoding="utf-8")
    ast.parse(helper_code, filename=str(src_helper))

    results: dict[str, list[str]] = {}
    planned_writes: list[tuple[Path, str]] = []

    dst_helper = root / "models" / "deepseek_v4_1" / "loop_support.py"
    if dst_helper.is_file() and dst_helper.read_text(encoding="utf-8") == helper_code:
        results["models/deepseek_v4_1/loop_support.py"] = ["helper:already_installed"]
    else:
        results["models/deepseek_v4_1/loop_support.py"] = ["helper:ready"]
        planned_writes.append((dst_helper, helper_code))

    for fp in _build_file_patches():
        target_path = root / fp.rel_path
        if not target_path.is_file():
            raise FileNotFoundError(f"Missing target file: {target_path}")
        original = target_path.read_text(encoding="utf-8")
        updated, statuses = _apply_edits_to_text(original, fp.edits, fp.rel_path)
        results[fp.rel_path] = statuses
        if updated != original:
            planned_writes.append((target_path, updated))

    if not dry_run and not check_only:
        for path, content in planned_writes:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.parent / f".{path.name}.loop_patch.tmp"
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)

    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply or verify the spark-ds41f vLLM DeepSeek-V4.1 loop patch."
    )
    parser.add_argument(
        "vllm_pkg_dir",
        type=Path,
        nargs="?",
        default=Path("/opt/spark-ds41f/candidate/vllm/vllm"),
        help="Path to the installed `vllm` package directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all patch anchors & AST validity without writing anything.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and syntax-check all patched files without modifying disk.",
    )
    parser.add_argument(
        "--loop-support",
        type=Path,
        default=None,
        help="Optional explicit path to loop_support.py.",
    )
    args = parser.parse_args(argv)
    mode = "CHECK" if args.check else ("DRY-RUN" if args.dry_run else "APPLY")
    results = patch_vllm_tree(
        args.vllm_pkg_dir,
        loop_support_src=args.loop_support,
        dry_run=args.dry_run,
        check_only=args.check,
    )
    print(f"[{mode}] {args.vllm_pkg_dir} ({PATCH_VERSION}):")
    for rel, statuses in results.items():
        print(f"  {rel}: {', '.join(statuses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
