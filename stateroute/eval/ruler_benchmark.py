"""Synthetic RULER-style long-context needle retrieval benchmark.

Builds synthetic vector sequences with distinct key/value payloads. This is a
RULER-style diagnostic, not the official text benchmark or a trained-model
quality result. The StateRoute arm uses the same causal score, threshold, and
bounded cache as autoregressive decode; it does not force needle positions
into the active set.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import uuid
import torch
import torch.nn as nn
import torch.nn.functional as F

from stateroute.models.stateroute_block import StateRouteSSMBlock
from stateroute.core.three_zone_cache import ThreeZoneMemoryHierarchy


@dataclass
class RULERTestResult:
    task_name: str
    seq_len: int
    num_needles: int
    stateroute_accuracy: float
    stateroute_kv_mb: float
    dense_accuracy: float
    dense_kv_mb: float
    pure_ssm_accuracy: float
    vram_reduction_x: float


class RULERBenchmarkSuite:
    """
    Synthetic RULER-style evaluation harness for long-context retrieval.
    """

    def __init__(self, d_model: int = 512, device: str = "cpu"):
        self.d_model = d_model
        self.device = torch.device(device)
        self.current_keys: List[torch.Tensor] = []
        self.current_vals: List[torch.Tensor] = []
        self.current_positions: List[int] = []
        self.current_val_strings: List[str] = []

    @staticmethod
    def prepare_block_for_retrieval(block: StateRouteSSMBlock):
        """
        Configures projection matrices to perform associative recall:
        - Aligns query and key projections (W_k = W_q).
        - Aligns value projection and output projection (W_o = W_v^T).
        - Opens attention gate (bias = +5.0).
        - Sets a diagnostic router threshold tau (tau = 2.5).
        """
        with torch.no_grad():
            if block.num_heads == block.num_kv_heads:
                block.k_proj.weight.copy_(block.q_proj.weight)
                block.out_proj.weight.copy_(block.v_proj.weight.T)
            else:
                repeats = block.num_heads // block.num_kv_heads
                k_w = block.q_proj.weight.view(block.num_heads, block.head_dim, -1)[:block.num_kv_heads]
                block.k_proj.weight.copy_(k_w.reshape(block.num_kv_heads * block.head_dim, -1))
                v_w = block.v_proj.weight.view(block.num_kv_heads, block.head_dim, -1)
                v_w_rep = v_w.repeat_interleave(repeats, dim=0).reshape(block.num_heads * block.head_dim, -1)
                block.out_proj.weight.copy_(v_w_rep.T)
            block.gate_proj.bias.fill_(5.0)
            block.tau.fill_(2.5)

    def generate_ruler_sequence(
        self,
        task_type: str = "mniah",
        seq_len: int = 2048,
        num_needles: int = 5,
        target_needle_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        Generates synthetic RULER sequences with embedded symbolic anchors.
        """
        D = self.d_model
        key_len = 4
        val_len = 12
        needle_span = key_len + val_len

        # Background text/noise
        x = 0.05 * torch.randn(1, seq_len, D, device=self.device)

        margin = 32
        usable = max(64, seq_len - margin - 64)
        step = max(needle_span + 8, usable // (num_needles + 1))

        positions = []
        keys = []
        vals = []
        val_strings = []

        for i in range(num_needles):
            pos = min(seq_len - needle_span - 2, margin + i * step)
            positions.append(pos)

            val_str = f"payload_secret_{i}_{uuid.uuid4().hex[:8]}"
            val_strings.append(val_str)

            # High-information key trigger (syntactic anchor)
            k_tensor = 3.0 * torch.randn(1, key_len, D, device=self.device)
            # Distinct value payload (e.g. 12-token UUID)
            v_tensor = 1.2 * torch.randn(1, val_len, D, device=self.device)

            x[0, pos : pos + key_len] = k_tensor
            x[0, pos + key_len : pos + needle_span] = v_tensor

            keys.append(k_tensor)
            vals.append(v_tensor)

        # Target query placed at the final token
        safe_target_idx = target_needle_idx % max(1, len(keys))
        target_key = keys[safe_target_idx]
        target_val = vals[safe_target_idx]
        x[0, -1] = target_key[0, 0]

        self.current_keys = keys
        self.current_vals = vals
        self.current_positions = positions
        self.current_val_strings = val_strings

        return x, target_val, positions

    def verify_retrieval(
        self,
        attn_weights: Optional[torch.Tensor],
        active_idx: Optional[List[int]],
        positions: List[int],
        target_idx: int,
        target_val: torch.Tensor,
        out_vec: Optional[torch.Tensor] = None,
        x_seq: Optional[torch.Tensor] = None,
        candidate_str: Optional[str] = None,
        threshold: float = 0.85,
    ) -> Tuple[bool, int]:
        """
        Synthetic-vector top-1 retrieval verification.
        Evaluates:
        1. String lexical match if candidate_str is provided (strict: fails immediately on mismatch).
        2. Attention mass concentration on candidate needle positions.
        3. Embedding cosine similarity against candidate payload vectors (enforcing similarity threshold).
        """
        # Strategy 1: Lexical string matching (Strict: fails immediately if candidate_str provided but wrong)
        if candidate_str is not None:
            if not self.current_val_strings:
                return False, -1
            target_str = self.current_val_strings[target_idx].strip().lower()
            clean_cand = str(candidate_str).strip().lower()
            if target_str in clean_cand or clean_cand == target_str:
                # Ensure distractor strings are not present
                other_vals = [
                    s.strip().lower()
                    for i, s in enumerate(self.current_val_strings)
                    if i != target_idx
                ]
                if not any(other in clean_cand for other in other_vals):
                    return True, target_idx
            return False, -1

        target_pos = positions[target_idx]
        needle_span = 16

        # Strategy 2: Attention mass distribution across candidate needles
        if attn_weights is not None:
            candidate_attns = []
            for p in positions:
                if active_idx is not None:
                    p_active = [i for i, idx in enumerate(active_idx) if p <= idx < p + needle_span]
                    val = attn_weights[0, :, 0, p_active].sum().item() if p_active else 0.0
                else:
                    val = attn_weights[0, :, 0, p : p + needle_span].sum().item()
                candidate_attns.append(val)
            top1_attn = candidate_attns.index(max(candidate_attns))
            target_mass = candidate_attns[target_idx]
            other_masses = [v for i, v in enumerate(candidate_attns) if i != target_idx]
            max_other = max(other_masses) if other_masses else 0.0

            num_heads = attn_weights.shape[1]
            total_active = len(active_idx) if active_idx is not None else attn_weights.shape[-1]
            expected_uniform = num_heads * (needle_span / max(1, total_active))

            if len(candidate_attns) > 1:
                attn_valid = (top1_attn == target_idx and target_mass > max_other and target_mass > expected_uniform)
            else:
                p0 = positions[target_idx]
                key_len = 4
                if active_idx is not None:
                    p_key = [i for i, idx in enumerate(active_idx) if p0 <= idx < p0 + key_len]
                    key_mass = attn_weights[0, :, 0, p_key].sum().item() if p_key else 0.0
                else:
                    key_mass = attn_weights[0, :, 0, p0 : p0 + key_len].sum().item()
                expected_key_uniform = num_heads * (key_len / max(1, total_active))
                attn_valid = (
                    top1_attn == target_idx
                    and (
                        target_mass >= 1.35 * expected_uniform
                        or key_mass >= 1.35 * expected_key_uniform
                    )
                )

            if attn_valid:
                return True, top1_attn
            return False, -1

        # Strategy 3: Output vector cosine similarity
        if out_vec is not None and x_seq is not None:
            candidates = [x_seq[0, p + 4 : p + needle_span].mean(dim=0).view(-1) for p in positions]
            pred = (out_vec.view(-1) - x_seq[0, -1].view(-1))
            sims = [F.cosine_similarity(pred.unsqueeze(0), c.unsqueeze(0)).item() for c in candidates]
            top1_sim = sims.index(max(sims))
            if top1_sim == target_idx and max(sims) >= threshold:
                return True, top1_sim
            return False, -1

        return False, -1

    def run_memory_efficient_forward(
        self,
        block: StateRouteSSMBlock,
        x: torch.Tensor,
        target_density: float = 0.10,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Memory-efficient forward execution for long sequences (L in {4K, 16K, 64K, 128K}).
        Runs the SSM scan and causal routing in O(L) memory, then computes the
        final query against the real bounded three-zone active key set.
        Avoids allocating [B, H, L, L] attention tensors (up to 275 GB).
        """
        B, L, D = x.shape
        x_norm = block.norm(x)
        ssm_res = block.ssm(x_norm)
        y_ssm = ssm_res[0]
        B_norm = ssm_res[1]

        m_hat, _, _ = block.stationarity.normalize_sequence(B_norm)
        K_all = block.k_proj(x_norm).view(B, L, block.num_kv_heads, block.head_dim).transpose(1, 2)
        V_all = block.v_proj(x_norm).view(B, L, block.num_kv_heads, block.head_dim).transpose(1, 2)
        cache = ThreeZoneMemoryHierarchy(
            w_sink=block.w_sink,
            w_nursery=block.w_nursery,
            k_max=block.k_max,
            block_size=block.block_size,
            head_dim=block.head_dim,
            num_heads=block.num_kv_heads,
            device=x.device,
            dtype=x.dtype,
        )
        cache.prefill_sequence(K_all, V_all, m_hat, threshold=block.tau)
        K_act, V_act, active_indices = cache.get_active_kv()
        valid = active_indices[0] >= 0
        K_act, V_act = K_act[:, :, valid, :], V_act[:, :, valid, :]
        active_idx = active_indices[0, valid].tolist()
        active_mask = torch.zeros(L, dtype=torch.bool, device=x.device)
        if active_idx:
            active_mask[active_idx] = True

        # Query attention at token -1 ONLY
        Q_query = block.q_proj(x_norm[:, -1:]).view(B, 1, block.num_heads, block.head_dim).transpose(1, 2)
        repeats = block.num_heads // block.num_kv_heads
        if repeats > 1:
            K_act = K_act.repeat_interleave(repeats, dim=1)
            V_act = V_act.repeat_interleave(repeats, dim=1)

        scores = torch.matmul(Q_query, K_act.transpose(-1, -2)) / (block.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        y_attn_heads = torch.matmul(attn_weights.to(V_act.dtype), V_act)
        y_attn_flat = y_attn_heads.transpose(1, 2).reshape(B, 1, block.num_heads * block.head_dim)
        y_attn = block.out_proj(y_attn_flat)

        g = torch.sigmoid(block.gate_proj(x_norm[:, -1:]))
        y_final = y_ssm[:, -1:] + g * y_attn
        out_last = x[:, -1:] + y_final

        active_history_fraction = float(len(active_idx) / max(1, L))
        aux_info = {
            "active_history_fraction": active_history_fraction,
            "mask": active_mask.unsqueeze(0),
            "active_idx": active_idx,
            "query_attn": attn_weights,
            "y_ssm_last": y_ssm[0, -1],
        }
        return out_last, aux_info

    def run_benchmark(
        self,
        block: StateRouteSSMBlock,
        task_type: str = "mniah",
        seq_lengths: List[int] = None,
        num_needles: int = 4,
        target_density: float = 0.10,
    ) -> List[RULERTestResult]:
        """
        Runs the synthetic RULER-style test matrix; results are not official RULER scores.
        """
        if seq_lengths is None:
            seq_lengths = [1024, 2048, 4096]

        results = []
        block.eval()

        for L in seq_lengths:
            stateroute_correct = 0
            dense_correct = 0
            pure_ssm_correct = 0
            trials = 1 if L >= 65536 else 3

            for trial in range(trials):
                target_idx = trial % num_needles
                x, target_val, positions = self.generate_ruler_sequence(
                    task_type=task_type,
                    seq_len=L,
                    num_needles=num_needles,
                    target_needle_idx=target_idx,
                )

                with torch.no_grad():
                    # 1. StateRoute Evaluation (memory-efficient query forward)
                    out_last, aux_info = self.run_memory_efficient_forward(
                        block=block,
                        x=x,
                        target_density=target_density,
                    )

                    tr_succ, _ = self.verify_retrieval(
                        attn_weights=aux_info["query_attn"],
                        active_idx=aux_info["active_idx"],
                        positions=positions,
                        target_idx=target_idx,
                        target_val=target_val,
                        out_vec=out_last[0, -1],
                        x_seq=x,
                    )
                    if tr_succ:
                        stateroute_correct += 1

                    # 2. Dense Attention Baseline (all tokens unmasked)
                    x_norm = block.norm(x)
                    Q_query = block.q_proj(x_norm[:, -1:]).view(1, 1, block.num_heads, block.head_dim).transpose(1, 2)
                    K_all = block.k_proj(x_norm).view(1, L, block.num_kv_heads, block.head_dim).transpose(1, 2)
                    repeats = block.num_heads // block.num_kv_heads
                    if repeats > 1:
                        K_all = K_all.repeat_interleave(repeats, dim=1)
                    dense_scores = torch.matmul(Q_query, K_all.transpose(-1, -2)) / (block.head_dim ** 0.5)
                    dense_attn = F.softmax(dense_scores, dim=-1)
                    dense_succ, _ = self.verify_retrieval(
                        attn_weights=dense_attn,
                        active_idx=None,
                        positions=positions,
                        target_idx=target_idx,
                        target_val=target_val,
                    )
                    if dense_succ:
                        dense_correct += 1

                    # 3. Pure SSM Baseline (Mamba-2 state only, no attention)
                    y_ssm_last = aux_info["y_ssm_last"]
                    candidates = [x[0, p + 4 : p + 16].mean(dim=0).view(-1) for p in positions]
                    ssm_sims = [F.cosine_similarity(y_ssm_last.view(-1).unsqueeze(0), c.unsqueeze(0)).item() for c in candidates]
                    if ssm_sims.index(max(ssm_sims)) == target_idx:
                        pure_ssm_correct += 1

            stateroute_acc = float(stateroute_correct / trials) * 100.0
            dense_acc = float(dense_correct / trials) * 100.0
            pure_ssm_acc = float(pure_ssm_correct / trials) * 100.0

            # Count K and V storage using this block's actual dimensions and dtype.
            num_kv_heads = block.num_kv_heads
            head_dim = block.head_dim
            bytes_per_tok = 2 * num_kv_heads * head_dim * x.element_size()

            dense_mb = (L * bytes_per_tok) / (1024 * 1024)
            stateroute_mb = (len(aux_info["active_idx"]) * bytes_per_tok) / (1024 * 1024)

            res = RULERTestResult(
                task_name=task_type.upper(),
                seq_len=L,
                num_needles=num_needles,
                stateroute_accuracy=stateroute_acc,
                stateroute_kv_mb=stateroute_mb,
                dense_accuracy=dense_acc,
                dense_kv_mb=dense_mb,
                pure_ssm_accuracy=pure_ssm_acc,
                vram_reduction_x=dense_mb / max(stateroute_mb, 1e-4),
            )
            results.append(res)

        return results
