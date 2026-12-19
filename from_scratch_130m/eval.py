"""Evaluation diagnostics for the StateRoute-130M from-scratch model.

Reports measured MQAR accuracy, router activity, cache/event statistics, and
offline persistence diagnostics. Results do not imply guaranteed density,
real-world recall, or a hardware memory limit.
"""

import argparse
import gc
import random
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F

from from_scratch_130m.src.config import StateRoute130MConfig
from from_scratch_130m.src.causal_lm import StateRoute130MCausalLM
from from_scratch_130m.src.data.mqar_dataset import MQARTaskConfig, generate_mqar_batch
from from_scratch_130m.src.data.telemetry_6dof import PhysicalAI6DOFConfig, generate_6dof_trajectory_batch
from from_scratch_130m.src.data.real_embodied_dataset import (
    RealEmbodiedConfig,
    generate_real_embodied_batch,
    stream_lerobot_kinematics_frames,
)


def set_seed(seed: int = 42) -> None:
    """Enforces deterministic seeding for evaluation reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_mqar_recall(
    model: StateRoute130MCausalLM,
    num_pairs_list: List[int] = [8, 16, 32, 64],
    seq_len: int = 1024,
    num_batches: int = 5,
    batch_size: int = 2,
    device: str = "cpu",
    target_density: float = 0.10,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """
    Measures synthetic MQAR accuracy across the requested key counts.
    """
    set_seed(seed)
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    results = {}

    for k_pairs in num_pairs_list:
        cfg = MQARTaskConfig(
            vocab_size=model.config.vocab_size,
            seq_len=seq_len,
            num_kv_pairs=k_pairs,
            num_queries=min(4, k_pairs),
            device=device,
        )

        total_queries = 0
        correct_queries = 0
        total_activation_rate = 0.0

        with torch.no_grad():
            for _ in range(num_batches):
                input_ids, labels, meta = generate_mqar_batch(cfg, batch_size=batch_size, device=dev)
                logits, aux_list = model(
                    input_ids,
                    target_density=target_density,
                    return_aux_info=True,
                    use_exact_inference=True,
                )

                preds = torch.argmax(logits, dim=-1)
                for b in range(batch_size):
                    batch_meta = meta["batch_meta"][b]
                    for query_key, target_val, query_pos in batch_meta["queries"]:
                        pred_val = preds[b, query_pos].item()
                        if pred_val == target_val:
                            correct_queries += 1
                        total_queries += 1

                layer_rates = [
                    aux["router_activation_rate"]
                    for aux in aux_list
                    if "router_activation_rate" in aux
                ]
                if layer_rates:
                    total_activation_rate += sum(layer_rates) / len(layer_rates)

                del input_ids, labels, logits, preds, aux_list

        acc = (correct_queries / max(1, total_queries)) * 100.0
        avg_activation_rate = total_activation_rate / max(1, num_batches)
        inverse_activation_rate = 1.0 / max(avg_activation_rate, 1e-4)

        results[k_pairs] = {
            "accuracy_pct": acc,
            "router_activation_rate_pct": avg_activation_rate * 100.0,
            "inverse_router_activation_rate": inverse_activation_rate,
            "queries_tested": total_queries,
        }
        print(
            f"[MQAR K={k_pairs:02d}] Recall: {acc:5.1f}% | "
            f"Router activation rate: {avg_activation_rate * 100:4.1f}% "
            f"(inverse rate {inverse_activation_rate:4.1f}x)"
        )

        # Clean cache between test sizes
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    return results


def evaluate_physical_telemetry(
    model: StateRoute130MCausalLM,
    total_timesteps: int = 2048,
    num_landmarks: int = 4,
    batch_size: int = 2,
    device: str = "cpu",
    target_density: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Report synthetic 6-DOF router activation rate and landmark-window overlap."""
    set_seed(seed)
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    cfg = PhysicalAI6DOFConfig(
        total_timesteps=total_timesteps,
        d_model=model.config.d_model,
        num_landmarks=num_landmarks,
        device=device,
    )

    with torch.no_grad():
        trajectories, landmark_positions, _ = generate_6dof_trajectory_batch(
            cfg, batch_size=batch_size, device=dev
        )

        logits, aux_list = model(
            inputs_embeds=trajectories,
            target_density=target_density,
            return_aux_info=True,
            use_exact_inference=True,
        )

        activation_rates = [
            a["router_activation_rate"]
            for a in aux_list
            if "router_activation_rate" in a
        ]
        activation_rate = sum(activation_rates) / len(activation_rates) if activation_rates else 0.0
        mask = aux_list[0]["mask"]
        router_score_mean = sum(a["router_score_mean"] for a in aux_list) / len(aux_list)

        landmarks_captured = 0
        total_landmarks = 0

        for b in range(batch_size):
            lm_list = landmark_positions[b]
            for pos in lm_list:
                total_landmarks += 1
                window_active = mask[b, pos : pos + cfg.landmark_span].sum().item()
                if window_active > 0:
                    landmarks_captured += 1

        inactive_token_pct = max(0.0, 1.0 - activation_rate) * 100.0
        capture_pct = (landmarks_captured / max(1, total_landmarks)) * 100.0
        inverse_activation_rate = 1.0 / max(activation_rate, 1e-4)

        results = {
            "inactive_token_pct": inactive_token_pct,
            "landmarks_captured_pct": capture_pct,
            "inverse_router_activation_rate": inverse_activation_rate,
            "router_activation_rate_pct": activation_rate * 100.0,
            "router_score_mean": router_score_mean,
        }

        print(
            f"[Physical AI 6-DOF] Inactive tokens: {inactive_token_pct:.1f}% | "
            f"Landmarks Captured: {landmarks_captured}/{total_landmarks} ({capture_pct:.1f}%) | "
            f"Inverse router activation rate: {inverse_activation_rate:.1f}x"
        )

        del trajectories, logits, aux_list
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        return results


def evaluate_real_internet_embodied(
    model: StateRoute130MCausalLM,
    repo_id: str = "lerobot/pusht",
    total_timesteps: int = 1024,
    batch_size: int = 2,
    device: str = "cpu",
    target_density: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates StateRoute-130M on genuine real-world robotics kinematics streamed over HTTP
    from the Hugging Face Hub (lerobot/pusht).

    Reports descriptive measurements on a requested LeRobot stream. These
    measurements do not establish general kurtosis, landmark-recall, sparsity,
    or persistence guarantees.
    """
    set_seed(seed)
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    cfg = RealEmbodiedConfig(
        repo_id=repo_id,
        total_timesteps=total_timesteps,
        d_model=model.config.d_model,
        device=device,
    )

    with torch.no_grad():
        trajectories, landmark_positions, meta = generate_real_embodied_batch(
            cfg, batch_size=batch_size, device=dev
        )

        logits, aux_list = model(
            inputs_embeds=trajectories,
            target_density=target_density,
            return_aux_info=True,
            use_exact_inference=True,
        )

        activation_rates = [
            a["router_activation_rate"]
            for a in aux_list
            if "router_activation_rate" in a
        ]
        activation_rate = sum(activation_rates) / len(activation_rates) if activation_rates else 0.0
        mask = aux_list[0]["mask"]
        router_score_mean = sum(a["router_score_mean"] for a in aux_list) / len(aux_list)

        landmarks_captured = 0
        total_landmarks = 0

        for b in range(batch_size):
            lm_list = landmark_positions[b]
            for pos in lm_list:
                total_landmarks += 1
                # Forward-dilation window (+16 frames)
                window_active = mask[b, pos : pos + 16].sum().item()
                if window_active > 0:
                    landmarks_captured += 1

        inactive_token_pct = max(0.0, 1.0 - activation_rate) * 100.0
        capture_pct = (landmarks_captured / total_landmarks) * 100.0 if total_landmarks > 0 else 0.0
        inverse_activation_rate = 1.0 / max(activation_rate, 1e-4)

        max_kurtosis = max(m["max_kurtosis"] for m in meta["batch_metrics"])
        mean_kurtosis = sum(m["max_kurtosis"] for m in meta["batch_metrics"]) / len(meta["batch_metrics"])

        results = {
            "inactive_token_pct": inactive_token_pct,
            "landmarks_captured_pct": capture_pct,
            "landmarks_captured_count": landmarks_captured,
            "total_landmarks_count": total_landmarks,
            "inverse_router_activation_rate": inverse_activation_rate,
            "router_activation_rate_pct": activation_rate * 100.0,
            "router_score_mean": router_score_mean,
            "max_kurtosis": max_kurtosis,
            "mean_kurtosis": mean_kurtosis,
            "repo_id": repo_id,
        }

        print(
            f"[LeRobot 130M diagnostic] Max Kurtosis: {max_kurtosis:.1f} | "
            f"Inactive tokens: {inactive_token_pct:.1f}% | "
            f"Landmarks Captured: {landmarks_captured}/{total_landmarks} ({capture_pct:.1f}%) | "
            f"Inverse router activation rate: {inverse_activation_rate:.1f}x"
        )

        del trajectories, logits, aux_list
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate StateRoute-130M")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--benchmark", type=str, default="all", choices=["mqar", "telemetry", "real_embodied", "all"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.device != "auto":
        dev = args.device

    config = StateRoute130MConfig(intermediate_size=704)
    model = StateRoute130MCausalLM(config)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)
        print(f"[Evaluation] Loaded checkpoint: {args.checkpoint}")

    if args.benchmark in ("mqar", "all"):
        print("\n--- Running MQAR Associative Recall Benchmark ---")
        evaluate_mqar_recall(model, device=dev, seed=args.seed)

    if args.benchmark in ("telemetry", "all"):
        print("\n--- Running Synthetic Physical AI 6-DOF Telemetry Benchmark ---")
        evaluate_physical_telemetry(model, device=dev, seed=args.seed)

    if args.benchmark in ("real_embodied", "all"):
        print("\n--- Running Real Internet Embodied Kinematics Benchmark (LeRobot) ---")
        evaluate_real_internet_embodied(model, device=dev, seed=args.seed)
