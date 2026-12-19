"""Evaluate a completed Stage 2B checkpoint on an independent MQAR set."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from from_scratch_130m.run_zoology_zone3_stage2a_mlx import (
    _config,
    _make_model,
    evaluate_model,
)


def evaluate_checkpoint(
    checkpoint, *, seed, examples, batch_size, eval_seed, output
):
    config = _config("learned", w_sink=1)
    model = _make_model("learned", config, seed=seed)
    model.load_weights(str(checkpoint))
    model.eval()
    metrics = evaluate_model(
        model,
        "learned",
        config,
        examples=examples,
        batch_size=batch_size,
        seed=eval_seed,
        prepend_bos=False,
    )
    result = {
        "benchmark": "Zoology MQAR",
        "stage": "Stage 2B independent final evaluation",
        "checkpoint": str(checkpoint),
        "seed": seed,
        "examples": examples,
        "eval_seed": eval_seed,
        "w_sink": 1,
        "w_nursery": 16,
        "k_max": 32,
        "admission_span": 1,
        "max_active_slots": 49,
        **metrics,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    print(f"saved={output}", flush=True)
    del model
    mx.clear_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=700_044)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_checkpoint(
        args.checkpoint,
        seed=args.seed,
        examples=args.examples,
        batch_size=args.batch_size,
        eval_seed=args.eval_seed,
        output=args.output,
    )


if __name__ == "__main__":
    main()
