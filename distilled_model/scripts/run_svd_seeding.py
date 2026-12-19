"""CLI script for Phase 0 SVD key projection seeding."""

import argparse
from pathlib import Path
from stateroute.distill.svd_seeding import run_svd_seeding_on_model


def main():
    parser = argparse.ArgumentParser(description="Run Phase 0 SVD Seeding on Qwen3.5")
    parser.add_argument("--model-scale", type=str, default="9b", choices=["9b", "27b"], help="Model scale to seed")
    parser.add_argument("--d-state", type=int, default=128, help="Mamba-2 SSM state dimension")
    parser.add_argument("--dry-run", action="store_true", help="Inspect layer types without computing SVD")
    args = parser.parse_args()

    print(f"=== Starting Phase 0 SVD Seeding for {args.model_scale.upper()} (d_state={args.d_state}) ===")
    result = run_svd_seeding_on_model(
        model_scale=args.model_scale,
        d_state=args.d_state,
        dry_run=args.dry_run,
    )
    print("Result:", result)


if __name__ == "__main__":
    main()
