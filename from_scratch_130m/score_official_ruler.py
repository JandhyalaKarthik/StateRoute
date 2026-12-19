"""Invoke the pinned NVIDIA RULER scorer without installing the NeMo package.

The upstream legacy evaluator imports NeMo only for JSONL manifest I/O. This
wrapper provides that tiny interface and executes the unmodified official
evaluator and task metric functions.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import types
from pathlib import Path


def _jsonl_read(path):
    with open(path, "r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _jsonl_write(path, rows, ensure_ascii=True):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")


def _install_nemo_manifest_stub() -> None:
    package_names = (
        "nemo",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.parts",
        "nemo.collections.asr.parts.utils",
    )
    for name in package_names:
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    manifest = types.ModuleType("nemo.collections.asr.parts.utils.manifest_utils")
    manifest.read_manifest = _jsonl_read
    manifest.write_manifest = _jsonl_write
    sys.modules[manifest.__name__] = manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruler-root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    if not args.prediction_dir.is_dir():
        raise FileNotFoundError(
            f"Prediction directory does not exist: {args.prediction_dir}. "
            "Run the inference command successfully before scoring."
        )
    prediction_files = list(args.prediction_dir.glob("*.jsonl"))
    if not prediction_files:
        raise FileNotFoundError(
            f"No prediction JSONL files found in {args.prediction_dir}. "
            "Run the inference command successfully before scoring."
        )

    evaluator = args.ruler_root / "scripts" / "eval" / "evaluate.py"
    if not evaluator.is_file():
        raise FileNotFoundError(evaluator)
    sys.path.insert(0, str(evaluator.parent))
    _install_nemo_manifest_stub()
    sys.argv = [
        str(evaluator),
        "--data_dir",
        str(args.prediction_dir),
        "--benchmark",
        "synthetic",
        "--verbose",
        str(args.verbose),
    ]
    runpy.run_path(str(evaluator), run_name="__main__")


if __name__ == "__main__":
    main()
