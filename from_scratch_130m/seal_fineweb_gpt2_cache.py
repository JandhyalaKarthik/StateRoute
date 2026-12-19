#!/usr/bin/env python3
"""Recover a manifest and long-document subset from complete local token shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from from_scratch_130m.prepare_fineweb_gpt2 import TokenShardWriter, sha256_file


DEFAULT_DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
DEFAULT_TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def shard_metadata(data_dir: Path, prefix: str) -> tuple[list[dict[str, Any]], int]:
    records = []
    total = 0
    for path in sorted(data_dir.glob(f"{prefix}-[0-9][0-9][0-9][0-9][0-9].bin")):
        size = path.stat().st_size
        if size % 2:
            raise ValueError(f"uint16 shard has an odd byte count: {path}")
        count = size // 2
        records.append({
            "path": path.name,
            "tokens": count,
            "bytes": size,
            "sha256": sha256_file(path),
        })
        total += count
    if not records:
        raise FileNotFoundError(f"no complete {prefix}-NNNNN.bin shards in {data_dir}")
    return records, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--tokenizer-revision", default=DEFAULT_TOKENIZER_REVISION)
    parser.add_argument("--minimum-long-document-tokens", type=int, default=2048)
    parser.add_argument("--maximum-long-document-tokens", type=int, default=500_000)
    parser.add_argument("--shard-tokens", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.minimum_long_document_tokens < 1 or args.maximum_long_document_tokens < 0:
        parser.error("long-document token limits must be non-negative")

    data_dir = args.data_dir
    train_shards, train_count = shard_metadata(data_dir, "train")
    val_shards, val_count = shard_metadata(data_dir, "validation")
    eos_id = 50_256
    val_tokens = np.concatenate([
        np.fromfile(data_dir / item["path"], dtype=np.uint16) for item in val_shards
    ])
    if val_tokens.size != val_count:
        raise ValueError("validation shard lengths do not add to the manifest count")

    long_writer = TokenShardWriter(
        data_dir, "validation-long-docs", args.shard_tokens
    )
    long_documents = 0
    start = 0
    for end in np.flatnonzero(val_tokens == eos_id):
        body = val_tokens[start:end]
        if (
            body.size >= args.minimum_long_document_tokens
            and long_writer.total_tokens < args.maximum_long_document_tokens
        ):
            count, _ = long_writer.append_document(
                body.tolist(), eos_id, args.maximum_long_document_tokens
            )
            if count:
                long_documents += 1
        start = int(end) + 1
        if long_writer.total_tokens >= args.maximum_long_document_tokens:
            break
    if start < val_tokens.size and long_writer.total_tokens < args.maximum_long_document_tokens:
        raise ValueError("validation tokens do not end at an EOS document boundary")
    long_writer.close()

    train_documents = int(np.count_nonzero(
        np.concatenate([np.fromfile(data_dir / item["path"], dtype=np.uint16) for item in train_shards])
        == eos_id
    ))
    validation_documents = int(np.count_nonzero(val_tokens == eos_id))
    manifest = {
        "source": {
            "dataset": "HuggingFaceFW/fineweb-edu",
            "config": "sample-10BT",
            "split": "train",
            "revision": args.dataset_revision,
            "license": "ODC-BY",
            "documents_scanned": None,
            "split_policy": (
                "sha256(UTF-8 document text) first 8 bytes modulo 20; "
                "bucket 0 is validation"
            ),
            "duplicate_exact_text_stays_in_one_split": True,
            "manifest_recovered_from_local_shards": True,
        },
        "tokenizer": {
            "name": "openai-community/gpt2",
            "revision": args.tokenizer_revision,
            "vocab_size": 50_257,
            "eos_token_id": eos_id,
            "model_max_length": 4096,
            "storage_dtype": "uint16",
        },
        "packing": {
            "documents_separated_by_eos": True,
            "final_document_may_be_clipped_to_fill_target": True,
            "clipped_documents": "not recoverable from packed token shards",
            "long_document_min_body_tokens": args.minimum_long_document_tokens,
            "long_document_max_tokens": args.maximum_long_document_tokens,
            "long_document_shard_is_validation_subset_for_router_diagnostics_only": True,
        },
        "splits": {
            "train": {"documents": train_documents, "tokens": train_count,
                      "shards": train_shards},
            "validation": {"documents": validation_documents, "tokens": val_count,
                           "shards": val_shards},
            "validation_long_documents": {
                "documents": long_documents,
                "tokens": long_writer.total_tokens,
                "shards": long_writer.shards,
            },
        },
    }
    manifest_path = data_dir / "manifest.json"
    temp_path = data_dir / ".manifest.json.tmp"
    temp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "train_tokens": train_count,
        "validation_tokens": val_count,
        "validation_documents": validation_documents,
        "long_document_tokens": long_writer.total_tokens,
        "long_documents": long_documents,
    }, indent=2))


if __name__ == "__main__":
    main()
