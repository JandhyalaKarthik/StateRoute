#!/usr/bin/env python3
"""Stream FineWeb-Edu sample-10BT into deterministic GPT-2 uint16 token shards.

Train/validation assignment is document-content based, so identical documents
cannot cross the split even if they have different source IDs or appear in
different parquet files.  The source revision and tokenizer revision are
resolved/pinned and written to the output manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_CONFIG = "sample-10BT"
DEFAULT_TOKENIZER = "openai-community/gpt2"
DEFAULT_TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DEFAULT_OUTPUT_ROOT = Path("from_scratch_130m/metrics/real_text_pilot/data")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_document(tokenizer, text: str) -> list[int]:
    # Tokenizing an entire document is intentional: it will later be packed
    # into multiple 4K examples. The fast backend avoids the misleading
    # per-document max_length warning while preserving the exact tokenizer.
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return backend.encode(text, add_special_tokens=False).ids
    return tokenizer.encode(text, add_special_tokens=False, truncation=False)


class TokenShardWriter:
    """Write packed uint16 token IDs into fixed-size, atomically replaced files."""

    def __init__(self, output_dir: Path, prefix: str, shard_tokens: int):
        self.output_dir = output_dir
        self.prefix = prefix
        self.shard_tokens = shard_tokens
        self.parts: list[np.ndarray] = []
        self.pending_tokens = 0
        self.total_tokens = 0
        self.shards: list[dict[str, Any]] = []
        self.shard_index = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, token_ids: list[int] | np.ndarray) -> None:
        ids = np.asarray(token_ids, dtype=np.int64)
        offset = 0
        while offset < len(ids):
            room = self.shard_tokens - self.pending_tokens
            take = min(room, len(ids) - offset)
            piece = ids[offset : offset + take]
            if piece.size and (int(piece.min()) < 0 or int(piece.max()) > 65535):
                raise ValueError("token ID is outside uint16 range")
            self.parts.append(piece.astype(np.uint16, copy=True))
            self.pending_tokens += take
            self.total_tokens += take
            offset += take
            if self.pending_tokens == self.shard_tokens:
                self._flush()

    def append_document(
        self, body: list[int], eos_token_id: int, token_limit: int
    ) -> tuple[int, bool]:
        """Append body plus EOS, clipping only the final document to token_limit."""
        remaining = token_limit - self.total_tokens
        if remaining < 2 or len(body) == 0:
            return 0, False
        clipped = len(body) >= remaining
        selected = body[: remaining - 1] if clipped else body
        if len(selected) == 0:
            return 0, False
        self.write([*selected, eos_token_id])
        return len(selected) + 1, clipped

    def _flush(self) -> None:
        if not self.pending_tokens:
            return
        filename = f"{self.prefix}-{self.shard_index:05d}.bin"
        final_path = self.output_dir / filename
        tmp_path = self.output_dir / f".{filename}.tmp"
        payload = np.concatenate(self.parts).astype(np.uint16, copy=False)
        with tmp_path.open("wb") as stream:
            payload.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, final_path)
        self.shards.append(
            {
                "path": filename,
                "tokens": int(payload.size),
                "bytes": int(final_path.stat().st_size),
                "sha256": sha256_file(final_path),
            }
        )
        self.shard_index += 1
        self.parts.clear()
        self.pending_tokens = 0

    def close(self) -> None:
        self._flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset-revision", default=None,
                        help="HF commit SHA; omitted resolves main once and pins that SHA")
    parser.add_argument("--tokenizer-revision", default=DEFAULT_TOKENIZER_REVISION)
    parser.add_argument("--train-tokens", type=int, default=10_000_000)
    parser.add_argument("--validation-tokens", type=int, default=1_000_000)
    parser.add_argument("--long-document-tokens", type=int, default=500_000)
    parser.add_argument("--long-document-min-tokens", type=int, default=2048)
    parser.add_argument("--shard-tokens", type=int, default=1_000_000)
    parser.add_argument("--validation-modulus", type=int, default=20)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    for name in ("train_tokens", "validation_tokens", "long_document_tokens",
                 "long_document_min_tokens", "shard_tokens", "validation_modulus"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if args.shard_tokens == 0 or args.validation_modulus < 2:
        parser.error("shard size must be positive and validation modulus at least 2")
    return args


def main() -> None:
    args = parse_args()
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    revision = args.dataset_revision
    if revision is None:
        revision = HfApi().dataset_info(DEFAULT_DATASET, revision="main").sha
    if not revision:
        raise RuntimeError("could not resolve a FineWeb-Edu dataset revision")

    output_dir = args.output_root / f"fineweb_edu_sample10bt_gpt2_{revision[:8]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_TOKENIZER,
        revision=args.tokenizer_revision,
        model_max_length=4096,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    if len(tokenizer) != 50_257 or tokenizer.eos_token_id != 50_256:
        raise RuntimeError(
            f"expected GPT-2 vocab 50257/EOS 50256; got {len(tokenizer)}/"
            f"{tokenizer.eos_token_id}"
        )
    if tokenizer.model_max_length != 4096:
        raise RuntimeError("tokenizer model_max_length was not set to 4096")

    train_writer = TokenShardWriter(output_dir, "train", args.shard_tokens)
    val_writer = TokenShardWriter(output_dir, "validation", args.shard_tokens)
    docs = {"train": 0, "validation": 0, "long_validation": 0}
    clipped = {"train": 0, "validation": 0, "long_validation": 0}
    seen = 0
    started = time.perf_counter()

    stream = load_dataset(
        DEFAULT_DATASET,
        name=DEFAULT_CONFIG,
        split="train",
        streaming=True,
        revision=revision,
    )
    print(
        f"source={DEFAULT_DATASET}/{DEFAULT_CONFIG}@{revision} "
        f"tokenizer={DEFAULT_TOKENIZER}@{args.tokenizer_revision} "
        f"vocab={len(tokenizer)} eos={tokenizer.eos_token_id} "
        f"output={output_dir}",
        flush=True,
    )

    for row in stream:
        if args.max_documents is not None and seen >= args.max_documents:
            break
        seen += 1
        text = row.get("text") or ""
        if not text.strip():
            continue
        raw_text = text.encode("utf-8")
        split_bucket = int.from_bytes(hashlib.sha256(raw_text).digest()[:8], "big") % args.validation_modulus
        is_validation = split_bucket == 0

        if is_validation and val_writer.total_tokens < args.validation_tokens:
            ids = encode_document(tokenizer, text)
        elif not is_validation and train_writer.total_tokens < args.train_tokens:
            ids = encode_document(tokenizer, text)
        else:
            ids = []

        if is_validation:
            if val_writer.total_tokens < args.validation_tokens and ids:
                count, was_clipped = val_writer.append_document(
                    ids, tokenizer.eos_token_id, args.validation_tokens
                )
                if count:
                    docs["validation"] += 1
                    clipped["validation"] += int(was_clipped)
        elif train_writer.total_tokens < args.train_tokens and ids:
            count, was_clipped = train_writer.append_document(
                ids, tokenizer.eos_token_id, args.train_tokens
            )
            if count:
                docs["train"] += 1
                clipped["train"] += int(was_clipped)

        if seen % 1000 == 0:
            print(
                f"documents={seen:,} train_tokens={train_writer.total_tokens:,}/"
                f"{args.train_tokens:,} validation_tokens={val_writer.total_tokens:,}/"
                f"{args.validation_tokens:,}",
                flush=True,
            )
        if (
            train_writer.total_tokens >= args.train_tokens
            and val_writer.total_tokens >= args.validation_tokens
        ):
            break

    train_writer.close()
    val_writer.close()
    if (
        train_writer.total_tokens < args.train_tokens
        or val_writer.total_tokens < args.validation_tokens
    ):
        raise RuntimeError(
            "stream ended before the requested token targets were met: "
            f"train={train_writer.total_tokens}/{args.train_tokens}, "
            f"validation={val_writer.total_tokens}/{args.validation_tokens}; "
            "inspect the manifest or increase --max-documents"
        )

    # Derive the auxiliary long-document set from the already-complete
    # held-out token stream. This avoids a second remote scan and guarantees
    # the diagnostic contains only documents already in representative val.
    long_writer = TokenShardWriter(output_dir, "validation-long-docs", args.shard_tokens)
    validation_ids = np.concatenate([
        np.fromfile(output_dir / shard["path"], dtype=np.uint16)
        for shard in val_writer.shards
    ])
    document_start = 0
    for end in np.flatnonzero(validation_ids == tokenizer.eos_token_id):
        body = validation_ids[document_start:end]
        if body.size >= args.long_document_min_tokens and (
            long_writer.total_tokens < args.long_document_tokens
        ):
            count, was_clipped = long_writer.append_document(
                body, tokenizer.eos_token_id, args.long_document_tokens
            )
            if count:
                docs["long_validation"] += 1
                clipped["long_validation"] += int(was_clipped)
        document_start = int(end) + 1
        if long_writer.total_tokens >= args.long_document_tokens:
            break
    if document_start < validation_ids.size and long_writer.total_tokens < args.long_document_tokens:
        raise RuntimeError("validation token shard ended without an EOS document boundary")
    long_writer.close()
    if args.long_document_tokens and not long_writer.total_tokens:
        print("warning: no qualifying long documents in this validation sample", flush=True)

    manifest = {
        "source": {
            "dataset": DEFAULT_DATASET,
            "config": DEFAULT_CONFIG,
            "split": "train",
            "revision": revision,
            "license": "ODC-BY",
            "documents_scanned": seen,
            "split_policy": (
                f"sha256(UTF-8 document text) first 8 bytes modulo "
                f"{args.validation_modulus}; bucket 0 is validation"
            ),
            "duplicate_exact_text_stays_in_one_split": True,
        },
        "tokenizer": {
            "name": DEFAULT_TOKENIZER,
            "revision": args.tokenizer_revision,
            "vocab_size": len(tokenizer),
            "eos_token_id": tokenizer.eos_token_id,
            "model_max_length": tokenizer.model_max_length,
            "storage_dtype": "uint16",
        },
        "packing": {
            "documents_separated_by_eos": True,
            "train_target_tokens": args.train_tokens,
            "validation_target_tokens": args.validation_tokens,
            "long_document_min_body_tokens": args.long_document_min_tokens,
            "long_document_max_tokens": args.long_document_tokens,
            "long_document_shard_is_validation_subset_for_router_diagnostics_only": True,
            "final_document_may_be_clipped_to_fill_target": True,
            "clipped_documents": clipped,
        },
        "splits": {
            "train": {"documents": docs["train"], "tokens": train_writer.total_tokens,
                      "shards": train_writer.shards},
            "validation": {"documents": docs["validation"], "tokens": val_writer.total_tokens,
                           "shards": val_writer.shards},
            "validation_long_documents": {
                "documents": docs["long_validation"],
                "tokens": long_writer.total_tokens,
                "shards": long_writer.shards,
            },
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    manifest_path = output_dir / "manifest.json"
    temp_manifest = output_dir / ".manifest.json.tmp"
    temp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "documents_scanned": seen,
        "train_tokens": train_writer.total_tokens,
        "validation_tokens": val_writer.total_tokens,
        "long_validation_tokens": long_writer.total_tokens,
        "elapsed_seconds": manifest["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
