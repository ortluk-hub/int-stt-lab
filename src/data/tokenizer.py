#!/usr/bin/env python3
"""
Build tokenizer from transcripts using HuggingFace tokenizers.
Creates character-level + BPE tokenizer with special tokens.

Usage:
    python tokenizer.py --manifests data/manifests/train.jsonl --vocab-size 1024 --out-dir data/tokenizer
"""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


def build_tokenizer(transcripts: list[str], vocab_size: int = 1024) -> Tokenizer:
    """Build a BPE tokenizer from transcripts."""
    
    # Initialize BPE model with unk token
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    
    # Pre-tokenization: split into characters
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    # Decoder
    tokenizer.decoder = decoders.ByteLevel()
    
    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[
            "[PAD]",      # 0
            "[UNK]",      # 1
            "[BOS]",      # 2
            "[EOS]",      # 3
            "[BLANK]",    # 4 - CTC blank token
        ],
        show_progress=True,
    )
    
    # Train from iterator
    def transcript_iterator():
        for t in transcripts:
            yield t
    
    tokenizer.train_from_iterator(transcript_iterator(), trainer=trainer)
    
    # Post-processor for BOS/EOS
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] [BOS] $B [EOS]",
        special_tokens=[
            ("[BOS]", tokenizer.token_to_id("[BOS]")),
            ("[EOS]", tokenizer.token_to_id("[EOS]")),
        ],
    )
    
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description="Build tokenizer from manifests")
    parser.add_argument("--manifests", nargs="+", required=True, help="Manifest JSONL files")
    parser.add_argument("--vocab-size", type=int, default=1024, help="Vocabulary size")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit transcripts (for testing)")
    
    args = parser.parse_args()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect transcripts
    transcripts = []
    for manifest_path in args.manifests:
        print(f"Reading transcripts from {manifest_path}...")
        with open(manifest_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if args.max_samples and i >= args.max_samples:
                    break
                entry = json.loads(line.strip())
                transcript = entry.get('transcript', '').strip()
                if transcript:
                    transcripts.append(transcript)
    
    print(f"Total transcripts: {len(transcripts)}")
    
    # Build tokenizer
    print("Building tokenizer...")
    tokenizer = build_tokenizer(transcripts, args.vocab_size)
    
    # Save
    tokenizer.save(str(out_dir / "tokenizer.json"))
    
    # Also save vocab and merges separately for inspection
    vocab = tokenizer.get_vocab()
    with open(out_dir / "vocab.json", 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    
    # Extract merges
    merges = []
    for token, idx in sorted(vocab.items(), key=lambda x: x[1]):
        if ' ' in token and len(token) > 1:  # BPE merges have spaces
            parts = token.split(' ')
            if len(parts) == 2:
                merges.append(f"{parts[0]} {parts[1]}")
    
    with open(out_dir / "merges.txt", 'w', encoding='utf-8') as f:
        f.write("#version: 0.2\n")
        for merge in merges:
            f.write(merge + "\n")
    
    # Verify
    print(f"\nTokenizer saved to {out_dir}")
    print(f"Vocab size: {len(vocab)}")
    print(f"Special tokens:")
    for tok in ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[BLANK]"]:
        tid = tokenizer.token_to_id(tok)
        print(f"  {tok}: {tid}")
    
    # Test round-trip
    test_text = "hello world this is a test"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded.ids)
    print(f"\nRound-trip test:")
    print(f"  Input:    {test_text}")
    print(f"  Tokens:   {encoded.tokens}")
    print(f"  IDs:      {encoded.ids}")
    print(f"  Decoded:  {decoded}")
    print(f"  Match:    {test_text == decoded}")


if __name__ == "__main__":
    main()