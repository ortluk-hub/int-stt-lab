#!/usr/bin/env python3
"""
Generate manifest JSONL files from Common Voice TSV files.
Each line: {"audio_path": "...", "transcript": "...", "duration": float, "speaker_id": "..."}

Usage:
    python make_manifest.py --tsv-dir /path/to/cv-corpus-26.0-2026-06-12/en --out-dir data/manifests
"""

import argparse
import json
import os
import sys
from pathlib import Path


def clean_transcript(text: str) -> str:
    """Lowercase and remove punctuation."""
    import string
    text = text.lower().strip()
    # Remove punctuation but keep spaces
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Normalize whitespace
    text = ' '.join(text.split())
    return text


def process_split(tsv_path: Path, clips_dir: Path, split_name: str, max_samples: int | None = None):
    """Process a single TSV split and yield manifest entries."""
    import csv
    
    count = 0
    missing_audio = 0
    
    with open(tsv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if max_samples and count >= max_samples:
                break
                
            # Required fields
            client_id = row.get('client_id', '').strip()
            path = row.get('path', '').strip()
            sentence = row.get('sentence', '').strip()
            
            if not path or not sentence:
                continue
            
            # Audio file path
            audio_path = clips_dir / path
            if not audio_path.exists():
                missing_audio += 1
                continue
            
            # Get duration (from clip_durations.tsv if available, else estimate)
            # For now, we'll estimate from file size or skip - we can compute properly later
            duration = 0.0  # placeholder, will be filled by feature extraction
            
            # Clean transcript
            transcript = clean_transcript(sentence)
            if not transcript:
                continue
            
            yield {
                "audio_path": str(audio_path.relative_to(clips_dir.parent)),
                "transcript": transcript,
                "duration": duration,
                "speaker_id": client_id
            }
            count += 1
    
    if missing_audio > 0:
        print(f"  {split_name}: {missing_audio} missing audio files", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Generate ASR manifests from Common Voice TSV")
    parser.add_argument("--tsv-dir", required=True, help="Directory containing train.tsv, dev.tsv, test.tsv")
    parser.add_argument("--out-dir", required=True, help="Output directory for manifest JSONL files")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples per split (for testing)")
    parser.add_argument("--clips-dir", default=None, help="Clips directory (default: tsv-dir/clips)")
    args = parser.parse_args()
    
    tsv_dir = Path(args.tsv_dir)
    out_dir = Path(args.out_dir)
    clips_dir = Path(args.clips_dir) if args.clips_dir else tsv_dir / "clips"
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    splits = ["train", "dev", "test"]
    
    for split in splits:
        tsv_path = tsv_dir / f"{split}.tsv"
        if not tsv_path.exists():
            print(f"Warning: {tsv_path} not found, skipping", file=sys.stderr)
            continue
        
        out_path = out_dir / f"{split}.jsonl"
        print(f"Processing {split}...")
        
        count = 0
        with open(out_path, 'w', encoding='utf-8') as f:
            for entry in process_split(tsv_path, clips_dir, split, args.max_samples):
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                count += 1
        
        print(f"  {split}: {count} entries written to {out_path}")
    
    # Summary
    print("\n=== Manifest Summary ===")
    for split in splits:
        out_path = out_dir / f"{split}.jsonl"
        if out_path.exists():
            lines = sum(1 for _ in open(out_path))
            print(f"  {split}: {lines} entries")


if __name__ == "__main__":
    main()