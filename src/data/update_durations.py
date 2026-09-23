#!/usr/bin/env python3
"""
Update manifest files with actual durations from clip_durations.tsv.
"""

import json
from pathlib import Path


def load_durations(clip_durations_path: Path) -> dict:
    """Load clip durations from TSV file."""
    durations = {}
    with open(clip_durations_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('clip'):
                continue
            parts = line.strip().split('\t')
            if len(parts) == 2:
                clip, dur_ms = parts
                durations[clip] = float(dur_ms) / 1000.0
    return durations


def update_manifest(manifest_path: Path, durations: dict, out_path: Path | None = None):
    """Update manifest with actual durations."""
    if out_path is None:
        out_path = manifest_path
    
    updated = 0
    missing = 0
    
    # Read all entries first (to avoid truncating input file)
    entries = []
    with open(manifest_path, 'r', encoding='utf-8') as f_in:
        for line in f_in:
            entry = json.loads(line.strip())
            audio_rel = entry.get('audio_path', '')
            # Remove 'clips/' prefix if present
            clip_name = audio_rel.replace('clips/', '')
            
            if clip_name in durations:
                entry['duration'] = durations[clip_name]
                updated += 1
            else:
                missing += 1
                # Keep original (0.0 or estimated)
            
            entries.append(entry)
    
    # Write back
    with open(out_path, 'w', encoding='utf-8') as f_out:
        for entry in entries:
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"  Updated: {updated}, Missing: {missing}")
    return updated, missing


def main():
    clip_durations_path = Path("/home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en/clip_durations.tsv")
    manifest_dir = Path("/home/ortluk/ortluk-hub/int-stt-lab/data/manifests")
    
    print("Loading clip durations...")
    durations = load_durations(clip_durations_path)
    print(f"  Loaded {len(durations)} durations")
    
    for split in ["train", "dev", "test"]:
        manifest_path = manifest_dir / f"{split}.jsonl"
        if manifest_path.exists():
            print(f"Updating {split}...")
            update_manifest(manifest_path, durations)
        else:
            print(f"  {split} manifest not found")


if __name__ == "__main__":
    main()