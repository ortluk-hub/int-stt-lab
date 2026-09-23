import json
import os
from pathlib import Path
from src.data.asr_dataset import ASRDataset

manifest_path = 'data/manifests/dev_small.jsonl'
feature_dir = 'data/features/dev_small'
tokenizer_path = 'data/tokenizer/tokenizer.json'
stats_path = 'data/features/global_stats.json'
clips_dir = '/home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en'
max_duration = 8.0

print("Loading manifest...")
with open(manifest_path, 'r') as f:
    lines = f.readlines()
    print(f"Total lines in manifest: {len(lines)}")
    for i, line in enumerate(lines):
        print(f"  {i}: {line.strip()}")
        try:
            obj = json.loads(line)
            print(f"    audio_path: {obj.get('audio_path')}")
        except:
            print("    Invalid JSON")

print("\nCreating ASRDataset...")
dataset = ASRDataset(
    manifest_path=manifest_path,
    feature_dir=feature_dir,
    tokenizer_path=tokenizer_path,
    stats_path=stats_path,
    clips_dir=clips_dir,
    max_duration=max_duration
)
print(f"Dataset length: {len(dataset)}")
print("Entries:")
for i, entry in enumerate(dataset.entries):
    print(f"  {i}: {entry}")

print("\nTesting __getitem__ for index 0...")
try:
    item = dataset[0]
    print("Success!")
    print(f"  audio_path: {item['audio_path']}")
    print(f"  features shape: {item['features'].shape}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
