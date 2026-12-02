"""Select a reproducible development-only conversion corpus; never open test ZIPs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from embryo.data import read_index, sha256_file, write_json
from embryo.sampling import build_windows


def plan(index, times, checkpoint, output):
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    rows, _ = read_index(index, times)
    windows, _ = build_windows(rows, config)
    groups = defaultdict(list)
    for sample in windows:
        groups[(sample["split"], sample["label"], sample["track_id"])].append(sample)
    result = []
    for split in ("train", "validation"):
        for label in (0, 1):
            tracks = sorted(k for k in groups if k[:2] == (split, label))
            count = min(len(tracks), 8 if split == "train" else 4)
            if not count:
                raise ValueError("Both classes required in each development partition")
            chosen = [tracks[int(i * len(tracks) / count)] for i in range(count)]
            for track in chosen:
                sequence = groups[track]
                for fraction in (.15, .75):
                    sample = sequence[int((len(sequence)-1)*fraction)]
                    frames = []
                    for idx in sample["indices"]:
                        row = rows[idx]
                        key = row["track_id"] + "/" + str(row["frame_index"])
                        name = hashlib.sha256(key.encode()).hexdigest()[:24] + ".png"
                        box = row["bbox"]
                        frames.append({
                            "path": "crops/" + name, "relative_time_s": row["relative_time_s"],
                            "frame_index": row["frame_index"], "image_entry": row["image_entry"],
                            "bbox": [math.floor(box[0]), math.floor(box[1]),
                                     math.ceil(box[2]), math.ceil(box[3])],
                        })
                    result.append({
                        "id": f"{split}-{label}-{len(result):03d}", "split": split,
                        "track_id": sample["track_id"], "experiment": sample["experiment"],
                        "label": label, "relative_time_s": sample["time_s"], "frames": frames,
                    })
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {
        "schema_version": 1, "source": "official training archive; development partitions only",
        "index_sha256": sha256_file(index), "times_sha256": sha256_file(times),
        "selection": "balanced track selection; 15% and 75% positions of eligible windows",
        "samples": result,
    })
    print(json.dumps({"samples": len(result), "output": str(out)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--times", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    plan(a.index, a.times, a.checkpoint, a.output)
