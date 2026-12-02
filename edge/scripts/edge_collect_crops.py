"""Extract only explicitly indexed development crops from the original ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--request", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    request = json.loads(Path(a.request).read_text(encoding="utf-8"))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    with zipfile.ZipFile(a.archive) as z:
        for sample in request["samples"]:
            for row in sample["frames"]:
                name = row["path"]
                path = (out / name).resolve()
                if not path.is_relative_to(out.resolve()):
                    raise ValueError("Path outside output")
                if name not in done:
                    with Image.open(io.BytesIO(z.read(row["image_entry"]))) as im:
                        box = row["bbox"]
                        if not (0 <= box[0] < box[2] <= im.width and 0 <= box[1] < box[3] <= im.height):
                            raise ValueError("Invalid crop rectangle")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        im.convert("RGB").crop(box).save(path)
                    done[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                row["sha256"] = done[name]
    (out / "catalog.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(out / "crops.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "catalog.json", "catalog.json")
        for name in done:
            z.write(out / name, name)
    print(json.dumps({"samples": len(request["samples"]), "crops": len(done)}))


if __name__ == "__main__":
    main()
