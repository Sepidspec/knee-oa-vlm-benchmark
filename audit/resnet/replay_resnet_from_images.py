"""Re-evaluate both recovered ResNet-18s on original PNGs using a CPU. See --help."""
import argparse
import hashlib
import io
import json
import platform
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageFilter
import torch
import torchvision
from torchvision import models, transforms

def apply_variant(image, case_id, variant):
    if variant == "original":
        return image
    kind, parameter = variant.split("_")
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(float(parameter)))
    if kind == "noise":
        seed = int(hashlib.sha256(f"42:{case_id}:noise".encode()).hexdigest()[:8], 16)
        arr = np.asarray(image.convert("L"), dtype=float) / 255
        arr += np.random.default_rng(seed).normal(0, float(parameter), arr.shape)
        return Image.fromarray(np.rint(np.clip(arr, 0, 1) * 255).astype("uint8")).convert("RGB")
    if kind == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=int(parameter))
        with Image.open(io.BytesIO(buf.getvalue())) as jpeg:
            return jpeg.convert("RGB")
    raise ValueError(variant)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Kaggle PNG ZIP with train, val and test folders")
    parser.add_argument("--weights", type=Path, required=True, help="Knee_OA_Recovered_Checkpoints_Standard.zip")
    parser.add_argument("--study", type=Path, required=True, help="Extracted original study archive (audit/manifest.csv etc.)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    manifest = pd.read_csv(args.study / "audit/manifest.csv").set_index("case_id", verify_integrity=True)
    expected_hash = json.loads((args.study / "protocol/frozen_protocol.json").read_bytes())["files"]
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    checks = []
    diffs = []
    with zipfile.ZipFile(args.images) as images, zipfile.ZipFile(args.weights) as weights, torch.inference_mode():
        image_names = {"/".join(n.split("/")[-3:]): n for n in images.namelist() if n.endswith(".png")}
        for name in ["cnn_full","cnn_20"]:
            member = f"checkpoints/{name}.pt"
            state = weights.read(member)
            digest = hashlib.sha256(state).hexdigest()
            assert digest == expected_hash[member]
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, 5)
            model.load_state_dict(torch.load(io.BytesIO(state), map_location="cpu", weights_only=True), strict=True)
            model.eval()
            for pred_path in sorted((args.study / "predictions").glob(f"{name}__*__*.jsonl")):
                _, split, variant = pred_path.stem.split("__")
                rows = [json.loads(x) for x in pred_path.read_text().splitlines() if x]
                assert len(rows)==len({r['case_id'] for r in rows})
                delta, mismatch, pred_equal = [], [], 0
                for pos in range(0,len(rows), args.batch):
                    sub = rows[pos:pos+args.batch]
                    tensors = []
                    for row in sub:
                        case = manifest.loc[row["case_id"]]
                        assert case.y == row["y"] and case.group_id == row["group_id"]
                        img = images.read(image_names[case.relative_path])
                        assert hashlib.sha256(img).hexdigest() == case.byte_hash
                        with Image.open(io.BytesIO(img)) as im:
                            rgb = im.convert("RGB").resize((224,224), Image.Resampling.BICUBIC)
                        tensors.append(transform(apply_variant(rgb,row["case_id"],variant)))
                    values = model(torch.stack(tensors)).numpy()
                    ref = np.asarray([[row[f"score_{k}"] for k in range(5)] for row in sub])
                    assert np.isfinite(values).all() and np.isfinite(ref).all()
                    delta.extend(np.max(np.abs(values-ref),axis=1).tolist())
                    for row, value, reference in zip(sub, values, ref):
                        assert row['pred']==np.argmax(reference)
                        if np.argmax(value)==row['pred']:
                            pred_equal+=1
                        else:
                            mismatch.append(row["case_id"])
                            diffs.append({"configuration":name,"split":split,"variant":variant,"case_id":row["case_id"],
                                          "original_grade":row["pred"],"cpu_grade":int(np.argmax(value)),
                                          "max_abs_logit_difference":float(max(abs(value-reference)))})
                result = {"configuration":name, "split":split, "variant":variant, "images":len(rows),
                          "identical_grades":pred_equal, "max_abs_logit_difference":max(delta),
                          "median_case_max_abs_logit_difference":float(np.median(delta)), "weight_sha256":digest}
                checks.append(result)
                print(name,split,variant,pred_equal,len(rows),max(delta),flush=True)
    report = {"scope":"CPU image-to-logit reproduction with the original recovered weights",
              "python":platform.python_version(),"torch":torch.__version__,"torchvision":torchvision.__version__,
              "pillow":PIL.__version__,"batch":args.batch,"threads":args.threads,"results":checks,"grade_disagreements":diffs}
    (args.out/"ResNet_image_replay.json").write_text(json.dumps(report,indent=2)+"\n")
    pd.DataFrame(checks).to_csv(args.out/"ResNet_image_replay.csv",index=False)

if __name__=="__main__":
    main()
