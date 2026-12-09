"""Recompute EfficientNetV2-S predictions from the original PNGs on CPU."""
import argparse
import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image
import torch
import torchvision
from torchvision import models, transforms

EXPECTED = "a87c0eef1a55dfc8f60e8cdeb4f048cbb4490ed6fa4d07e2cd4d1f717e373b87"

def quadratic_kappa(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    cm = np.bincount(5 * y + pred, minlength=25).reshape(5,5)
    distances = np.subtract.outer(np.arange(5),np.arange(5))**2
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / cm.sum()
    denominator = np.sum(distances*expected)
    return float(1 - np.sum(distances*cm)/denominator) if denominator else None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--test-archive", type=Path, required=True)
    parser.add_argument("--development-archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision",choices=["fp32","fp16"],default="fp32")
    parser.add_argument("--case-sets",type=Path,help="Optional JSON mapping of cohort to case IDs for a targeted sensitivity check")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    weights = args.weights.read_bytes()
    assert hashlib.sha256(weights).hexdigest() == EXPECTED
    state = torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu")
    model = models.efficientnet_v2_s(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 5)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    transform = transforms.Compose([transforms.Resize((224,224),transforms.InterpolationMode.BICUBIC),
                                    transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    manifest = pd.read_csv(args.manifest).set_index("case_id", verify_integrity=True)
    with zipfile.ZipFile(args.test_archive) as z:
        frozen=json.loads(z.read('frozen_extension.json'))
        assert frozen['plan']['checkpoint_sha256']==EXPECTED
        test=pd.DataFrame(json.loads(line) for line in z.read('efficientnet_test_predictions.jsonl').splitlines())
        assert len(test)==1656 and test.checkpoint_sha256.eq(EXPECTED).all() and test.run_hash.eq(frozen['plan_hash']).all()
        pairs=pd.read_csv(io.BytesIO(z.read('paired_test_predictions.csv'))).set_index('case_id',verify_integrity=True)
        test=test.set_index('case_id',verify_integrity=True)
        np.testing.assert_array_equal(test.pred,pairs.loc[test.index,'pred_effnet'])
        test['y']=pairs.loc[test.index,'y']
    with zipfile.ZipFile(args.development_archive) as z:
        assert json.loads(z.read('final_model.json'))['sha256']==EXPECTED
        dev=pd.read_csv(io.BytesIO(z.read('efficientnet_development_predictions.csv'))).set_index('case_id',verify_integrity=True)
        assert len(dev)==414
    summary = {"checkpoint_sha256":EXPECTED,"checkpoint_bytes":len(weights),"python":platform.python_version(),
               "torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"pillow":PIL.__version__,
               "cpu_precision":"FP32" if args.precision=="fp32" else "FP16 autocast on FP32 checkpoint","original_precision":"CUDA FP16 autocast on FP32 checkpoint",
               "device":"CPU","batch":args.batch,"threads":args.threads,"cohorts":{}}
    with zipfile.ZipFile(args.images) as images, torch.inference_mode():
        entries=[n for n in images.namelist() if n.lower().endswith('.png')]
        paths={"/".join(n.split("/")[-3:]):n for n in entries}
        assert len(paths)==len(entries)
        for label,frame in [('test',test),('development',dev)]:
            if args.case_sets:
                case_sets=json.loads(args.case_sets.read_text())
                frame=frame.loc[case_sets[label]]
                summary["case_selection"]="Cases specified by the caller"
            start=time.monotonic()
            keys=frame.index.to_list()
            pixels=manifest.loc[keys]
            assert pixels.split.eq('val' if label=='development' else 'test').all()
            np.testing.assert_array_equal(pixels.y,frame.y)
            archived = frame[[f"score_{k}" for k in range(5)]].to_numpy(dtype=float)
            np.testing.assert_array_equal(archived.argmax(axis=1),frame.pred)
            outputs=[]
            for pos in range(0,len(keys),args.batch):
                batch_keys=keys[pos:pos+args.batch]
                batch=[]
                for cid in batch_keys:
                    row=pixels.loc[cid]
                    raw=images.read(paths[row.relative_path])
                    assert hashlib.sha256(raw).hexdigest()==row.byte_hash
                    with Image.open(io.BytesIO(raw)) as im:
                        batch.append(transform(im.convert('RGB')))
                with torch.autocast(device_type="cpu",dtype=torch.float16,enabled=args.precision=="fp16"):
                    outputs.append(model(torch.stack(batch).contiguous(memory_format=torch.channels_last)).float().numpy())
                if (pos//args.batch+1)%15 == 0:
                    print(f"{label} {pos+len(batch_keys)}/{len(keys)}",flush=True)
            out=np.concatenate(outputs)
            assert np.isfinite(out).all() and np.isfinite(archived).all()
            # FP32 re-evaluation on CPU and CUDA autocast can differ in scores.
            diff=np.abs(archived-out)
            predicted=out.argmax(axis=1)
            agree=predicted == frame.pred.to_numpy()
            log=pd.DataFrame({'case_id':keys,'y':frame.y.to_numpy(),'archived_grade':frame.pred.to_numpy(),
                              'cpu_grade':predicted,'max_abs_score_difference':diff.max(axis=1)})
            for g in range(5):
                log[f'archived_score_{g}']=archived[:,g]
                log[f'cpu_score_{g}']=out[:,g]
            log.to_csv(args.out/f'efficientnet_{label}_from_images.csv',index=False)
            summary["cohorts"][label]=dict(images=len(frame),grade_matches=int(agree.sum()),
                mismatching_case_ids=np.array(keys)[~agree].tolist(), checked_scores=int(diff.size),max_absolute_score_difference=float(diff.max()),
                mean_absolute_score_difference=float(diff.mean()),case_max_difference_p95=float(np.percentile(diff.max(axis=1),95)),
                original_correct=int(frame.pred.eq(frame.y).sum()),cpu_correct=int((predicted==frame.y).sum()),
                original_QWK=quadratic_kappa(frame.y, frame.pred),cpu_QWK=quadratic_kappa(frame.y, predicted),
                seconds=round(time.monotonic()-start,2))
            (args.out/'efficientnet_cpu_replay.json').write_text(json.dumps(summary,indent=2)+'\n')
            print(label,summary['cohorts'][label],flush=True)

if __name__=="__main__":
    main()
