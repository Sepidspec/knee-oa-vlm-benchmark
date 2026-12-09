"""Verify the public knee-OA PNG files and, in the Mendeley ZIP, the bilateral grades.

Run with Python 3.9+ and NumPy, pandas and Pillow. Checking the Mendeley HDF5
records also requires h5py. Keep this script beside DATA_PROVENANCE.json and
working_image_manifest.csv. Pass the original KneeXrayData.zip from Mendeley
or the mirrored Kaggle ZIP, or the mounted directory containing train/, val/,
test/ and auto_test/. No network or GPU is used.

Example: python verify_public_archive.py /path/to/KneeXrayData.zip
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd

def verify_raw_dataset(path, working_manifest, verify_bilateral_grades=True):
    """Check all public PNGs against the working manifest in a local ZIP or dataset root."""
    from contextlib import ExitStack
    from PIL import Image
    from zipfile import ZipFile

    path = Path(path)
    crop_prefix = "KneeXrayData/ClsKLData/kneeKL224/"
    expected = working_manifest.set_index("relative_path", verify_integrity=True).sort_index()
    checks = {}
    with ExitStack() as stack:
        if path.is_file():
            archive = stack.enter_context(ZipFile(path))
            all_paths = archive.namelist()
            if len(all_paths) != len(set(all_paths)):
                raise ValueError("Duplicate archive member names")
            prefix = crop_prefix if any(p.startswith(crop_prefix) for p in all_paths) else ""
            pngs = {p[len(prefix):] for p in all_paths if p.startswith(prefix) and p.lower().endswith(".png")}
            read = lambda rel: archive.read(prefix + rel)
            if prefix:
                detection = sorted(p for p in all_paths if p.startswith("KneeXrayData/DetKneeData/H5/") and p.endswith(".h5"))
                detected = {(Path(p).parent.name.removesuffix("H5"), Path(p).stem) for p in detection}
                retained = {(r.split, Path(rel).stem[:-1]) for rel, r in expected.iterrows() if r.split != "auto_test"}
                assert len(detection) == len(detected) == 4130 and detected == retained
                assert hashlib.sha256(("\n".join(detection) + "\n").encode()).hexdigest() == verified_source_snapshot["publisher_sorted_h5_paths_sha256"]
                if verify_bilateral_grades:
                    import h5py
                    grade_rows = []
                    for member in detection:
                        entry = Path(member)
                        split = entry.parent.name.removesuffix("H5")
                        with h5py.File(io.BytesIO(archive.read(member))) as bilateral:
                            origin = bilateral.attrs["origin_im"].decode("ascii")
                            assert origin == entry.stem and len(bilateral["gt_boxes"]) == 2, member
                            pair = bilateral["gt_classes"].attrs
                            right, left = int(pair["i0"]), int(pair["i1"])
                        assert f"{split}/{right}/{origin}R.png" in expected.index, member
                        assert f"{split}/{left}/{origin}L.png" in expected.index, member
                        grade_rows.append((split, origin, right, left))
                    publisher_pairs = pd.DataFrame(grade_rows, columns=["split","prefix","right_kl","left_kl"]).sort_values(["split","prefix"])
                    checksum = hashlib.sha256(publisher_pairs.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
                    assert checksum == verified_source_snapshot["publisher_grades_crosswalk_sha256"]
                    checks.update(publisher_bilateral_origin_ids=len(grade_rows), publisher_side_grades=2*len(grade_rows), grade_crosswalk_sha256=checksum)
        elif path.is_dir():
            root = path / crop_prefix if (path / crop_prefix).is_dir() else path
            pngs = {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
            read = lambda rel: (root / rel).read_bytes()
        else:
            raise FileNotFoundError(path)
        if pngs != set(expected.index):
            raise ValueError(f"Image inventory differs: {len(pngs - set(expected.index))} extra, {len(set(expected.index) - pngs)} missing.")
        rows = []
        for record in expected.itertuples():
            raw_image = read(record.Index)
            byte_hash = hashlib.sha256(raw_image).hexdigest()
            with Image.open(io.BytesIO(raw_image)) as im:
                grey = im.convert("L")
                arr = np.asarray(grey)
                assert im.size == (record.width, record.height) and im.mode == record.source_mode, record.Index
                pixel_hash = hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()
                miniature = np.asarray(grey.resize((9, 8), Image.Resampling.LANCZOS))
                dhash = np.packbits(miniature[:, 1:] > miniature[:, :-1]).tobytes().hex()
            assert (byte_hash, pixel_hash, dhash) == (record.byte_hash, record.pixel_hash, record.dhash), record.Index
            rows.append((record.Index, byte_hash))
        canonical = pd.DataFrame(rows, columns=["relative_path", "byte_hash"]).to_csv(index=False, lineterminator="\n")
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        assert digest == verified_source_snapshot["canonical_sorted_path_sha256_csv_digest"]
    return {"images_checked": len(rows), "canonical_sha256": digest, **checks}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    verified_source_snapshot = json.loads((here / "DATA_PROVENANCE.json").read_text())
    manifest_data = (here / "working_image_manifest.csv").read_bytes()
    assert hashlib.sha256(manifest_data).hexdigest() == verified_source_snapshot["original_working_manifest_sha256"]
    manifest = pd.read_csv(io.BytesIO(manifest_data), dtype={"dhash":str})
    print(json.dumps(verify_raw_dataset(args.archive, manifest), indent=2))
