"""Verify repository integrity and the structure of the published study results."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = ROOT / "SHA256SUMS"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files():
    seen = set()
    for row, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Malformed SHA256SUMS entry on line {row}")
        path = PurePosixPath(name)
        if (not name or name != path.as_posix() or "\\" in name
                or path.is_absolute() or ".." in path.parts or path in seen):
            raise ValueError(f"Invalid manifest entry on line {row}: {name}")
        seen.add(path)
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    required = {PurePosixPath(s) for s in (
        "README.md", "LICENSE", "requirements.txt", "scripts/verify_release.py",
        "scripts/reproduce.py", "notebooks/Knee_OA_Five_Models.ipynb",
        "results/Reproduction.json", "results/Captions.csv",
    )}
    receipt = json.loads((RESULTS / "Reproduction.json").read_text(encoding="utf-8"))
    required.update(PurePosixPath("results") / name for name in receipt["member_sha256"])
    if missing := required - seen:
        raise ValueError("Missing required manifest entries: " + ", ".join(sorted(map(str, missing))))
    return len(seen)


def verify_result_set():
    receipt = json.loads((RESULTS / "Reproduction.json").read_text(encoding="utf-8"))
    index = RESULTS / "Captions.csv"
    with index.open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream))
    paths = {row["File"] for row in entries}
    listed = set(receipt["member_sha256"])
    if listed != paths | {"Captions.csv"}:
        raise ValueError("The caption index and result receipt disagree")
    for filename, expected in receipt["member_sha256"].items():
        if sha256(RESULTS / filename) != expected:
            raise ValueError(f"Result checksum mismatch: {filename}")
    for kind, total in (("table", 27), ("figure", 25)):
        selected = [row for row in entries if row["Type"] == kind]
        if len(selected) != total:
            raise ValueError(f"Unexpected {kind} count: {len(selected)}")
        for rq in range(1, 8):
            numbers = {row["Number"] for row in selected if row["Number"].startswith(f"{rq}.")}
            if numbers != {f"{rq}.1", f"{rq}.2", f"{rq}.3"}:
                raise ValueError(f"Incomplete {kind} set for RQ{rq}")
    with (RESULTS / "tables/Table_1.1.csv").open(encoding="utf-8", newline="") as stream:
        primary = {row["Configuration"]: row for row in csv.DictReader(stream)}
    for condition, correct, kappa in (("ResNet full", 1028, 0.7422), ("Qwen P0", 447, 0.0)):
        row = primary[condition]
        if (int(row["Valid"]), round(1656 * float(row["Accuracy"])), round(float(row["QWK"]), 4)) != (1656, correct, kappa):
            raise ValueError(f"Unexpected recorded primary estimate for {condition}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    count = verify_files()
    verify_result_set()
    print(f"{count} files verified. All 27 tables, 25 figures and both primary estimates passed.")
