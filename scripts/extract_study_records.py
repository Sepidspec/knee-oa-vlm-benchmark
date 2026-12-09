"""Write the analysis inputs embedded in the CPU notebook to a new directory."""
import argparse
import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import zipfile


REPOSITORY = Path(__file__).resolve().parents[1]
NOTEBOOK = REPOSITORY / "notebooks/Knee_OA_Five_Models.ipynb"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def read_study_records():
    """Read the checksummed data literal without executing notebook cells."""
    notebook = json.loads(NOTEBOOK.read_bytes())
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "knee-rq-03")
    literals = {}
    for statement in ast.parse("".join(cell["source"])).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            name = statement.targets[0]
            if isinstance(name, ast.Name) and name.id in {"DATA_SHA256", "EMBEDDED_DATA"}:
                literals[name.id] = ast.literal_eval(statement.value)
    payload = base64.b64decode(literals["EMBEDDED_DATA"], validate=True)
    if checksum(payload) != literals["DATA_SHA256"]:
        raise ValueError("The embedded data checksum did not match.")

    records = {}
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(payload)), mode="r:") as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith("study/"):
                continue
            name = member.name[len("study/"):]
            if not name or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or name in records:
                raise ValueError(f"Unexpected study record path: {name}")
            records[name] = archive.extractfile(member).read()
    return records


def restore_full_fields(records):
    """Restore original serialized fields needed by image and GPU replay checks."""
    records["audit/manifest.csv"] = (REPOSITORY / "audit/source_data/working_image_manifest.csv").read_bytes()
    with zipfile.ZipFile(REPOSITORY / "data/full_record_fields.zip") as archive:
        for name in archive.namelist():
            if name not in records:
                raise ValueError(f"Unexpected full-field record: {name}")
            records[name] = archive.read(name)
    original_hashes = json.loads(records["OUTPUT_CHECKSUMS.json"])
    for name, value in records.items():
        if name != "OUTPUT_CHECKSUMS.json" and checksum(value) != original_hashes.get(name):
            raise ValueError(f"Original record checksum did not match: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path, help="New folder that will directly contain audit/, predictions/ and protocol/.")
    parser.add_argument("--full-manifest", action="store_true", help="Restore full image paths, manifest columns and original prediction fields, and check all materialized files against the frozen hashes.")
    args = parser.parse_args()
    target = args.output_directory.expanduser().absolute()
    records = read_study_records()
    if args.full_manifest:
        restore_full_fields(records)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    try:
        for name, data in records.items():
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    except BaseException:
        shutil.rmtree(target)
        raise
    print(f"Extracted {len(records)} study files to {target}")


if __name__ == "__main__":
    main()
