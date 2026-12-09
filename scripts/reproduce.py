"""Execute the full CPU notebook in a new results directory and check its exports."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/Knee_OA_Five_Models.ipynb"
REFERENCE = ROOT / "results"


def same_value(left, right):
    if left == right:
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-10)
    except ValueError:
        return False


def compare_csv(expected, actual, name):
    def rows(data):
        return list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    first, second = rows(expected), rows(actual)
    if len(first) != len(second):
        raise ValueError(f"{name}: row counts differ")
    for i, (a, b) in enumerate(zip(first, second), 1):
        if len(a) != len(b) or not all(same_value(x, y) for x, y in zip(a, b)):
            raise ValueError(f"{name}: mismatch on CSV row {i}")


def check_plot_structure(data, caption, name):
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError(
            "Checking nonidentical plots requires the optional pypdf package. "
            "Install it with: python -m pip install pypdf"
        ) from error

    def normalized(text):
        return "".join(char for char in text.casefold() if char.isalnum())

    try:
        document = PdfReader(io.BytesIO(data), strict=True)
        if document.is_encrypted or len(document.pages) != 1:
            raise ValueError("Expected one unencrypted page")
        page_text = document.pages[0].extract_text() or ""
        heading = f"Figure {caption['Number']} {caption['Title']}"
        if normalized(heading) not in normalized(page_text):
            raise ValueError("The audited figure number or title is missing")
    except Exception as error:
        raise ValueError(f"{name}: could not validate the plotted page: {error}") from error


def check_archive(archive, allow_plot_differences=False):
    reference = json.loads((REFERENCE / "Reproduction.json").read_text(encoding="utf-8"))
    expected = reference["member_sha256"]
    with (REFERENCE / "Captions.csv").open(newline="", encoding="utf-8") as stream:
        captions = {row["File"]: row for row in csv.DictReader(stream)}
    different_plots = []
    different_csvs = []
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected) | {"Reproduction.json"}:
            raise ValueError("Unexpected output archive contents")
        generated = json.loads(z.read("Reproduction.json"))
        for key in ("seed", "bootstrap_draws", "research_questions",
                    "cases_per_test_configuration", "test_groups",
                    "core_tables_csv", "core_figures_pdf", "tables_csv", "figures_pdf"):
            if generated.get(key) != reference[key]:
                raise ValueError(f"Different or absent study setting in generated receipt: {key}")
        new = generated["member_sha256"]
        if set(new) != set(expected):
            raise ValueError("Generated receipt lists different files")
        for name, reference_hash in expected.items():
            reference_bytes = (REFERENCE / name).read_bytes()
            if hashlib.sha256(reference_bytes).hexdigest() != reference_hash:
                raise ValueError(f"Local reference file differs from its stored checksum: {name}")
            data = z.read(name)
            actual_hash = hashlib.sha256(data).hexdigest()
            if actual_hash != new[name]:
                raise ValueError(f"Invalid generated receipt for {name}")
            if actual_hash == reference_hash:
                continue
            if name.endswith(".csv"):
                compare_csv(reference_bytes, data, name)
                different_csvs.append(name)
            elif name.endswith(".pdf"):
                different_plots.append(name)
                if allow_plot_differences:
                    check_plot_structure(data, captions[name], name)
            else:
                raise ValueError(f"Unexpected result file type: {name}")
    if different_plots and not allow_plot_differences:
        raise ValueError(
            "These PDFs have different bytes from the audited originals:\n  "
            + "\n  ".join(sorted(different_plots))
            + "\nFor numerical-table comparison across rendering stacks, rerun with "
              "--allow-plot-differences and inspect the named figures."
        )
    exact = len(expected) - len(different_csvs) - len(different_plots)
    print(f"27 numerical tables and caption index verified; {exact}/{len(expected)} exports byte-identical.")
    if different_csvs:
        print("CSVs agreeing after numeric comparison (rtol=1e-8, atol=1e-10):")
        print("\n".join(f"  {name}" for name in sorted(different_csvs)))
    if different_plots:
        print("These PDFs passed page/title checks. Their plotted values and appearance require inspection:")
        print("\n".join(f"  {name}" for name in sorted(different_plots)))
    else:
        print("All 25 PDF figures are byte-identical to the audited originals.")
    print(f"Results: {archive}")


def run_notebook(output, allow_plot_differences=False):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    os.environ["KNEE_OA_OUTPUT_DIR"] = str(output)
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(output)
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    scope = {"__name__": "__main__"}
    InteractiveShell.instance()
    for position, cell in enumerate(cells, start=1):
        if cell["cell_type"] != "code":
            continue
        label = cell.get("id", f"cell-{position}")
        print(f"Executing {label}", flush=True)
        source = "".join(cell["source"])
        with capture_output():
            exec(compile(source, f"{NOTEBOOK.name}:{label}", "exec"), scope)
    archive = Path(scope["archive_path"]).resolve()
    if archive.parent != output:
        raise RuntimeError(f"The notebook used an unexpected output directory: {archive.parent}")
    check_archive(archive, allow_plot_differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output-dir", type=Path, help="A new folder; existing folders are protected")
    group.add_argument("--verify-archive", type=Path, help="Check an already generated results ZIP")
    parser.add_argument("--allow-plot-differences", action="store_true",
                        help="Allow nonidentical PDFs from another rendering stack after page/title "
                             "checks. Requires pypdf for changed plots and manual visual verification.")
    args = parser.parse_args()
    if args.verify_archive:
        check_archive(args.verify_archive.resolve(), args.allow_plot_differences)
        return
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        folder = ROOT / "build"
        folder.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="replay-", dir=folder)).resolve()
    print(f"Working directory: {output}", flush=True)
    run_notebook(output, args.allow_plot_differences)


if __name__ == "__main__":
    main()
