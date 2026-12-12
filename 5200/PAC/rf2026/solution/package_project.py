"""Build the English-language project archive without runtime dependencies."""
import json
from pathlib import Path
import zipfile

from common import DATA, ROOT, sha256


def main():
    destination = DATA / "competition_solution.zip"
    temporary = DATA / "competition_solution.zip.tmp"
    root_files = ["README.md", "data_description.md", "analysis_data.csv", "scoring_data.csv",
                  "submission_file_1.csv", "submission_final.csv"]
    files = [DATA / name for name in root_files]
    required = files + [ROOT / name for name in ["modeling_report.md", "train.py", "predict.py", "requirements.txt",
                                                "results/model_comparison.csv", "results/final_selection.json",
                                                "results/validation_summary.png"]]
    assert all(path.is_file() for path in required), "A required handoff file is missing."
    excluded_directories = {".venv", "__pycache__", ".matplotlib"}
    files += [
        path for path in ROOT.rglob("*")
        if path.is_file()
        and not any(part in excluded_directories for part in path.relative_to(ROOT).parts)
        and path.suffix not in {".log", ".pyc"}
        and path.name != "reloaded_submission.csv"
        and "cat_log_d5" not in path.parts
    ]
    # Include daily candidate sets in the complete course handoff.
    # Individual prediction CSVs must still be uploaded separately to Kaggle.
    for folder in sorted(DATA.glob("submissions_*")):
        if folder.is_dir():
            files += [path for path in folder.rglob("*") if path.is_file()
                      and path.suffix in {".csv", ".json", ".txt"}]
    assert len({path.resolve() for path in files}) == len(files)
    selection = json.loads((ROOT / "results/final_selection.json").read_text())
    inventory = [{"path": path.relative_to(DATA).as_posix(), "size_bytes": path.stat().st_size,
                  "sha256": sha256(path)} for path in sorted(files)]
    manifest = {
        "package": destination.name,
        "kaggle_upload": "submission_final.csv",
        "sample_submission": "submission_file_1.csv",
        "start_here": "README.md",
        "modeling_report": "solution/modeling_report.md",
        "data_dictionary": "data_description.md",
        "pooled_oof_rmse_usd": selection["oof_rmse"],
        "membership_metadata_note": "The supplied dictionary lists None; both source CSV files contain Basic. Original labels are preserved without assuming equivalence.",
        "payload_file_count": len(inventory),
        "archive_entry_count": len(inventory) + 1,
        "files": inventory,
    }
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            relative = path.relative_to(DATA).as_posix()
            assert relative.isascii(), f"Non-English project filename: {relative}"
            archive.write(path, relative)
        archive.writestr("package_manifest.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert archive.read("submission_final.csv") == (DATA / "submission_final.csv").read_bytes()
        assert all(name in archive.namelist() for name in root_files)
        assert "solution/modeling_report.md" in archive.namelist()
        assert json.loads(archive.read("package_manifest.json"))["archive_entry_count"] == len(archive.namelist())
        count = len(archive.namelist())
    temporary.replace(destination)
    print(json.dumps({"archive": destination.name, "files": count,
                      "megabytes": round(destination.stat().st_size / 1024 ** 2, 2),
                      "integrity_check": "passed"}), flush=True)


if __name__ == "__main__":
    main()
