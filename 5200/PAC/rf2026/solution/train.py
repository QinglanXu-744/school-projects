"""One-command reproduction of the complete comparison and final submission.

Place this solution directory beside analysis_data.csv and scoring_data.csv.
Install requirements.txt into a Python 3.12 environment before running.
"""
from runtime import bootstrap
bootstrap()

import subprocess
import sys
from pathlib import Path
from common import ROOT


def command(*arguments):
    print("Running", *arguments, flush=True)
    subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)


def main():
    command("common.py")
    command("baseline_models.py")
    # Importing gives custom joblib classes a stable module name.
    command("-c", "import structure_models; structure_models.main()")
    command("lightgbm_models.py")
    command("catboost_models.py", "--models", "cat_raw_d6", "cat_tweedie_d5")
    command("finalize.py")
    command("predict.py", "--output", str(ROOT / "results" / "reloaded_submission.csv"))
    command("prepare_four_submissions.py")
    command("package_project.py")


if __name__ == "__main__":
    main()
