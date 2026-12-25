"""The synthetic-data command-line scripts must at least start.

A scenario passed a field that ScenarioConfig did not define, so importing
synthetic_data/src raised TypeError and four of the scripts crashed on launch.
"""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("script", [
    "extract_parameters.py",
    "generate_comprehensive.py",
    "generate_synthetic.py",
    "validate_pipeline.py",
    "visualize_real_data.py",
])
def test_script_help_runs(repo_root, script):
    path = repo_root / "synthetic_data" / "scripts" / script
    result = subprocess.run(
        [sys.executable, str(path), "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
