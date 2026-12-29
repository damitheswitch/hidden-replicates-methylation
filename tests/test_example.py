import os
import subprocess
import sys
from pathlib import Path


def test_end_to_end_example(tmp_path):
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, str(root / "examples" / "end_to_end.py"), str(tmp_path)], cwd=root, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(root)})
    assert run.returncode == 0, run.stderr
    assert "all 15 known pairs" in run.stdout
    assert len(list(tmp_path.glob("*.csv"))) == 4
