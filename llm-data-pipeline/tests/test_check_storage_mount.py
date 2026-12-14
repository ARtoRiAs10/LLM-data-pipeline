import os
import subprocess
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(PROJ, "scripts", "check_storage_mount.py")


def _run(root):
    return subprocess.run(  # noqa: S603 - fixed argv, test-only
        [sys.executable, SCRIPT, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_healthy_dir_passes(tmp_path):
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK - safe" in proc.stdout
    assert list(tmp_path.iterdir()) == []  # probe files cleaned up


def test_missing_dir_fails(tmp_path):
    proc = _run(tmp_path / "does-not-exist")
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout


def test_file_as_root_fails(tmp_path):
    f = tmp_path / "a-file"
    f.write_text("x")
    proc = _run(f)
    assert proc.returncode == 1
