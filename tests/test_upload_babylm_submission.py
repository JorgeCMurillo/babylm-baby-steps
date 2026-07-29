from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "hf" / "upload_babylm_submission.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("upload_babylm_submission", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_submission_repo_is_private_by_default(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(
        sys,
        "argv",
        ["upload_babylm_submission.py", "--run-dir", "/tmp/run", "--repo-id", "user/model"],
    )

    args = module.parse_args()

    assert args.private is True
    assert args.track == "strict-small"


def test_submission_repo_can_be_explicitly_public(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upload_babylm_submission.py",
            "--run-dir",
            "/tmp/run",
            "--repo-id",
            "user/model",
            "--public",
        ],
    )

    assert module.parse_args().private is False


def test_strict_small_revisions_stop_at_100m():
    module = _load_script()

    revisions = module.revisions_for_track("strict-small")

    assert len(revisions) == 19
    assert revisions[:3] == ("chck_1M", "chck_2M", "chck_3M")
    assert revisions[-2:] == ("chck_90M", "chck_100M")


def test_strict_revisions_continue_to_1000m():
    module = _load_script()

    revisions = module.revisions_for_track("strict")

    assert len(revisions) == 28
    assert revisions[:19] == module.revisions_for_track("strict-small")
    assert revisions[-3:] == ("chck_800M", "chck_900M", "chck_1000M")


def test_strict_track_can_be_selected(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upload_babylm_submission.py",
            "--run-dir",
            "/tmp/run",
            "--repo-id",
            "user/model",
            "--track",
            "strict",
        ],
    )

    assert module.parse_args().track == "strict"


def test_complete_strict_run_validates_all_29_directories(tmp_path):
    module = _load_script()
    revisions = module.revisions_for_track("strict")
    directories = ("final", *revisions)
    for name in directories:
        checkpoint = tmp_path / name
        checkpoint.mkdir()
        for required_file in module.REQUIRED_CHECKPOINT_FILES:
            (checkpoint / required_file).write_text("{}", encoding="utf-8")
        (checkpoint / "model.safetensors").write_bytes(b"weights")

    checkpoints = module.validate_run(tmp_path, revisions)

    assert len(checkpoints) == 29
    assert checkpoints[0] == ("main", tmp_path / "final")
    assert checkpoints[-1] == ("chck_1000M", tmp_path / "chck_1000M")
