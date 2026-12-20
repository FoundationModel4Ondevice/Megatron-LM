"""tools/ckpt_offload.py against a fake aws CLI (tests/fake_aws.py; S3 = a local directory)."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import ckpt_offload  # noqa: E402

S3 = "s3://bkt/AI-LMM/moe-baselines/_test/checkpoints/run"


@pytest.fixture
def env(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "aws").write_text(f'#!/bin/sh\nexec {sys.executable} {HERE / "fake_aws.py"} "$@"\n')
    (bindir / "aws").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_S3_ROOT", str(tmp_path / "s3"))
    monkeypatch.delenv("FAKE_AWS_MODE", raising=False)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    return run


def make(ck, iters, tracker):
    for i in iters:
        d = ck / f"iter_{i:07d}"
        (d / "tokenizer").mkdir(parents=True)      # nested dir, like the real torch_dist layout
        (d / "__0_0.distcp").write_bytes(b"x" * (100 + i % 7))
        (d / "common.pt").write_bytes(b"c" * 10)
        (d / "tokenizer" / "tok.json").write_text("{}")
    if tracker is not None:
        (ck / "latest_checkpointed_iteration.txt").write_text(str(tracker))


def local(ck):
    return sorted(d.name for d in ck.iterdir() if d.is_dir())


def remote(tmp_path, i):
    d = tmp_path / "s3" / "bkt" / "AI-LMM/moe-baselines/_test/checkpoints/run" / f"iter_{i:07d}"
    return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) if d.is_dir() else []


def calls(tmp_path):
    p = tmp_path / "s3" / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def run(ck, *extra):
    return ckpt_offload.main([str(ck), S3, *extra])


def test_offload_all_then_keep_latest2(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000 * k for k in range(1, 7)], 12000)
    assert run(ck) == 0
    assert local(ck) == ["iter_0010000", "iter_0012000"]
    for i in range(2000, 12001, 2000):     # every completed iter is on S3, the latest two included
        assert remote(tmp_path, i) == ["__0_0.distcp", "common.pt", "tokenizer/tok.json"]
        m = json.loads((env / "s3_offload" / f"iter_{i:07d}.json").read_text())
        assert m["s3"] == f"{S3}/iter_{i:07d}/" and m["nfiles"] == 3
    n = len(calls(tmp_path))
    assert run(ck) == 0                     # second pass: nothing to upload, nothing to delete
    assert not any(" cp " in c for c in calls(tmp_path)[n:])
    assert local(ck) == ["iter_0010000", "iter_0012000"]


def test_lory_warmup_final_iter_stays_local(env, tmp_path):
    """runs/lory.sbatch: the warmup stops at 2384 (save 2000, exit save 2384); the upcycle reads iter_0002384 from
    local disk afterwards. Offloading (every pass, also repeated) must never remove it or the tracker."""
    ck = env / "checkpoints"
    make(ck, [2000, 2384], 2384)
    for _ in range(3):
        assert run(ck) == 0
    assert local(ck) == ["iter_0002000", "iter_0002384"]
    assert (ck / "latest_checkpointed_iteration.txt").read_text() == "2384"
    assert remote(tmp_path, 2384) == ["__0_0.distcp", "common.pt", "tokenizer/tok.json"]


def test_in_progress_save_untouched(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000, 8000], 6000)            # 8000 is still being written (tracker 6000)
    run(ck)
    assert local(ck) == ["iter_0004000", "iter_0006000", "iter_0008000"]
    assert remote(tmp_path, 8000) == []
    assert not (env / "s3_offload" / "iter_0008000.json").exists()


def test_tracker_iter_kept_even_if_rolled_back(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000, 8000], 4000)
    run(ck, "--keep-latest", "1")
    assert local(ck) == ["iter_0004000", "iter_0006000", "iter_0008000"]


@pytest.mark.parametrize("tracker", [None, "release", ""])
def test_missing_or_bad_tracker_does_nothing(env, tmp_path, tracker):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], None)
    if tracker is not None:
        (ck / "latest_checkpointed_iteration.txt").write_text(tracker)
    assert run(ck) == 0
    assert len(local(ck)) == 3 and calls(tmp_path) == []


def test_missing_dir_ok(env):
    assert run(env / "nope") == 0


@pytest.mark.parametrize("mode", ["fail_cp", "short", "drop", "fail_list"])
def test_upload_or_verify_failure_never_deletes(env, tmp_path, monkeypatch, mode):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000, 8000], 8000)
    monkeypatch.setenv("FAKE_AWS_MODE", mode)
    assert run(ck) == 1
    assert len(local(ck)) == 4
    assert not list((env / "s3_offload").glob("iter_*.json")) if (env / "s3_offload").exists() else True
    monkeypatch.setenv("FAKE_AWS_MODE", "")          # the next pass recovers
    assert run(ck) == 0
    assert local(ck) == ["iter_0006000", "iter_0008000"]


def test_stale_remote_objects_are_not_trusted(env, tmp_path):
    """Same RUN_NAME re-run: S3 already has same-name, same-size objects. With no local marker we must re-upload."""
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    stale = tmp_path / "s3" / "bkt" / "AI-LMM/moe-baselines/_test/checkpoints/run" / "iter_0002000"
    for f in ["__0_0.distcp", "common.pt", "tokenizer/tok.json"]:
        p = stale / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"O" * (ck / "iter_0002000" / f).stat().st_size)
    run(ck)
    assert any(" cp " in c and "iter_0002000" in c for c in calls(tmp_path))
    assert (stale / "common.pt").read_bytes() == b"c" * 10    # overwritten by the real upload
    assert local(ck) == ["iter_0004000", "iter_0006000"]


def test_extra_remote_key_is_a_mismatch(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    extra = tmp_path / "s3" / "bkt" / "AI-LMM/moe-baselines/_test/checkpoints/run" / "iter_0002000" / "old_only.distcp"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"z")
    assert run(ck) == 1
    assert "iter_0002000" in local(ck)


def test_resaved_dir_after_marker_is_reuploaded(env, tmp_path):
    """A marker from an earlier run must not let a newer local save of the same iter be deleted unverified."""
    ck = env / "checkpoints"
    make(ck, [2000, 4000], 4000)
    run(ck)                                    # both marked, both kept (latest 2)
    p = ck / "iter_0002000" / "common.pt"
    time.sleep(0.01)
    p.write_bytes(b"N" * 11)                   # re-saved content (new mtime and size)
    make(ck, [6000], 6000)
    n = len(calls(tmp_path))
    assert run(ck) == 0
    assert any(" cp " in c and "iter_0002000" in c for c in calls(tmp_path)[n:])
    assert local(ck) == ["iter_0004000", "iter_0006000"]
    r = tmp_path / "s3" / "bkt" / "AI-LMM/moe-baselines/_test/checkpoints/run" / "iter_0002000" / "common.pt"
    assert r.read_bytes() == b"N" * 11


def test_s3_deleted_after_marker_blocks_local_delete(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000], 4000)
    run(ck)
    r = tmp_path / "s3" / "bkt" / "AI-LMM/moe-baselines/_test/checkpoints/run" / "iter_0002000" / "common.pt"
    r.unlink()                                 # someone removed an object after we marked it
    make(ck, [6000], 6000)
    run(ck)
    # re-verification before delete fails -> re-upload -> verified -> deleted; never deleted on the stale marker alone
    assert r.exists()
    assert local(ck) == ["iter_0004000", "iter_0006000"]


def test_interrupted_delete_is_finished(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    run(ck)
    d = ck / "iter_0000500.offload-deleting"
    d.mkdir()
    (d / "partial").write_text("x")
    run(ck)
    assert local(ck) == ["iter_0004000", "iter_0006000"]


def test_other_names_ignored(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    (ck / "iter_0001000.tmp").mkdir()
    (ck / "other").mkdir()
    run(ck)
    assert local(ck) == ["iter_0001000.tmp", "iter_0004000", "iter_0006000", "other"]


def test_dry_run_changes_nothing(env, tmp_path):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    assert run(ck, "--dry-run") == 0
    assert len(local(ck)) == 3 and calls(tmp_path) == []


def test_aws_timeout_never_deletes(env, tmp_path, monkeypatch):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    monkeypatch.setenv("FAKE_AWS_MODE", "hang")
    t = time.time()
    assert run(ck, "--upload-timeout", "1", "--list-timeout", "1") == 1
    assert time.time() - t < 20
    assert len(local(ck)) == 3


def test_aws_missing_never_deletes(env, tmp_path, monkeypatch):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    monkeypatch.setenv("PATH", "/nonexistent")
    assert run(ck) == 1
    assert len(local(ck)) == 3


def test_rejects_non_s3_prefix(env):
    with pytest.raises(SystemExit):
        ckpt_offload.main([str(env / "checkpoints"), "/tmp/x"])


def test_max_seconds_bounds_the_whole_pass(env, tmp_path, monkeypatch):
    """Final-pass deadline: aws calls get at most the remaining time, and no new iter starts after it."""
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    monkeypatch.setenv("FAKE_AWS_MODE", "hang")
    t = time.time()
    assert run(ck, "--max-seconds", "2") == 1          # upload/list timeouts stay at their large defaults
    assert time.time() - t < 10
    assert len(local(ck)) == 3


def test_status_after_consecutive_failures_and_cleared_on_success(env, tmp_path, monkeypatch, capsys):
    ck = env / "checkpoints"
    make(ck, [2000, 4000, 6000], 6000)
    status = env / "s3_offload" / "STATUS"
    monkeypatch.setenv("FAKE_AWS_MODE", "fail_cp")
    for n in (1, 2, 3, 4):
        assert run(ck) == 1
        out = capsys.readouterr().out
        assert "[OFFLOAD-FAILING]" in out and f"{n} consecutive" in out
        assert status.exists() == (n >= 3)
    assert "4 consecutive" in status.read_text() and "iter_0002000" in status.read_text()
    monkeypatch.setenv("FAKE_AWS_MODE", "")
    assert run(ck) == 0
    assert not status.exists() and "[OFFLOAD-FAILING]" not in capsys.readouterr().out
    monkeypatch.setenv("FAKE_AWS_MODE", "fail_cp")
    make(ck, [8000], 8000)
    run(ck)
    assert "1 consecutive" in capsys.readouterr().out        # the counter restarted
