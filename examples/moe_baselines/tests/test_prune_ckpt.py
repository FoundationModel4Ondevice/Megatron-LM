import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prune_ckpt  # noqa: E402


def make(tmp_path, iters, tracker):
    for i in iters:
        d = tmp_path / f"iter_{i:07d}"
        d.mkdir()
        (d / "x").write_text("1")
    if tracker is not None:
        (tmp_path / "latest_checkpointed_iteration.txt").write_text(str(tracker))
    return tmp_path


def names(p):
    return sorted(d.name for d in p.iterdir() if d.is_dir())


def test_keep_latest2_and_multiples(tmp_path):
    iters = [2000 * k for k in range(1, 13)]            # 2000..24000
    make(tmp_path, iters, 24000)
    prune_ckpt.main([str(tmp_path)])
    assert names(tmp_path) == ["iter_0010000", "iter_0020000", "iter_0022000", "iter_0024000"]


def test_in_progress_save_untouched(tmp_path):
    make(tmp_path, [2000, 4000, 6000, 8000], 6000)       # 8000 저장 중(트래커 6000)
    (tmp_path / "iter_0008000" / "partial").write_text("w")
    prune_ckpt.main([str(tmp_path)])
    assert names(tmp_path) == ["iter_0004000", "iter_0006000", "iter_0008000"]   # 2000 만 삭제
    assert (tmp_path / "iter_0008000" / "partial").exists()


def test_tracker_iter_never_deleted_even_if_not_newest_dir_name(tmp_path):
    make(tmp_path, [2000, 4000, 6000, 8000], 4000)       # 롤백된 트래커
    prune_ckpt.main([str(tmp_path), "--keep-latest", "1"])
    assert names(tmp_path) == ["iter_0004000", "iter_0006000", "iter_0008000"]


def test_missing_or_bad_tracker_deletes_nothing(tmp_path):
    make(tmp_path, [2000, 4000, 6000, 8000], None)
    prune_ckpt.main([str(tmp_path)])
    assert len(names(tmp_path)) == 4
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("release")
    prune_ckpt.main([str(tmp_path)])
    assert len(names(tmp_path)) == 4


def test_ignores_other_names_and_dry_run(tmp_path):
    make(tmp_path, [2000, 4000, 6000, 8000], 8000)
    (tmp_path / "iter_0001000.tmp").mkdir()
    (tmp_path / "other").mkdir()
    prune_ckpt.main([str(tmp_path), "--dry-run"])
    assert len(names(tmp_path)) == 6
    prune_ckpt.main([str(tmp_path)])
    assert names(tmp_path) == ["iter_0001000.tmp", "iter_0006000", "iter_0008000", "other"]


def test_missing_dir_ok(tmp_path):
    assert prune_ckpt.main([str(tmp_path / "nope")]) == 0
