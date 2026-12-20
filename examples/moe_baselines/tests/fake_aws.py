#!/usr/bin/env python3
"""Fake `aws` CLI for test_ckpt_offload.py: S3 = local directory $FAKE_S3_ROOT/<bucket>/<key>.

Supports exactly what tools/ckpt_offload.py calls:
  aws s3 cp --recursive --only-show-errors <local_dir> s3://<bucket>/<prefix>/
  aws s3api list-objects-v2 --bucket <b> --prefix <p> --output json
FAKE_AWS_MODE (comma-separated) injects faults:
  fail_cp   : cp exits 1 without copying          fail_list : list exits 255
  short     : cp copies, then truncates one file   drop      : cp skips one file (exit 0)
  hang      : sleep 30 before doing anything (timeout test)
Every call is appended to $FAKE_S3_ROOT/calls.log.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["FAKE_S3_ROOT"])
MODE = set(filter(None, os.environ.get("FAKE_AWS_MODE", "").split(",")))


def s3path(uri):
    assert uri.startswith("s3://"), uri
    return ROOT / uri[len("s3://"):]


def main(argv):
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "calls.log", "a") as f:
        f.write(" ".join(argv) + "\n")
    if "hang" in MODE:
        time.sleep(30)
    if argv[:2] == ["s3", "cp"]:
        if "fail_cp" in MODE:
            print("upload failed: fake", file=sys.stderr)
            return 1
        args = [a for a in argv[2:] if not a.startswith("--")]
        assert "--recursive" in argv, argv
        src, dst = Path(args[0]), s3path(args[1])
        files = sorted(p for p in src.rglob("*") if p.is_file())
        for i, p in enumerate(files):
            if "drop" in MODE and i == 0:
                continue
            out = dst / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)
            if "short" in MODE and i == 0:
                with open(out, "r+b") as f:
                    f.truncate(max(0, out.stat().st_size - 1))
        return 0
    if argv[:2] == ["s3api", "list-objects-v2"]:
        if "fail_list" in MODE:
            print("An error occurred (AccessDenied)", file=sys.stderr)
            return 255
        bucket = argv[argv.index("--bucket") + 1]
        prefix = argv[argv.index("--prefix") + 1]
        base = ROOT / bucket
        contents = [
            {"Key": str(p.relative_to(base)), "Size": p.stat().st_size}
            for p in sorted(base.rglob("*")) if p.is_file() and str(p.relative_to(base)).startswith(prefix)
        ] if base.is_dir() else []
        if contents:   # like aws cli v1: no "Contents" key when the prefix is empty
            print(json.dumps({"Contents": contents}))
        return 0
    print(f"fake aws: unsupported {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
