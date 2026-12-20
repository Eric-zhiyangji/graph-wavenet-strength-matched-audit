"""Plan or execute a fresh A/M reproduction, independent of historical acceptance."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from .contracts import (GROUPS, PROFILE, ROOT, STAGES, canonical, identity, input_paths, require, verify_core,
                        workspace_path)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", *STAGES))
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="dedicated output root outside the checkout")
    parser.add_argument("--data-root", type=Path, help="external METR-LA directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cuda:[0-9]+", args.device):
        parser.error("formal stages use a CUDA device (cuda:N)")
    if args.stage != "plan" and args.data_root is None:
        parser.error("formal stages require --data-root")
    return args


def main(argv=None):
    args = parse(argv)
    work = workspace_path(args.workspace)
    core_sha = verify_core()
    group_dir = work / args.group
    if args.stage == "plan":
        print(json.dumps({"profile": PROFILE, "group": identity(args.group), "device": args.device,
                          "core_sha256": core_sha, "workspace": str(work),
                          "stages": [str(group_dir / stage) for stage in STAGES],
                          "epoch": 100, "batch_size": 64, "updates_per_arm": 37500,
                          "validation_origins": 3414}, indent=2))
        return
    data_root = canonical(args.data_root)
    require(not data_root.is_relative_to(work) and not work.is_relative_to(data_root),
            "keep immutable inputs separate from the output workspace")
    raw, road = input_paths(data_root, with_speed=args.stage != "graph")
    output = group_dir / args.stage
    require(workspace_path(group_dir) == group_dir, "invalid group directory")
    require(not output.exists() and not output.is_symlink(), "stage output must be new")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path[:0] = [str(ROOT / name) for name in ("fixed-support-training", "baseline-reconstruction",
                                                 "multi-seed", "refine-logs", "engineering-validation")]
    from .runner import execute
    execute(args, group_dir, output, raw, road, core_sha)


if __name__ == "__main__":
    main()
