"""Public independent-run contracts. Historical verification uses unchanged multi-seed/protocol.py."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "independent-am-v1"
STAGES = ("donor", "graph", "refit", "validation")
GROUPS = {"G1": (20261217, 20261218), "G2": (20261219, 20261220)}
ARTIFACTS = {
    "donor": ("run_config.json", "split_receipt.json", "donor_manifest.json", "donor_epoch_100.pth", "events.jsonl"),
    "graph": ("supports.npz", "graph_receipt.json"),
    "refit": ("pair_manifest.json", "acceptance.json", "run_config.json", "split_receipt.json",
              "A/refit_epoch_100.pth", "M/refit_epoch_100.pth"),
    "validation": ("validation_report.json", "origin_statistics.npz"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def canonical(path):
    candidate = path.expanduser().absolute()
    require(candidate == candidate.resolve(), "use a canonical path without symbolic links or parent traversal")
    return candidate


def checked_file(path, digest=None):
    path = canonical(path)
    require(path.is_file(), f"missing regular file: {path}")
    if digest is not None:
        require(sha(path) == digest, f"SHA-256 mismatch: {path}")
    return path


def workspace_path(path):
    work = canonical(path)
    require(not work.is_relative_to(ROOT) and not ROOT.is_relative_to(work),
            "use a dedicated workspace separate from the source tree")
    require(not work.exists() or work.is_dir(), "workspace must be a directory")
    return work


def input_paths(root, with_speed=True):
    folder = canonical(root)
    road = checked_file(folder / "sensor_graph" / "adj_mx.pkl")
    raw = checked_file(folder / "metr-la.h5") if with_speed else None
    return raw, road


def identity(group):
    d, r = GROUPS[group]
    return {"group_id": group, "donor_seed": d, "refit_seed": r}


def verify_core():
    lock = ROOT / "reproduction/CORE_SHA256.json"
    pins = read(checked_file(lock))
    for name, digest in pins.items():
        path = ROOT / name
        require(path.is_relative_to(ROOT), "invalid build input")
        checked_file(path, digest)
    return sha(lock)


def receipt_path(directory):
    return directory / "independent_stage_receipt.json"


def inherited(group_dir, stage, group, core_sha):
    directory = group_dir / stage
    receipt = read(checked_file(receipt_path(directory)))
    require({key: receipt.get(key) for key in ("profile", "status", "stage", "group", "core_sha256")}
            == {"profile": PROFILE, "status": "complete", "stage": stage, "group": identity(group),
                "core_sha256": core_sha}, "historical, stale or cross-group stage receipt")
    digests = receipt["artifact_sha256"]
    require(set(digests) == set(ARTIFACTS[stage]), "wrong stage manifest file list")
    for name in ARTIFACTS[stage]:
        checked_file(directory / name, digests[name])
    return directory


def seal(output, stage, group, core_sha):
    digests = {name: sha(checked_file(output / name)) for name in ARTIFACTS[stage]}
    write(receipt_path(output), {"profile": PROFILE, "status": "complete", "stage": stage,
          "group": identity(group), "core_sha256": core_sha, "artifact_sha256": digests})
