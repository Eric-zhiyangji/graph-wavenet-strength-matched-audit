"""Read-only lock and path checks for the registered METR-LA A/M groups."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK_NAME = "gwn-multiseed-v1"
G1 = ROOT / "fixed-support-training/validation-metrla-seed20261218/run"
REFERENCE = "donor-acceptance/backups/donor-metrla-seed20261217/split_receipt.json"
DONOR_CONFIG = "baseline-reconstruction/DONOR_PROTOCOL.json"
ARMS = ("A", "M")
SEEDS = {"G1": (20261217, 20261218), "G2": (20261219, 20261220), "G3": (20261221, 20261222)}
LOCKS = {
    "MULTI_SEED_EXECUTION_REGISTRATION.md": "b258853c30016615ded1274453e5808da10537d2bd64d7ac900ba95ff705d33f",
    "MULTI_SEED_ENGINEERING_CHECKLIST.md": "d446e75b9c7018944ae16cde57fbdd00635f31305a7e735fe62aad629254416c",
    "refine-logs/EXPERIMENT_PLAN.md": "567db7cb916d385b8ecaf3be5036f4ff4f9776ef003a7c128ed7199ad2ae7736",
    "engineering-validation/SPLIT_LOCK.json": "9fe65fdbaa730e23d612c1a3927a28ddf1f7eea203d9452a104019686c99cd96",
    DONOR_CONFIG: "a5f9a95fcf907723c683b9360c1523f3e45c4a914e4272392cc3ec8ed90c6f1e",
    REFERENCE: "404ca9eab9f2daf4370a5a15dd30339be8c1f0fde909361096e480a2c1dbcb9b",
    "baseline-reconstruction/train_donor.py": "3b1c0b052dffbde377abc11ccd495de977a9a2538e7f96a23442cd994b5e7c4d",
    "fixed-support-training/train_refit.py": "7f5bf7c5ab17e1f96abbe6359fffc0fde59725f500d7b6c933e2e5e06b651c5d",
    "fixed-support-training/validate_refit.py": "867ac959c48d3f665441d19f43d8b5c883fbd64b300e0d29d697e4bb8352cc38",
    "fixed-support-training/formal-metrla-seed20261218/audit_completed_refit.py": "799659f918ff54bc4eeaf1ed93934c3ab1c5673c10e48476f1f465eac0973210",
    "scientific-pilot/pilot_statistics.py": "5a3bf4b2fa561fda2209a0684b6fd4b9da1baf406d59dfb8693dfd5fcfed23ec",
    "engineering-validation/split_protocol.py": "1ea54f62162a9e31d854e907fa840ae816153c60538b46cced827fd326b1c4d3",
    "engineering-validation/support_adapter.py": "fb1879d5d480bc61b97e39bd7ff513ad9fc7f94f4d9da6ae5b01f5fb493d0f85",
    "refine-logs/preflight_strength_audit.py": "a841036767a409451fccf5b496a98734258af28c342199287bbbb09436971dc7",
    "model.py": "3c778b07b16e38710b55961bd9b124427680da26605a3452ece286c27d0080b7",
    "util.py": "2bea6e76d8e9dbe5aae3cdc2ea27932c8806531317939262de67e7042824a4d5",
    str((G1 / "validation_report.json").relative_to(ROOT)): "0c67d01ce5c64816b2e3d581464767eccf5e85ede71ab3ea38772ac5dc3183c1",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def attest(path, digest):
    require(isinstance(digest, str) and len(digest) == 64 and path.is_file() and sha(path) == digest,
            f"SHA-256 mismatch: {path}")
    return path


def verify_locks():
    for name, digest in LOCKS.items():
        attest(ROOT / name, digest)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def canonical(path):
    absolute = path.absolute()
    require(absolute == path.resolve(), f"path is noncanonical or uses a symlink: {path}")
    return absolute


def work_root(path):
    path = canonical(path)
    require(path.name == WORK_NAME, f"work root must end in {WORK_NAME}")
    require(not path.is_relative_to(ROOT) or path.parent == Path(__file__).resolve().parent,
            "work root would occupy an existing research area")
    return path


@dataclass(frozen=True)
class Group:
    group_id: str
    donor_seed: int
    refit_seed: int

    def __post_init__(self):
        require(SEEDS.get(self.group_id) == (self.donor_seed, self.refit_seed), "group and seed mismatch")

    def receipt(self):
        return asdict(self)

    @property
    def refit_config(self):
        config = self.donor_config
        config.update(seed=self.refit_seed, protocol="gwn-metrla-target-disjoint-am-fixed-refit-v1",
                      checkpoint={"formal_selection": "refit_epoch_100.pth", "restart": "latest.resume.pt per epoch"})
        config["model"]["addaptadj"] = False
        config["graph"]["adaptive_init"] = "archived_fixed_pair"
        del config["graph"]["adaptive_embedding_dim"]
        config["metrics"]["validation_scope"] = "held out during refit"
        return config

    @property
    def donor_config(self):
        return read(ROOT / DONOR_CONFIG) | {"seed": self.donor_seed}


def bound(path, expected):
    require(canonical(path) == expected, f"path belongs to another group or stage: {path}; expected {expected}")
    return expected


def fresh(path, expected):
    bound(path, expected)
    require(not path.exists() and not path.is_symlink(), f"output already exists: {path}")
    return expected
