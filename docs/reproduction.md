# Reproduce the completed work

## Historical workflows

The source paths for the original G1 donor, panel construction, fixed refit and validation are `baseline-reconstruction/train_donor.py`, `scientific-pilot/prepare.py`, `fixed-support-training/train_refit.py` and `fixed-support-training/validate_refit.py`. The original G2 formal entry is `multi-seed/run_groups.py`. Its history uses the old donor/graph producer and final refit/validation consumer. Their registered checks are unchanged. A subset of archived audit and test sources remains for inspection and requires private prerequisites. `multi-seed/summarize.py` is the registered three-pair analysis source and requires G3 and the withheld per-sensor archives. There is no two-pair pooled output.

The historical 17 SHA-256 locks are published in [HISTORICAL_SHA256_LOCKS.json](HISTORICAL_SHA256_LOCKS.json). Fourteen originals are in this candidate. Three private originals are intentionally absent, including the G1 completion auditor with an instance identifier. The G1 complete donor split and validation receipts are also absent, so their public excerpts cannot satisfy the historical checks. The original auditor import and SHA checks will still fail in the absence of the original bytes. To perform a historical replay, use a separate authorized tree with those originals in place and their exact private prerequisites.

## Independent run

Use a dedicated output root and an external data folder under your control. Verify the SHA-256 list and supply the verified inputs described in [data.md](data.md). The `plan` subcommand validates path shape, profile and code pins without opening data or importing the model runtime. The four formal phases use the same registered seeds, data boundaries and algorithms through a new provenance profile. They require an appropriate CUDA installation and user authorization to run.

After installation, set `DATA_ROOT` to the directory containing the original supplied files. Run one group in a fresh workspace. All stages create outputs only under that workspace, and refuse an occupied stage directory. Outputs include weights and data-derived arrays and should be kept private.

```bash
WORK="$(mktemp -d)"
GROUP=G1
python -B -m reproduction.cli plan       --group "$GROUP" --workspace "$WORK"
python -B -m reproduction.cli donor      --group "$GROUP" --workspace "$WORK" --data-root "$DATA_ROOT"
python -B -m reproduction.cli graph      --group "$GROUP" --workspace "$WORK" --data-root "$DATA_ROOT"
python -B -m reproduction.cli refit      --group "$GROUP" --workspace "$WORK" --data-root "$DATA_ROOT"
python -B -m reproduction.cli validation --group "$GROUP" --workspace "$WORK" --data-root "$DATA_ROOT"
```

To plan G2 or authorize its independent run, use `GROUP=G2` in a fresh workspace. The default device is `cuda:0`, with an explicit CUDA index selectable via `--device`. Stage receipts bind the profile, group and seeds, core hashes and preceding-stage files. The graph stage verifies the road input and operates on the donor parameters, without opening the raw HDF5. The fixed-support refits use the same initialization, physical supports and batch order within a group. The independent audit verifies the pair against a deterministic batch replay and checks the final states before sealing new receipts. Validation preserves the global masked numerator/denominator definition and the archived one-pair moving-block procedure. The independent path is scoped to A/M and omits the separate historical frozen G1 five-R pilot.

### Verify public archive and reproduce figures

These commands verify recorded display inputs or regenerate figures from the accepted ledger. They do not fit models or recalculate resampling.

```bash
python -B -m reproduction.render_figure2 --check
python -B paper/figures/gen_fig1_audit.py
python -B -m reproduction.render_figure2
```

The plotting calls require Matplotlib and write PDFs next to the figure scripts in the reader’s copy. The original Figure 2 entry is included as source; its original extraction path expects withheld reports. The independent adapter checks the rounded published coordinates against approved excerpts and then calls the existing drawing routine. The public release lacks the per-origin and per-sensor data needed to regenerate historical intervals.
