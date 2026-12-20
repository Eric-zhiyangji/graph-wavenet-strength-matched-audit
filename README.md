# Do Learned Sensor Pairs Matter? A Strength-Matched Audit of Graph WaveNet

| METR-LA refit pair | Donor / refit seed | A MAE (mph) | M MAE (mph) | M−A (mph) | Nominal 97.5% interval, 288 origins (mph) |
|---|---|---:|---:|---:|---|
| G1 | 20261217 / 20261218 | 3.26945 | 3.25164 | −0.01782 | [−0.04809, +0.01600] |
| G2 | 20261219 / 20261220 | 3.30661 | 3.28134 | −0.02527 | [−0.06949, +0.02209] |

These are 60-minute, global masked **validation** MAEs. Values are rounded independently. M has a slightly lower point estimate in both completed pairs. Both within-pair intervals include zero. These observations do not establish equivalence or significant superiority. The G1 interval lies within the practical reference band of ±0.05 mph and the G2 interval crosses its lower edge. [Archived Tables 1–3 source values](results/validation_and_graph_tables.csv)

## Research overview

Graph WaveNet learns an adaptive sensor support in addition to its physical road supports. This project asks how reallocating its learned edge weights affects 60-minute forecasts when the first-order strengths and self-loops are matched and both backbones are refit under the same training protocol. The completed evidence is two independently seeded pairs on the same held-out METR-LA validation timeline.

## Method

An epoch-100 donor provides the learned support A. To construct the maximum-entropy support M, iterative proportional fitting adjusts an off-diagonal all-ones kernel to match A's off-diagonal row and column marginals. The self-loops are restored. Each arm fixes its one-hop and directly squared two-hop support at (A, A²) or (M, M²), respectively. Both arms use the same physical graph, initialization and batch order within a group. Marginal matching allows different edge weights and different two-hop structure. [Formal experiment design](refine-logs/EXPERIMENT_PLAN.md) · [G2 engineering amendment](SECOND_ORDER_ACCEPTANCE_AMENDMENT.md)

## Repository structure

| Path | Role |
|---|---|
| `model.py`, `util.py` | Graph WaveNet model, graph loader, scaler and training metric |
| `baseline-reconstruction/`, `engineering-validation/` | Donor training and the locked chronological loader |
| `fixed-support-training/`, `scientific-pilot/` | Fixed-support refits, validation and paired moving-block statistics |
| `multi-seed/`, `refine-logs/` | Historical G2 execution, graph matching and protocol definitions |
| `reproduction/`, `tests/` | Independent-run entry, input contracts and synthetic engineering checks |
| `results/`, `paper/figures/` | Curated archived results, their provenance and original plot code |

## Installation

The historical research used Linux, Python 3.10.22, PyTorch 2.9.1+cu128, CUDA 12.8, NumPy 1.26.4, SciPy 1.11.4, h5py 3.15.1 and filelock 4.1.0. The following installation targets that dependency profile. For CPU-only code inspection, the PyTorch CPU wheel is sufficient for imports. The static test suite requires only Python. Matplotlib is optional for the two figures. A compatible runtime or accelerator has not been accepted for a full independent experiment. [Reproduction guide](docs/reproduction.md) · [Official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Data preparation

Use the original DCRNN distribution and trusted road graph file. Place them in a user-controlled external folder as `metr-la.h5` and `sensor_graph/adj_mx.pkl`. The loader verifies the physical graph SHA-256 before deserialization of the trusted pickle, and checks the exact locked speed prefix, sensor order and five-minute metadata. It reads train speeds through zero-based row 23985 for training. Validation reads the allowed prefix through row 27410, with 3,414 target-disjoint validation origins and 60-minute horizon index 11. Targets starting at row 27411 are reserved. Scaler fitting uses the retained training inputs only. [Data setup and digests](docs/data.md) · [Original DCRNN release](https://github.com/liyaguang/DCRNN#data-preparation)

## Historical experiment code

The original G1 donor, fixed refit and fixed-weight validation entries are `baseline-reconstruction/train_donor.py`, `fixed-support-training/train_refit.py` and `fixed-support-training/validate_refit.py`. The original G2 entry is `multi-seed/run_groups.py`. The historical contract remains unchanged. Three of its hash-bound private inputs are out of scope for this release, and exact historical replay requires the original signed assets and their accepted context. The public result excerpts are explicitly derived documents with different hashes. [Historical dependency notes](docs/reproduction.md#historical-workflows)

## Independent reproduction

Start with the read-only plan and engineering checks. Use a new workspace outside the checkout.

```bash
WORK="$(mktemp -d)"
python -B -m reproduction.cli plan --group G1 --workspace "$WORK"
python -B -m unittest discover -s tests -v
python -B -m reproduction.render_figure2 --check
```

After obtaining and verifying the input files, see the [four-stage commands](docs/reproduction.md#independent-run) for fresh donor, graph, refit and validation runs. They use versioned, independent provenance receipts. No G3, R refit, or test command is exposed. This entry has passed static, import and synthetic contract checks. It has not been tested end to end on real data. The repository contains no complete historical origin-level NPZ or checkpoint and cannot reproduce all historical statistics from the public files alone.

## Archived results and provenance

The [results index](results/README.md) links each group’s validation, graph, training and acceptance excerpts. It includes the archived 144-, 288- and 576-origin time-block intervals, first-order graph matching residuals, and two-hop differences. The fixed-pair intervals use 10,000 draws per block length, paired continuous time blocks, and the inherited 1.25% and 98.75% percentiles. No three-seed aggregate is reported. The [excerpt provenance map](results/EXCERPT_PROVENANCE.json) records the relative source identifiers, original hashes, field-level exclusions and actual excerpt hashes. [RELEASE_SHA256SUMS.txt](RELEASE_SHA256SUMS.txt) inventories the web upload files.

## Reproducibility limitations

Only G1 and G2 were completed. All predictive results reported here are on validation. The original three-group confirmation and conditional R refit for complete H2 remain outside this completed evidence. The time-resampling intervals describe the fitted pairs on the shared validation timeline, with no across-seed equivalence, significant superiority or general claim about sensor-pair identities. A new environment or new run cannot be assumed to match the historical artifacts bitwise.

## Acknowledgements and upstream attribution

The backbone derives from Zonghan Wu and colleagues’ Graph WaveNet implementation. The original 2019 copyright and license notice are preserved under `licenses/`. The associated METR-LA benchmark is credited to Li et al. and the DCRNN project. The paper uses the official tagged CVPR 2026 template. [Upstream records and rights](UPSTREAM.md) · [Graph WaveNet paper](https://ijcai.org/proceedings/2019/264) · [DCRNN paper](https://arxiv.org/abs/1707.01926) · [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29)

## Citation

Refer to this work as *Do Learned Sensor Pairs Matter? A Strength-Matched Audit of Graph WaveNet*. Author names, a paper identifier and a public code URL are pending author approval. Cite Wu et al. (IJCAI 2019) for Graph WaveNet and Li et al. (ICLR 2018) for DCRNN and the benchmark.
