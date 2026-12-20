# Archived result evidence

The public JSON files are field-limited excerpts of accepted historical originals. Each file includes its original relative identifier and original SHA-256. [EXCERPT_PROVENANCE.json](EXCERPT_PROVENANCE.json) records the versioned allowlist outcome, retained fields, excluded fields and SHA-256 of the actual excerpt.

| Group | Validation and graph diagnostics | Execution provenance |
|---|---|---|
| G1 | [Validation](G1/validation.json), [graph](G1/graph.json) | [Donor](G1/donor.json), [donor config](G1/donor-config.json), [refit config](G1/refit-config.json), [split](G1/training-split.json), [pair](G1/pair.json), [acceptance](G1/acceptance.json) |
| G2 | [Validation](G2/validation.json), [graph](G2/graph.json), [graph audit](G2/graph-audit.json) | [Donor](G2/donor.json), [donor config](G2/donor-config.json), [refit config](G2/refit-config.json), [split](G2/training-split.json), [pair](G2/pair.json), [acceptance](G2/acceptance.json) |

[Validation and graph tables](validation_and_graph_tables.csv) transcribes the existing values underlying manuscript Tables 1–3. Differences use M−A. Intervals use paired blocks of 144, 288 and 576 origins separately for each fixed fitted pair and a nominal 97.5% level. The original [Figure 2 display ledger](../paper/figures/fig2_archived_results.json) records the accepted coordinates. The study scope here is G1/G2 validation only. The raw labels, per-sensor predictions, weights and full historical NPZ archives are private.
