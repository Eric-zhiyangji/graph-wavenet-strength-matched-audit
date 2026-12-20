"""Plot archived contrasts and interval endpoints without fitting or resampling."""

import argparse
import json
import re

from paper_plot_style import BLUE, COLUMN_WIDTH, FIG_DIR, INK, MUTED, plt, save_pdf

PROJECT = FIG_DIR.parents[1]
LEDGER = FIG_DIR / "fig2_archived_results.json"
G1 = "fixed-support-training/validation-metrla-seed20261218/run/validation_report.json"
G2 = "G2_VALIDATION_AND_PAIRED_ERROR_AUDIT_REPORT.md"
REGISTRATION = "MULTI_SEED_EXECUTION_REGISTRATION.md"


def extract_archived_values():
    report = json.loads((PROJECT / G1).read_text(encoding="utf-8"), parse_float=str)
    main_length = report["main_block_origins"]
    if main_length != 288 or report["contrast"] != "M_minus_A":
        raise ValueError("Unexpected G1 contrast or primary block length")
    g2_audit = (PROJECT / G2).read_text(encoding="utf-8").split(
        "## 恢复已验收的依赖路径后执行正式验证", 1
    )[1]
    g2_estimate = re.search(r"^\| \*\*M−A\*\* \| \*\*([-0-9.]+)\*\* \|$", g2_audit, re.M)[1]
    g2_interval = re.search(r"^\| 288（主块长） \| \[([-0-9.]+), ([-+0-9.]+)\]", g2_audit, re.M)
    registered = (PROJECT / REGISTRATION).read_text(encoding="utf-8")
    margin = re.search(r"±([0-9]+\.[0-9]+) mph", registered)[1]
    return {
        "contrast": "M_minus_A",
        "unit": "mph",
        "block_origins": main_length,
        "reference_margin_mph": margin,
        "reference_margin_source": REGISTRATION,
        "groups": {
            "G1": {
                "estimate": report["effect_mph"],
                "interval": report["intervals_by_block"][str(main_length)]["interval_mph"],
                "source": G1,
            },
            "G2": {
                "estimate": g2_estimate,
                "interval": list(g2_interval.groups()),
                "source": G2,
            },
        },
    }


def draw(ledger):
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.66))
    fig.subplots_adjust(left=0.17, right=0.975, bottom=0.34, top=0.98)
    margin = float(ledger["reference_margin_mph"])
    ax.axvspan(-margin, margin, color="#edf0f3", zorder=0)
    for edge in (-margin, margin):
        ax.axvline(edge, color=MUTED, linewidth=0.65, linestyle=(0, (1, 2)), zorder=1)
    ax.axvline(0, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    for y, group in zip((1, 0), ("G1", "G2")):
        row = ledger["groups"][group]
        low, high = map(float, row["interval"])
        estimate = float(row["estimate"])
        if not low <= estimate <= high:
            raise ValueError(f"Point estimate outside reported interval for {group}")
        ax.hlines(y, low, high, color=BLUE, linewidth=1.65, zorder=2)
        ax.vlines((low, high), y - 0.077, y + 0.077, color=BLUE, linewidth=0.9, zorder=2)
        ax.plot(estimate, y, marker="o", markersize=5.2,
                markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.55, zorder=3)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-0.080, 0.067), ylim=(-0.45, 1.46))
    ax.set_yticks([1, 0], ["G1", "G2"], fontsize=10)
    ax.set_xticks([-margin, 0, margin], [f"−{margin:g}", "0", f"+{margin:g}"], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.set_xlabel(r"60-minute masked MAE $M-A$ (mph)", fontsize=9.6, labelpad=7)
    save_pdf(fig, "fig2_archived_mae_contrast.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Initialize the figure's archive extract")
    args = parser.parse_args()
    verified = extract_archived_values()
    if args.record:
        with LEDGER.open("x", encoding="utf-8") as out:
            json.dump(verified, out, indent=2)
            out.write("\n")
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if ledger != verified:
        raise ValueError("Figure ledger differs from the frozen records")
    draw(ledger)


if __name__ == "__main__":
    main()
