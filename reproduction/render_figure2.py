"""Verify the approved Figure 2 ledger against public result excerpts, then optionally draw."""
import argparse
from decimal import Decimal, ROUND_HALF_EVEN
import sys

from .contracts import ROOT, read, require


def check_ledger():
    ledger = read(ROOT / "paper/figures/fig2_archived_results.json")
    require(ledger["block_origins"] == 288 and ledger["contrast"] == "M_minus_A", "unexpected plot contract")
    for group in ("G1", "G2"):
        row = ledger["groups"][group]
        source = read(ROOT / "results" / group / "validation.json")["data"]
        values = (source["effect_mph"], *source["intervals_by_block"]["288"]["interval_mph"])
        for value, displayed in zip(values, (row["estimate"], *row["interval"]), strict=True):
            shown = Decimal(displayed)
            require(Decimal(str(value)).quantize(shown, rounding=ROUND_HALF_EVEN) == shown,
                    f"{group} archived estimate or interval differs")
        require(Decimal(str(source["practical_margin_mph"])) == Decimal(ledger["reference_margin_mph"]),
                f"{group} archived practical margin differs")
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check archived values without generating a figure")
    args = parser.parse_args()
    ledger = check_ledger()
    if args.check:
        print("Figure 2 display values agree with both public excerpts.")
        return
    sys.path.insert(0, str(ROOT / "paper/figures"))
    from gen_fig2_mae_contrast import draw
    draw(ledger)


if __name__ == "__main__":
    main()
