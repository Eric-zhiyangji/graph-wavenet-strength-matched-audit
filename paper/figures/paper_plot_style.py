"""Shared CVPR figure styling and vector export."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent
FULL_WIDTH = 0.95 * 6.875
COLUMN_WIDTH = (6.875 - 0.3125) / 2
INK = "#24282d"
MUTED = "#4b555e"
BLUE = "#234a77"
GREEN = "#076858"

matplotlib.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.usetex": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.7,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "pdf.compression": 6,
})


def save_pdf(fig, name):
    """Preserve the designed page box and embed vector artwork."""
    fig.savefig(FIG_DIR / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
