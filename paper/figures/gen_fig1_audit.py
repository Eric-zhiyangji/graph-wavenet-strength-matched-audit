"""Export the hand-laid method schematic from the frozen design documents."""

from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path

from paper_plot_style import BLUE, FULL_WIDTH, GREEN, INK, MUTED, plt, save_pdf


def card(ax, bounds, heading, lines, accent=INK, shared=False):
    x, y, width, height = bounds
    ax.add_patch(Rectangle(
        (x, y), width, height, facecolor="white",
        edgecolor=accent, linewidth=1.05 if shared else 0.95,
        linestyle=(0, (3, 2)) if shared else "-",
    ))
    ax.text(x + width / 2, y + height * 0.75, heading, ha="center",
            va="center", fontsize=10.5, fontweight="bold", color=accent)
    positions = [0.40] if len(lines) == 1 else (
        [0.46, 0.24] if len(lines) == 2 else [0.51, 0.32, 0.13]
    )
    for fraction, line in zip(positions, lines):
        ax.text(x + width / 2, y + height * fraction, line, ha="center",
                va="center", fontsize=9.5)


def arrow(ax, points, *, shared=False):
    path = Path(points, [Path.MOVETO] + [Path.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(
        path=path, arrowstyle="-|>", mutation_scale=9,
        color=MUTED if shared else INK, linewidth=0.9,
        linestyle=(0, (2.5, 2)) if shared else "-", zorder=1,
    ))


def main():
    fig = plt.figure(figsize=(FULL_WIDTH, 3.12))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # Graph construction. The arrow into M carries A-derived constraints.
    card(ax, (0.022, 0.730, 0.230, 0.222), "Train donor",
         ["Graph WaveNet", "Training split"])
    card(ax, (0.310, 0.730, 0.240, 0.222), r"Learned graph $A$",
         ["Directed adaptive", "support"], BLUE)
    card(ax, (0.607, 0.730, 0.371, 0.222), r"Maximum-entropy graph $M$",
         ["Match incoming and outgoing", r"strengths and self-loops of $A$"], GREEN)
    arrow(ax, [(0.255, 0.841), (0.306, 0.841)])
    arrow(ax, [(0.553, 0.841), (0.603, 0.841)])

    # Fresh, paired fixed-support fits. Dashed arrows denote shared controls.
    card(ax, (0.022, 0.350, 0.230, 0.245), r"Fresh $A$ refit",
         [r"Fixed $(A,A^2)$", r"Channels $XA,\ XA^2$"], BLUE)
    card(ax, (0.301, 0.350, 0.398, 0.245), "Shared per seed group",
         ["Backbone initialization", "Training batch order", "Physical road supports"],
         MUTED, shared=True)
    card(ax, (0.748, 0.350, 0.230, 0.245), r"Fresh $M$ refit",
         [r"Fixed $(M,M^2)$", r"Channels $XM,\ XM^2$"], GREEN)
    arrow(ax, [(0.430, 0.727), (0.430, 0.665), (0.137, 0.665), (0.137, 0.600)])
    arrow(ax, [(0.793, 0.727), (0.793, 0.665), (0.863, 0.665), (0.863, 0.600)])
    arrow(ax, [(0.298, 0.469), (0.256, 0.469)], shared=True)
    arrow(ax, [(0.702, 0.469), (0.744, 0.469)], shared=True)

    card(ax, (0.075, 0.046, 0.850, 0.198), "Shared METR-LA validation timeline",
         ["Same forecast origins and valid target labels",
          "Compare 60-minute masked MAE"])
    arrow(ax, [(0.137, 0.347), (0.137, 0.249)])
    arrow(ax, [(0.863, 0.347), (0.863, 0.249)])
    save_pdf(fig, "fig1_strength_matched_audit.pdf")


if __name__ == "__main__":
    main()
