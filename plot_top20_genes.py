"""Render the BCGE top-20 ANOVA genes as a print-friendly figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


INPUT = Path("outputs/report/bcge_top_20_genes.csv")
OUTPUT = Path("outputs/report/bcge_top_20_genes.png")


def main() -> None:
    genes = pd.read_csv(INPUT).sort_values("ANOVA F-score", ascending=True)

    figure, axis = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(
        0.35 + 0.60 * genes["ANOVA F-score"] / genes["ANOVA F-score"].max()
    )
    bars = axis.barh(
        genes["Gene"],
        genes["ANOVA F-score"],
        color=colors,
        edgecolor="black",
        linewidth=0.7,
    )

    for bar, score in zip(bars, genes["ANOVA F-score"]):
        axis.text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}",
            va="center",
            fontsize=9,
        )

    axis.set(
        title="Top 20 gene được lựa chọn bằng ANOVA — BCGE",
        xlabel="ANOVA F-score",
        ylabel="Gene/probe set",
    )
    axis.set_xlim(0, genes["ANOVA F-score"].max() * 1.16)
    axis.grid(axis="x", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
