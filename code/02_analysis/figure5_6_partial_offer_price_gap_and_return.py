"""Figure 5.6: Positive part of the price gap max(S_i, 0) and the log return y_i, full offers vs partial offers (403 deals).

Points: deals (hollow circles = full offers, filled circles = partial offers).
Dashed curve: the return equal to the price gap, y = 100 x ln(1 + x / 100) with x = max(S_i, 0). A deal on the curve
earned exactly the price gap. No regression line is drawn (the regression is reported in Section 5.3).
Both axes are truncated at 60 (x) and -30 / 60 (y); values outside are drawn on the edge.
The x axis is labelled with the price gap; values of S_i <= 0 are drawn at 0. The mean price gap and mean return of deals with
S_i > 1% are printed for full and partial offers (numbers in the text of Section 5.2.3).

Output  output/figures/figure5_6_partial_offer_price_gap_and_return.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUT_FIGURES  # noqa: E402
import figure_style  # noqa: F401,E402  (font settings)
from figure_style import MINUS  # noqa: E402
from equation import add_equation_columns  # noqa: E402
from sample import load_sample  # noqa: E402

warnings.filterwarnings("ignore")
X_HI, Y_LO, Y_HI = 60.0, -30.0, 60.0


def main():
    df = add_equation_columns(load_sample())
    df["y"] = 100 * np.log1p(df["return_to_initial_end_pct"] / 100)
    data = df.dropna(subset=["y", "tender_payoff_pct"])
    partial = data["term_partial_tender_offer"] == 1
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    curve_x = np.linspace(0, X_HI, 200)
    ax.plot(curve_x, 100 * np.log1p(curve_x / 100), color="0.4", lw=1.0, ls="--", zorder=1, label="収益率＝価格差")
    for mask, label, face, edge, z in [
            (~partial, f"全部買付け（{(~partial).sum()}件）", "none", "0.35", 2),
            (partial, f"部分買付け（{partial.sum()}件）", "black", "black", 3)]:
        x = data.loc[mask, "tender_payoff_pct"]
        ax.scatter(np.clip(x, 0, X_HI), np.clip(data.loc[mask, "y"], Y_LO, Y_HI), s=18, facecolors=face,
                   edgecolors=edge, linewidths=0.7, zorder=z, label=label)
        above = data.loc[mask & (data["price_gap_at_start_pct"] > 1)]
        print(f"{label}: price gap > 1% {len(above)} deals, mean price gap {above.price_gap_at_start_pct.mean():.2f}%, "
              f"mean return {above.return_to_initial_end_pct.mean():.2f}%")
    ax.set_xticks([0, 20, 40, 60], ["0", "20", "40", "60以上"])
    ax.set_yticks([-30, 0, 20, 40, 60], [f"{MINUS}30以下", "0", "20", "40", "60以上"])
    ax.set_xlim(-2, X_HI + 2)
    ax.set_ylim(Y_LO - 3, Y_HI + 3)
    ax.set_xlabel("計算開始日の価格差（%）")
    ax.set_ylabel("対数に変換した収益率")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.savefig(OUTPUT_FIGURES / "figure5_6_partial_offer_price_gap_and_return.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
