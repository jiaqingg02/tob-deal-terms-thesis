"""Figures 5.4 and 5.5: SHAP values of the variables in the deal-terms model (Section 5.2).

Question
  In the random-forest predictions of Table 5.1, how much does each variable move the predicted return,
  and is the direction of each deal term the same as in the regressions of Section 5.3?

Method
  The deal-terms model (set (3) of table5_1_prediction_errors.py) is fitted again with exactly the same
  10 groups by company, the same candidate settings chosen inside the training data, and random seed 0.
  The predictions are checked against table5_1_prediction_errors_R1_by_deal.csv (they must be identical).
  For every evaluated deal, the SHAP values (Lundberg and Lee 2017; TreeSHAP of Lundberg et al. 2020,
  package shap) of the model that did not use the deal are computed. The values are in the unit of the
  target, 100 x ln(1 + R_i / 100), the same unit as the regression coefficients.
  The SHAP value of the missing-value indicator of a variable is added to that variable, and the SHAP
  values of P_i and P_i x max(S_i, 0) are added together as "partial offer".

Outputs
  output/figures/figure5_4_change_in_predicted_return_by_deal_term.png
      for each deal term: mean SHAP value of deals with the term minus deals without it (bar), and the
      smallest and largest difference among the 10 groups of evaluated deals, i.e. the 10 models (line)
  output/figures/figure5_5_mean_absolute_shap_values.png
      mean absolute SHAP value of each variable (403 deals); deal terms in blue
  output/tables/figure5_4_shap_values_and_regression_coefficients.csv
      for each deal term: mean absolute SHAP value, mean SHAP value of deals with the term minus
      deals without it, its range over the 10 groups, and the regression coefficient of Table 5.2 (one term at a time; partial offer:
      the coefficient of P_i in Table 5.3) with its p-value
Run table5_2_regressions.py R1 and table5_1_prediction_errors.py R1 first.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEAL_TERMS, OUTPUT_FIGURES, OUTPUT_TABLES  # noqa: E402
import figure_style  # noqa: F401,E402  (font settings)
from figure_style import MINUS  # noqa: E402
import table5_1_prediction_errors as prediction  # noqa: E402

warnings.filterwarnings("ignore")

DEAL_TERMS_SET = "(3) (1)＋書類の取引条件"
PARTIAL = "term_partial_tender_offer"
PARTIAL_GROUP = [PARTIAL, "partial_x_tender_payoff_pct"]
NUMBER_LABELS = {
    "tender_payoff_pct": "価格差の正の部分 max(S, 0)",
    "offer_premium_ratio": "買付プレミアム",
    "topix_return_before_announcement_ratio": "公表前のTOPIXの収益率",
    "log_market_capitalization": "時価総額（対数）",
    "listed_on_prime_market": "プライム市場",
    "listed_on_growth_market": "グロース市場",
    "has_news_before_announcement": "公表前の報道あり",
    "news_count_before_announcement": "公表前の報道の件数",
    "second_or_later_offer_for_same_target": "同じ対象会社への2回目以降の公開買付け",
    "announced_in_multiple_stages": "段階的な公表",
}
LABELS = {**NUMBER_LABELS, **DEAL_TERMS, PARTIAL: "部分買付け（P と P×max(S, 0) の合計）"}
DEAL_TERM_COLOR = "#1f5fbf"


def shap_values_of_deal_terms_model():
    """SHAP values (deals x variables), predictions and group number of the deal-terms model, deal by deal."""
    d = prediction.prepare("R1")
    folds = prediction.make_folds(d, "grouped")
    variables = prediction.VARIABLE_SETS[DEAL_TERMS_SET]
    candidates = prediction.METHODS["ランダムフォレスト"]
    values, predicted, group = [], {}, {}
    for number, (train, test, inner) in enumerate(folds):
        scores = []
        for candidate in candidates:   # the same selection as prediction.prediction_errors
            residuals = []
            for x, v in inner:
                prep, model = prediction.fit(x, variables, candidate)
                residuals.append(model.predict(prep.transform(v)) - v.return_log.to_numpy())
            scores.append(np.mean(np.concatenate(residuals) ** 2))
        prep, model = prediction.fit(train, variables, candidates[int(np.argmin(scores))])
        x_test = prep.transform(test)
        group.update(dict.fromkeys(test.index, number))
        predicted.update(dict(zip(test.index, 100 * np.expm1(model.predict(x_test) / 100))))
        columns = list(prep._frame(test).columns)
        fold_values = pd.DataFrame(shap.TreeExplainer(model).shap_values(x_test), columns=columns, index=test.index)
        for column in [c for c in columns if c.endswith("__miss")]:
            fold_values[column.removesuffix("__miss")] += fold_values.pop(column)
        values.append(fold_values)
    values = pd.concat(values)
    values[PARTIAL] = values[PARTIAL_GROUP].sum(axis=1)
    values = values.drop(columns=PARTIAL_GROUP[1:])
    return d, values, pd.Series(predicted), pd.Series(group)


def check_same_predictions(d, predicted):
    by_deal = pd.read_csv(OUTPUT_TABLES / "table5_1_prediction_errors_R1_by_deal.csv").set_index("deal_id")
    published = by_deal["actual_return_pct"] - by_deal[f"error_{DEAL_TERMS_SET}"]
    gap = (published - predicted.reindex(published.index)).abs().max()
    assert gap < 1e-9, f"predictions differ from table5_1_prediction_errors.py (max gap {gap})"


def difference_with_and_without(values, has_term):
    """Mean SHAP value of deals with the term minus deals without it."""
    return values[has_term.eq(1)].mean() - values[has_term.eq(0)].mean()


def differences_by_group(values, has_term, group):
    """The same difference in each of the 10 groups (groups without a deal on one side are left out)."""
    differences = [difference_with_and_without(values[group.eq(g)], has_term[group.eq(g)]) for g in sorted(group.unique())]
    return np.array([x for x in differences if not np.isnan(x)])


def draw_change_by_deal_term(table):
    """Figure 5.4."""
    t = table.sort_values("mean_shap_value_with_term_minus_without_term")
    change = t["mean_shap_value_with_term_minus_without_term"].to_numpy()
    low, high = t["smallest_difference_among_groups"].to_numpy(), t["largest_difference_among_groups"].to_numpy()
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh(y, change, color=DEAL_TERM_COLOR, height=0.6)
    ax.errorbar(change, y, xerr=[change - low, high - change], fmt="none", ecolor="black", lw=0.8, capsize=2)
    ax.axvline(0, color="black", lw=0.6)
    for yi, value, lo, hi in zip(y, change, low, high):
        ax.text(hi + 0.12 if value >= 0 else lo - 0.12, yi, f"{value:.2f}".replace("-", MINUS), va="center",
                ha="left" if value >= 0 else "right", fontsize=8)
    names = ["部分買付け" if name == LABELS[PARTIAL] else name for name in t["deal_term"]]
    ax.set_yticks(y, [f"{name}（{n}件）" for name, n in zip(names, t["deals_with_term"])], fontsize=9)
    ax.set_xlim(low.min() - 1, high.max() + 0.8)
    ax.set_xlabel("条件があると、予測される収益率が何%ポイント上下するか（SHAP値）")
    fig.savefig(OUTPUT_FIGURES / "figure5_4_change_in_predicted_return_by_deal_term.png", bbox_inches="tight")


def regression_coefficients():
    r = pd.read_csv(OUTPUT_TABLES / "table5_2_regressions_R1.csv")
    one_at_a_time = r[r.section.str.startswith("(1)")].set_index("item")
    partial = r[r.section.str.startswith("(2)") & r.item.eq("部分買付け")].set_index("item")
    table = pd.concat([one_at_a_time, partial])
    table.index = [PARTIAL if i == "部分買付け" else {v: k for k, v in DEAL_TERMS.items()}[i] for i in table.index]
    return table[["coefficient", "p_value"]]


def main():
    d, values, predicted, group = shap_values_of_deal_terms_model()
    check_same_predictions(d, predicted)
    deals, group = d.loc[values.index], group.loc[values.index]
    mean_absolute = values.abs().mean()

    rows = []
    regression = regression_coefficients()
    for term in DEAL_TERMS:
        has_term = pd.to_numeric(deals[term], errors="coerce")
        difference = difference_with_and_without(values[term], has_term)
        by_group = differences_by_group(values[term], has_term, group)
        rows.append({
            "deal_term": LABELS[term],
            "mean_absolute_shap_value": round(mean_absolute[term], 2),
            "mean_shap_value_with_term_minus_without_term": round(difference, 3),
            "smallest_difference_among_groups": round(by_group.min(), 3),
            "largest_difference_among_groups": round(by_group.max(), 3),
            "same_direction_in_every_group": bool((np.sign(by_group) == np.sign(difference)).all()),
            "deals_with_term": int(has_term.eq(1).sum()),
            "regression_coefficient": round(regression.loc[term, "coefficient"], 2),
            "regression_p_value": round(regression.loc[term, "p_value"], 3),
            "same_direction_as_regression": bool(np.sign(difference) == np.sign(regression.loc[term, "coefficient"])),
        })
    table = pd.DataFrame(rows).sort_values("mean_absolute_shap_value", ascending=False)
    table.to_csv(OUTPUT_TABLES / "figure5_4_shap_values_and_regression_coefficients.csv",
                 index=False, encoding="utf-8-sig")

    draw_change_by_deal_term(table)

    # Figure 5.5
    order = mean_absolute.sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    y = np.arange(len(order))
    colors = [DEAL_TERM_COLOR if v in DEAL_TERMS else "0.6" for v in order.index]
    ax.barh(y, order.to_numpy(), color=colors, height=0.6)
    for yi, value in zip(y, order.to_numpy()):
        ax.text(value + 0.05, yi, f"{value:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, [LABELS[v] for v in order.index], fontsize=9)
    ax.set_xlabel("SHAP値の絶対値の平均（対数に変換した収益率、%ポイント）")
    ax.set_xlim(0, order.max() * 1.12)
    ax.barh([0], [0], color=DEAL_TERM_COLOR, label="書類から読み取った取引条件")
    ax.barh([0], [0], color="0.6", label="数値の情報")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(OUTPUT_FIGURES / "figure5_5_mean_absolute_shap_values.png", bbox_inches="tight")

    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    print("same direction:", int(table.same_direction_as_regression.sum()), "of", len(table))
    print(order.round(2)[::-1].to_string())


if __name__ == "__main__":
    main()
