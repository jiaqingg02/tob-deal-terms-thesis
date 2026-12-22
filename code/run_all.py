"""Run every program from the raw data to the tables and figures of the paper, in order.

Usage:  python code/run_all.py
"""
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROGRAMS = [
    # data preparation
    ("01_dataprep", "00_cut_document_passages.py"),
    ("01_dataprep", "01_compute_price_gap.py"),
    ("01_dataprep", "02_compute_return_to_initial_end.py"),
    ("01_dataprep", "03_compute_sentiment_scores.py"),
    ("01_dataprep", "04_extract_deal_terms.py"),
    ("01_dataprep", "05_compute_attention_measures.py"),
    ("01_dataprep", "06_build_analysis_table.py"),
    ("01_dataprep", "07_check_offer_prices.py"),
    ("01_dataprep", "08_export_published_data.py"),
    # figures (Chapter 1)
    ("02_analysis", "figure1_1_deals_by_year_and_type.py"),
    ("02_analysis", "figure1_2_price_gap_diagram.py"),
    # tables and figures (Chapters 3 and 4)
    ("02_analysis", "table3_1_sample_selection.py"),
    ("02_analysis", "table3_2_and_3_3_deals_by_year_and_descriptive_statistics.py"),
    ("02_analysis", "figure3_1_timeline_of_return_and_price_gap.py"),
    ("02_analysis", "figure3_2_return_and_price_gap_distribution.py"),
    ("02_analysis", "figure3_3_how_deal_terms_are_judged.py"),
    ("02_analysis", "figure3_4_distribution_of_deal_terms.py"),
    ("02_analysis", "table4_2_tone_word_lists.py"),
    ("02_analysis", "appendix_a_agreement_with_ai.py"),
    ("02_analysis", "figure4_1_price_gap_and_return.py"),
    ("02_analysis", "figure4_2_return_before_and_after_log.py"),
    ("02_analysis", "numbers_in_text.py"),
    # prediction with random forests (Table 4.1, Sections 5.1 and 5.2) and regressions (Section 5.3)
    ("02_analysis", "table5_2_regressions.py", "R1"),
    ("02_analysis", "table5_1_prediction_errors.py", "R1"),
    ("02_analysis", "figure5_1_actual_and_predicted_returns.py"),
    ("02_analysis", "figure5_2_basic_and_deal_terms_predictions.py"),
    ("02_analysis", "figure5_3_basic_and_tone_predictions.py"),
    ("02_analysis", "figure5_4_and_5_5_shap_values.py"),
    ("02_analysis", "figure5_6_partial_offer_price_gap_and_return.py"),
    ("02_analysis", "figure5_7_deal_term_coefficients.py"),
    ("02_analysis", "section5_3_parent_and_no_agreement_returns.py"),
    ("02_analysis", "table5_3_equation_without_deal_terms.py"),
    # figures (Chapter 6)
    ("02_analysis", "figure6_1_prediction_errors_of_three_models.py"),
    ("02_analysis", "figure6_2_future_research.py"),
    # robustness checks that are not reported in the thesis
    ("02_analysis", "table5_2_regressions.py", "W1"),
    ("02_analysis", "table5_2_regressions.py", "R1", "--include-boundary-deals"),
    ("02_analysis", "table5_1_prediction_errors.py", "W1"),
    ("02_analysis", "table5_1_prediction_errors.py", "R1", "--evaluation", "time"),
    ("02_analysis", "robustness_attention.py"),
    ("02_analysis", "robustness_thresholds.py"),
    ("02_analysis", "robustness_prediction_errors_by_method.py"),
    ("02_analysis", "robustness_absolute_price_gap_distribution.py"),
]

for folder, program, *arguments in PROGRAMS:
    print(f"==== {folder}/{program} {' '.join(arguments)}", flush=True)
    subprocess.run([sys.executable, str(CODE / folder / program), *arguments], cwd=CODE / folder, check=True)
