# CPU5006-20 Assessment SA1: Rule-Based AI on the Food Nutrition Dataset

This repo has my Python code and result CSVs for comparing two rule-based AI classifiers on the Food Nutrition Dataset (`FOOD-DATA-GROUP1.csv`, 551 foods). I used simplified EU Nutrient Reference Values to classify foods into **Higher Density** (`Nutrition Density > 145`) and **Lower Density** (`Nutrition Density <= 145`).

## Files in This Repo

* `food_nutrition_rules.py` — Runs the data checks, both rule-based classifiers (Algorithm 1 with 30% single-nutrient `OR` rules; Algorithm 2 with 15% grouped rules needing at least 2 groups), the majority baseline, confusion matrices, rule/group counts, structural comparison, Pearson and Spearman correlations, and the calcium ablation test.
* `FOOD-DATA-GROUP1.csv` — The dataset with 551 food rows.
* `food_rules_results.csv` — Row-by-row nutrient values, actual class, and predictions.
* `food_rules_performance.csv` — Accuracy, precision, recall, and F1-score for the baseline and both algorithms.
* `food_rules_interpretability.csv` — Rule/group counts, nutrient comparisons, and decision stages.
* `food_rules_correlations.csv` — Pearson and Spearman correlations with `Nutrition Density`.
* `food_rules_calcium_ablation.csv` — Results when calcium / the bone-minerals group is removed.

## Kaggle Link

* **Kaggle Notebook / Dataset:** `https://www.kaggle.com/datasets/reneearyanroxas/rule-based-ai-food-dataset`
