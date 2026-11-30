"""
Assessment 1 - Rule Based AI Experiment
"Food Nutrition Dataset"
Renee Aryan C. Roxas
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 1. Loading and checking the dataset
file_path = "/kaggle/input/datasets/reneearyanroxas/rule-based-ai-food-dataset/FOOD-DATA-GROUP1.csv"

df = pd.read_csv(file_path)

# Removing unnecessary index columns
df = df.loc[
    :, ~df.columns.astype(str).str.startswith("Unnamed")
].copy()

print("Dataset loaded successfully.")
print("Number of food records:", len(df))
print("Number of columns:", len(df.columns))


# Checking that all required columns are available
required_columns = [
    "food",
    "Caloric Value",
    "Calcium",
    "Phosphorus",
    "Zinc",
    "Vitamin B2",
    "Iron",
    "Potassium",
    "Vitamin C",
    "Nutrition Density"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Keeping only the columns needed for this experiment
df = df[required_columns].copy()

# Converting nutrient values into numbers
numeric_columns = [
    "Caloric Value",
    "Calcium",
    "Phosphorus",
    "Zinc",
    "Vitamin B2",
    "Iron",
    "Potassium",
    "Vitamin C",
    "Nutrition Density"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Checking for missing or incorrect values
if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing or non-numeric values were found. "
        "Please check the dataset."
    )

# Checking for infinite values
if not np.isfinite(df[numeric_columns].to_numpy()).all():
    raise ValueError(
        "Infinite values were found in the dataset."
    )

# Checking for negative nutrient values
if (df[numeric_columns] < 0).any().any():
    raise ValueError(
        "Negative nutrient values were found."
    )

# Checking for duplicate records
duplicate_count = df.duplicated().sum()

print("Duplicate records found:", duplicate_count)

if duplicate_count > 0:
    print(
        "Warning: Duplicate records are present. "
        "Please review them before continuing."
    )

print("Data checks completed successfully.")


# 2. Creating the two food categories

# Foods above 145 are Higher Density.
# Foods at or below 145 are Lower Density.
THRESHOLD = 145

df["Actual Class"] = np.where(
    df["Nutrition Density"] > THRESHOLD,
    "Higher Density",
    "Lower Density"
)

y_actual = df["Actual Class"]

print("\nClass distribution:")
print(y_actual.value_counts())

print("\nAverage Nutrition Density:")
print(df["Nutrition Density"].mean())

print("\nMedian Nutrition Density:")
print(df["Nutrition Density"].median())


# 3. Setting the nutrient reference values

# Using simplified EU Nutrient Reference Values

NRV = {
    "Calcium": 800,
    "Phosphorus": 700,
    "Zinc": 10,
    "Vitamin B2": 1.4,
    "Iron": 14,
    "Potassium": 2000,
    "Vitamin C": 80
}

# Calculating 15% of each reference value
SOURCE = {
    nutrient: value * 0.15
    for nutrient, value in NRV.items()
}

# Calculating 30% of each reference value
HIGH = {
    nutrient: value * 0.30
    for nutrient, value in NRV.items()
}

print("\n15% nutrient thresholds:")
print(SOURCE)

print("\n30% nutrient thresholds:")
print(HIGH)


# 4. Algorithm 1 - Independent nutrient rules

def algorithm_1(row):

    # Checking each nutrient separately
    calcium_rule = (
        row["Calcium"] >= HIGH["Calcium"]
    )

    phosphorus_rule = (
        row["Phosphorus"] >= HIGH["Phosphorus"]
    )

    zinc_rule = (
        row["Zinc"] >= HIGH["Zinc"]
    )

    vitamin_b2_rule = (
        row["Vitamin B2"] >= HIGH["Vitamin B2"]
    )

    # At least one rule must be met
    if any([
        calcium_rule,
        phosphorus_rule,
        zinc_rule,
        vitamin_b2_rule
    ]):
        return "Higher Density"

    return "Lower Density"


df["Algorithm 1 Prediction"] = df.apply(
    algorithm_1, axis=1
)


# 5. Algorithm 2 - Grouped nutrient rules

def algorithm_2(row):

    # Group 1 - Bone minerals
    bone_minerals = (
        row["Calcium"] >= SOURCE["Calcium"]
        and
        row["Phosphorus"] >= SOURCE["Phosphorus"]
    )

    # Group 2 - Iron or Zinc
    minerals = (
        row["Iron"] >= SOURCE["Iron"]
        or
        row["Zinc"] >= SOURCE["Zinc"]
    )

    # Group 3 - Vitamin B2 or Vitamin C
    vitamins = (
        row["Vitamin B2"] >= SOURCE["Vitamin B2"]
        or
        row["Vitamin C"] >= SOURCE["Vitamin C"]
    )

    # Group 4 - Potassium
    potassium = (
        row["Potassium"] >= SOURCE["Potassium"]
    )

    # Counting how many groups meet their rules
    groups_met = sum([
        bone_minerals,
        minerals,
        vitamins,
        potassium
    ])

    # At least two groups must meet their rules
    if groups_met >= 2:
        return "Higher Density"

    return "Lower Density"


df["Algorithm 2 Prediction"] = df.apply(
    algorithm_2, axis=1
)


# 6. Creating the majority class baseline

# Finding the most common category in the dataset
majority_class = y_actual.mode()[0]

baseline_predictions = [
    majority_class
] * len(y_actual)

df["Baseline Prediction"] = baseline_predictions

print("\nMajority baseline category:", majority_class)


# 7. Measuring algorithm performance

def evaluate_model(actual, predicted):

    return {
        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual,
            predicted,
            pos_label="Higher Density",
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            pos_label="Higher Density",
            zero_division=0
        ),

        "F1-score": f1_score(
            actual,
            predicted,
            pos_label="Higher Density",
            zero_division=0
        )
    }


predictions = {
    "Baseline": baseline_predictions,
    "Algorithm 1": df["Algorithm 1 Prediction"],
    "Algorithm 2": df["Algorithm 2 Prediction"]
}

performance_results = []

for model_name, model_predictions in predictions.items():

    scores = evaluate_model(
        y_actual,
        model_predictions
    )

    scores["Algorithm"] = model_name

    performance_results.append(scores)


performance_df = pd.DataFrame(performance_results)

performance_df = performance_df[
    [
        "Algorithm",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]
]

print("\nPerformance results:")
print(performance_df.to_string(index=False))


# 8. Checking the confusion matrices

class_labels = [
    "Higher Density",
    "Lower Density"
]

for model_name, model_predictions in predictions.items():

    cm = confusion_matrix(
        y_actual,
        model_predictions,
        labels=class_labels
    )

    print(f"\n{model_name} confusion matrix:")
    print(cm)


# 9. Counting how often each rule is used

algorithm_1_rule_counts = {
    "Calcium": 0,
    "Phosphorus": 0,
    "Zinc": 0,
    "Vitamin B2": 0
}

for _, row in df.iterrows():

    if row["Calcium"] >= HIGH["Calcium"]:
        algorithm_1_rule_counts["Calcium"] += 1

    if row["Phosphorus"] >= HIGH["Phosphorus"]:
        algorithm_1_rule_counts["Phosphorus"] += 1

    if row["Zinc"] >= HIGH["Zinc"]:
        algorithm_1_rule_counts["Zinc"] += 1

    if row["Vitamin B2"] >= HIGH["Vitamin B2"]:
        algorithm_1_rule_counts["Vitamin B2"] += 1


algorithm_2_group_counts = {
    "Bone minerals": 0,
    "Iron or Zinc": 0,
    "Vitamins": 0,
    "Potassium": 0
}

for _, row in df.iterrows():

    if (
        row["Calcium"] >= SOURCE["Calcium"]
        and
        row["Phosphorus"] >= SOURCE["Phosphorus"]
    ):
        algorithm_2_group_counts["Bone minerals"] += 1

    if (
        row["Iron"] >= SOURCE["Iron"]
        or
        row["Zinc"] >= SOURCE["Zinc"]
    ):
        algorithm_2_group_counts["Iron or Zinc"] += 1

    if (
        row["Vitamin B2"] >= SOURCE["Vitamin B2"]
        or
        row["Vitamin C"] >= SOURCE["Vitamin C"]
    ):
        algorithm_2_group_counts["Vitamins"] += 1

    if row["Potassium"] >= SOURCE["Potassium"]:
        algorithm_2_group_counts["Potassium"] += 1


print("\nAlgorithm 1 rule counts:")
print(pd.Series(algorithm_1_rule_counts))

print("\nAlgorithm 2 group counts:")
print(pd.Series(algorithm_2_group_counts))


# 10. Comparing the rule structures

# These numbers describe the structure of each algorithm.
# They do not measure human understanding.

interpretability_df = pd.DataFrame([
    {
        "Algorithm": "Algorithm 1",
        "Nutrient groups or rules": 4,
        "Nutrient comparisons": 4,
        "Decision stages": 1
    },
    {
        "Algorithm": "Algorithm 2",
        "Nutrient groups or rules": 4,
        "Nutrient comparisons": 7,
        "Decision stages": 2
    }
])

print("\nRule structure comparison:")
print(interpretability_df.to_string(index=False))


# 11. Comparing the predictions from both algorithms

agreement_count = (
    df["Algorithm 1 Prediction"]
    ==
    df["Algorithm 2 Prediction"]
).sum()

agreement_percentage = (
    agreement_count / len(df)
) * 100

print("\nAlgorithm agreement:")
print("Matching predictions:", agreement_count)
print(
    "Agreement percentage:",
    round(agreement_percentage, 2),
    "%"
)


# 12. Checking nutrient correlations

correlation_columns = [
    "Caloric Value",
    "Calcium",
    "Phosphorus",
    "Zinc",
    "Vitamin B2",
    "Iron",
    "Potassium",
    "Vitamin C"
]

# Checking Pearson correlations
pearson_correlations = (
    df[correlation_columns + ["Nutrition Density"]]
    .corr(method="pearson")["Nutrition Density"]
    .drop("Nutrition Density")
)

# Checking Spearman correlations
spearman_correlations = (
    df[correlation_columns + ["Nutrition Density"]]
    .corr(method="spearman")["Nutrition Density"]
    .drop("Nutrition Density")
)

correlation_df = pd.DataFrame({
    "Nutrient": correlation_columns,
    "Pearson Correlation": [
        pearson_correlations[nutrient]
        for nutrient in correlation_columns
    ],
    "Spearman Correlation": [
        spearman_correlations[nutrient]
        for nutrient in correlation_columns
    ]
})

print("\nNutrient correlation results:")
print(correlation_df.to_string(index=False))


# 13. Checking the effect of removing calcium

# This is a sensitivity test, not a third algorithm.

def algorithm_1_without_calcium(row):

    phosphorus_rule = (
        row["Phosphorus"] >= HIGH["Phosphorus"]
    )

    zinc_rule = (
        row["Zinc"] >= HIGH["Zinc"]
    )

    vitamin_b2_rule = (
        row["Vitamin B2"] >= HIGH["Vitamin B2"]
    )

    if any([
        phosphorus_rule,
        zinc_rule,
        vitamin_b2_rule
    ]):
        return "Higher Density"

    return "Lower Density"


def algorithm_2_without_calcium(row):

    # Removing the bone minerals group
    minerals = (
        row["Iron"] >= SOURCE["Iron"]
        or
        row["Zinc"] >= SOURCE["Zinc"]
    )

    vitamins = (
        row["Vitamin B2"] >= SOURCE["Vitamin B2"]
        or
        row["Vitamin C"] >= SOURCE["Vitamin C"]
    )

    potassium = (
        row["Potassium"] >= SOURCE["Potassium"]
    )

    # At least two of the three remaining groups are needed
    groups_met = sum([
        minerals,
        vitamins,
        potassium
    ])

    if groups_met >= 2:
        return "Higher Density"

    return "Lower Density"


a1_without_calcium = df.apply(
    algorithm_1_without_calcium,
    axis=1
)

a2_without_calcium = df.apply(
    algorithm_2_without_calcium,
    axis=1
)

ablation_predictions = {
    "Algorithm 1 Original": df["Algorithm 1 Prediction"],
    "Algorithm 1 Without Calcium": a1_without_calcium,
    "Algorithm 2 Original": df["Algorithm 2 Prediction"],
    "Algorithm 2 Without Calcium": a2_without_calcium
}

ablation_results = []

for model_name, model_predictions in ablation_predictions.items():

    scores = evaluate_model(
        y_actual,
        model_predictions
    )

    scores["Experiment"] = model_name

    ablation_results.append(scores)


ablation_df = pd.DataFrame(ablation_results)

ablation_df = ablation_df[
    [
        "Experiment",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]
]

print("\nCalcium sensitivity results:")
print(ablation_df.to_string(index=False))


# 14. Saving the results

df.to_csv(
    "food_rules_results.csv",
    index=False
)

performance_df.to_csv(
    "food_rules_performance.csv",
    index=False
)

interpretability_df.to_csv(
    "food_rules_interpretability.csv",
    index=False
)

correlation_df.to_csv(
    "food_rules_correlations.csv",
    index=False
)

ablation_df.to_csv(
    "food_rules_calcium_ablation.csv",
    index=False
)

print("\nAll result files have been saved successfully.")


# 15. Showing the final results

print("\nFinal experiment summary")

print("Total food records:", len(df))
print("Majority category:", majority_class)

print(
    "Algorithm 1 accuracy:",
    round(
        accuracy_score(
            y_actual,
            df["Algorithm 1 Prediction"]
        ) * 100,
        2
    ),
    "%"
)

print(
    "Algorithm 2 accuracy:",
    round(
        accuracy_score(
            y_actual,
            df["Algorithm 2 Prediction"]
        ) * 100,
        2
    ),
    "%"
)

print(
    "Algorithm agreement:",
    round(agreement_percentage, 2),
    "%"
)

print("\nExperiment completed successfully.")
