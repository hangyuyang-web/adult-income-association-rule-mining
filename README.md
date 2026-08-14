# Association Rule Mining on the Adult Income Dataset

Applying **FP-Growth** (with **Apriori** as a validation baseline) to the UCI Adult Income Census dataset to uncover demographic patterns associated with income level.

## Overview

- **Dataset**: [UCI Adult Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult) — 32,561 records, 15 attributes, from the 1994 US Census Bureau.
- **Goal**: Discover which combinations of demographic and occupational attributes (age, education, occupation, marital status, hours worked, etc.) are most strongly associated with earning above or below $50K/year — without assuming a predictive target, using unsupervised pattern discovery instead of classification.
- **Result**: 30,139 cleaned transactions → 482 frequent itemsets → 1,241 association rules (min support 0.10, min confidence 0.60, min lift 1.0).

## Pipeline

1. **EDA & cleaning** — handled `"?"` missing-value markers, removed duplicates, retained 92.6% of records.
2. **Discretization & transaction encoding** — binned continuous features (age, hours/week) into categorical groups, converted each record into a transaction (`"attribute=value"` items), and encoded it into a binary item matrix via `mlxtend.TransactionEncoder`.
3. **Frequent itemset mining** — ran **FP-Growth** as the primary algorithm and **Apriori** as a cross-check; both converge on identical itemsets, which is expected since they solve the same problem with different search strategies (FP-Growth avoids Apriori's repeated database scans by mining a compressed FP-tree instead of generating candidates level by level).
4. **Rule generation & evaluation** — filtered rules by confidence and lift, then classified rule strength (Strong / Moderate / Weak) using a combined lift+confidence heuristic.
5. **Visualization** — support–confidence scatter plot, top-rules bar chart by lift, and a directed network graph of the strongest rules.

## Key findings

- The strongest rule (lift ≈ 3.05) links **Youth (≤25)** with private-sector employment, never-married status, and income ≤$50K — a demographically intuitive pattern (entry-level workers early in their careers).
- **Own-child** relationship status is a strong predictor of low income and unmarried status (confidence up to 88%).
- A known limitation of support-based ARM shows up clearly here: the **education → high income** relationship is visibly strong in the EDA heatmap (Doctorate/Prof-school holders: ~74% earn >$50K) but never appears in the top rules, because high-education groups are too small a share of the dataset to clear the 10% support threshold. Statistically meaningful but low-frequency patterns get filtered out by design — a good illustration of why support thresholds need to be paired with complementary EDA, not read in isolation.

## Files

| File | Description |
|---|---|
| `adult_income_arm.ipynb` | Full analysis notebook — EDA, cleaning, FP-Growth/Apriori mining, rule evaluation, visualizations |
| `adult.csv` | Source dataset (UCI Adult Income) |
| `association_rules_all.csv` | All 1,241 generated rules with support/confidence/lift/strength |
| `association_rules_income.csv` | Subset of rules involving the income attribute |
| `images/` | Exported charts (distributions, heatmap, itemsets, rule network, etc.) |

## Stack

`pandas` · `numpy` · `mlxtend` (Apriori, FP-Growth, TransactionEncoder) · `networkx` · `matplotlib` · `seaborn`

## Sample visualizations

<p float="left">
  <img src="images/education_income_heatmap.png" width="45%" />
  <img src="images/network_graph.png" width="45%" />
</p>
