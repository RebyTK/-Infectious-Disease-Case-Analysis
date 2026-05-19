from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "patient.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = OUTPUT_DIR / "infectious_disease_case_analysis.md"


def pct(value: float, total: float) -> str:
    if total == 0:
        return "0.0%"
    return f"{(value / total) * 100:.1f}%"


def clean_patient_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    for column in ["confirmed_date", "released_date", "deceased_date"]:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    outbreak_year = int(df["confirmed_date"].dt.year.mode().iloc[0])
    df["age"] = outbreak_year - df["birth_year"]
    df.loc[(df["age"] < 0) | (df["age"] > 120), "age"] = np.nan

    df["recovery_duration"] = (df["released_date"] - df["confirmed_date"]).dt.days
    df.loc[df["recovery_duration"] < 0, "recovery_duration"] = np.nan

    df["confirmed_month"] = df["confirmed_date"].dt.to_period("M").astype(str)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 19, 39, 59, 79, 120],
        labels=["0-19", "20-39", "40-59", "60-79", "80+"],
        right=True,
    )
    return df


def save_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=series.values, y=series.index, hue=series.index, palette="viridis", legend=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def create_figures(df: pd.DataFrame) -> dict[str, str]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    figures = {}

    sex_counts = df["sex"].fillna("Unknown").value_counts()
    figures["gender_distribution"] = "figures/gender_distribution.png"
    save_bar(
        sex_counts,
        "Gender Distribution of Confirmed Cases",
        "Number of cases",
        "Gender",
        OUTPUT_DIR / figures["gender_distribution"],
    )

    known_age = df.dropna(subset=["age"])
    figures["age_distribution"] = "figures/age_distribution.png"
    plt.figure(figsize=(9, 5))
    sns.histplot(known_age["age"], bins=12, kde=True, color="#2a9d8f")
    plt.title("Age Distribution for Cases with Known Birth Year")
    plt.xlabel("Age in 2020")
    plt.ylabel("Number of cases")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / figures["age_distribution"], dpi=160)
    plt.close()

    top_regions = df["region"].fillna("Unknown").value_counts().head(10)
    figures["regional_cases"] = "figures/regional_cases.png"
    save_bar(
        top_regions,
        "Top Regions by Confirmed Cases",
        "Number of cases",
        "Region",
        OUTPUT_DIR / figures["regional_cases"],
    )

    top_reasons = df["infection_reason"].fillna("Unknown").value_counts().head(10)
    figures["infection_sources"] = "figures/infection_sources.png"
    save_bar(
        top_reasons,
        "Most Common Infection Reasons",
        "Number of cases",
        "Infection reason",
        OUTPUT_DIR / figures["infection_sources"],
    )

    daily = (
        df.groupby("confirmed_date")
        .agg(confirmed=("id", "count"), released=("released_date", lambda s: s.notna().sum()))
        .reset_index()
    )
    figures["daily_trend"] = "figures/daily_confirmed_released_trend.png"
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=daily, x="confirmed_date", y="confirmed", marker="o", label="Confirmed")
    sns.lineplot(data=daily, x="confirmed_date", y="released", marker="o", label="Released")
    plt.title("Daily Confirmed Cases and Known Releases")
    plt.xlabel("Confirmed date")
    plt.ylabel("Case count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / figures["daily_trend"], dpi=160)
    plt.close()

    released = df.dropna(subset=["recovery_duration"])
    figures["recovery_duration"] = "figures/recovery_duration_by_age_group.png"
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=released, x="age_group", y="recovery_duration", color="#8ecae6")
    sns.stripplot(data=released, x="age_group", y="recovery_duration", color="#023047", size=5)
    plt.title("Recovery Duration by Age Group")
    plt.xlabel("Age group")
    plt.ylabel("Days from confirmation to release")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / figures["recovery_duration"], dpi=160)
    plt.close()

    return figures


def build_model(df: pd.DataFrame) -> dict[str, object]:
    released = df.dropna(subset=["recovery_duration"]).copy()
    feature_columns = ["age", "contact_number", "infection_order", "sex", "country", "region", "infection_reason"]
    model_data = released[feature_columns + ["recovery_duration"]].copy()

    numeric_features = ["age", "contact_number", "infection_order"]
    categorical_features = ["sex", "country", "region", "infection_reason"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )

    x = model_data[feature_columns]
    y = model_data["recovery_duration"]

    if len(model_data) < 12:
        return {"available": False, "reason": "Too few released cases to fit a useful model."}

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pd.Series(pipeline.named_steps["model"].coef_, index=transformed_names)
    top_coefficients = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index).head(8)

    return {
        "available": True,
        "n_rows": len(model_data),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
        "top_coefficients": top_coefficients,
    }


def make_markdown_table(series: pd.Series, value_name: str = "Count") -> str:
    category_name = series.index.name or "Category"
    rows = [f"| {category_name} | {value_name} |", "| --- | ---: |"]
    for category, value in series.items():
        if isinstance(value, (int, np.integer)):
            rendered_value = f"{value:,}"
        elif isinstance(value, (float, np.floating)):
            rendered_value = f"{value:,.3f}"
        else:
            rendered_value = str(value)
        rows.append(f"| {category} | {rendered_value} |")
    return "\n".join(rows)


def write_report(df: pd.DataFrame, figures: dict[str, str], model_result: dict[str, object]) -> None:
    total_cases = len(df)
    state_counts = df["state"].value_counts()
    known_sex = df["sex"].notna().sum()
    known_age = df["age"].notna().sum()
    known_region = df["region"].notna().sum()
    known_reason = df["infection_reason"].notna().sum()

    released = df.dropna(subset=["recovery_duration"])
    deceased = df[df["state"].eq("deceased")]
    isolated = df[df["state"].eq("isolated")]

    lines = [
        "# Infectious Disease Case Analysis",
        "",
        "## Project Context",
        "",
        "HealthGuard Analytics Pvt. Ltd. is analyzing early COVID-19 case data for a public health authority. "
        "The goal is to understand who was infected, how infections spread, which regions were affected, "
        "how long recovery took, and whether available patient-level factors help explain recovery duration.",
        "",
        "## Dataset Overview",
        "",
        f"- Records analyzed: **{total_cases:,}** patient-level cases.",
        f"- Date range: **{df['confirmed_date'].min().date()}** to **{df['confirmed_date'].max().date()}**.",
        f"- Outcomes: **{state_counts.get('isolated', 0):,} isolated**, **{state_counts.get('released', 0):,} released**, "
        f"and **{state_counts.get('deceased', 0):,} deceased**.",
        f"- Known sex values: **{known_sex:,}** ({pct(known_sex, total_cases)} of records).",
        f"- Known age values: **{known_age:,}** ({pct(known_age, total_cases)} of records).",
        f"- Known region values: **{known_region:,}** ({pct(known_region, total_cases)} of records).",
        f"- Known infection reason values: **{known_reason:,}** ({pct(known_reason, total_cases)} of records).",
        "",
        "The dataset is useful for early outbreak trend analysis, but demographic, exposure, and release-date fields are sparse. "
        "Findings based on those fields should be interpreted as known-case patterns, not full-population estimates.",
        "",
        "## Descriptive Statistics",
        "",
        "### Outcome Distribution",
        "",
        make_markdown_table(state_counts, "Cases"),
        "",
        "### Demographic Patterns",
        "",
        f"- Among records with known sex, female cases account for **{df['sex'].value_counts().get('female', 0):,}** cases and male cases account for **{df['sex'].value_counts().get('male', 0):,}** cases.",
        f"- Known patient ages range from **{df['age'].min():.0f}** to **{df['age'].max():.0f}** years, with a median of **{df['age'].median():.0f}** years.",
        f"- Most records are from **{df['country'].mode().iloc[0]}**, indicating the dataset mainly captures Korea's early outbreak records.",
        "",
        f"![Gender distribution]({figures['gender_distribution']})",
        "",
        f"![Age distribution]({figures['age_distribution']})",
        "",
        "### Regional Impact",
        "",
        make_markdown_table(df["region"].fillna("Unknown").value_counts().head(10), "Cases"),
        "",
        f"![Regional cases]({figures['regional_cases']})",
        "",
        "The largest number of known regional records appears in Gyeongsangbuk-do, the capital area, and Daegu. "
        "However, most records have missing region values, so regional conclusions should focus on the known subset.",
        "",
        "### Infection Spread",
        "",
        make_markdown_table(df["infection_reason"].fillna("Unknown").value_counts().head(10), "Cases"),
        "",
        f"![Infection sources]({figures['infection_sources']})",
        "",
        "Known infection sources show local patient contact and visits to Daegu as prominent early spread signals. "
        "Travel-related reasons such as visits to Wuhan, Thailand, China, Vietnam, and Israel also appear in the early cases.",
        "",
        "### Timeline and Recovery",
        "",
        f"- Released cases with computable recovery duration: **{len(released):,}**.",
        f"- Mean recovery duration: **{released['recovery_duration'].mean():.1f} days**.",
        f"- Median recovery duration: **{released['recovery_duration'].median():.1f} days**.",
        f"- Recovery duration range: **{released['recovery_duration'].min():.0f} to {released['recovery_duration'].max():.0f} days**.",
        f"- Isolated cases remaining in the dataset: **{len(isolated):,}**.",
        f"- Deceased cases: **{len(deceased):,}**.",
        "",
        f"![Daily trend]({figures['daily_trend']})",
        "",
        f"![Recovery duration]({figures['recovery_duration']})",
        "",
        "Recovery-duration analysis is limited to released patients because isolated and deceased cases do not have a valid release date.",
        "",
        "## Correlation Analysis",
        "",
    ]

    corr_columns = ["age", "contact_number", "infection_order", "recovery_duration"]
    corr = df[corr_columns].corr(numeric_only=True)["recovery_duration"].drop("recovery_duration").dropna()
    if corr.empty:
        lines.append("There are not enough complete numeric records to calculate reliable correlations with recovery duration.")
    else:
        lines.append(make_markdown_table(corr.round(3), "Correlation with recovery duration"))
        lines.append("")
        lines.append(
            "These correlations are exploratory because the recovery sample is small and several candidate predictors are missing for most records."
        )

    lines.extend(["", "## Linear Regression Model", ""])

    if model_result["available"]:
        coeff_table = model_result["top_coefficients"].round(3).rename("Coefficient")
        lines.extend(
            [
                f"- Model sample: **{model_result['n_rows']}** released cases with engineered target values.",
                f"- Train/test split: **{model_result['train_rows']} train** and **{model_result['test_rows']} test** rows.",
                f"- Mean absolute error: **{model_result['mae']:.2f} days**.",
                f"- R-squared: **{model_result['r2']:.3f}**.",
                "",
                "Largest absolute coefficients:",
                "",
                make_markdown_table(coeff_table, "Coefficient"),
                "",
                "The regression is included as an optional analytical extension. Because only 28 released cases have recovery duration, "
                "its coefficients should be treated as directional exploration rather than deployment-ready prediction.",
            ]
        )
    else:
        lines.append(str(model_result["reason"]))

    lines.extend(
        [
            "",
            "## Public Health Insights",
            "",
            "1. **Early records are dominated by active isolated cases.** Most patients had not yet reached release or death outcomes at the time captured by this dataset.",
            "2. **Known infection pathways point to contact tracing value.** Contact with existing patients is the strongest named infection reason in the known subset.",
            "3. **Regional surveillance should prioritize known hotspots while improving completeness.** Gyeongsangbuk-do, capital area, and Daegu stand out in known regional records, but missing region values reduce certainty.",
            "4. **Recovery among released cases usually took about two weeks.** The observed median recovery duration is roughly 16 days from confirmation to release.",
            "5. **Better demographic and exposure capture would improve modeling.** Sparse age, contact number, infection order, and region values constrain the strength of regression analysis.",
            "",
            "## Recommendations",
            "",
            "- Strengthen contact tracing around confirmed-patient exposure chains.",
            "- Improve completeness of region, birth year, sex, infection reason, and contact number fields during early case intake.",
            "- Use recovery-duration monitoring to plan isolation-bed capacity, but update estimates as more released cases become available.",
            "- Treat the linear regression output as exploratory until the released-case sample is much larger.",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = clean_patient_data(DATA_PATH)
    figures = create_figures(df)
    model_result = build_model(df)
    write_report(df, figures, model_result)
    print(f"Analysis complete: {REPORT_PATH}")
    print(f"Figures saved in: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
