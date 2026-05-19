# Infectious Disease Case Analysis

This project analyzes the provided `patient.csv` dataset according to the minor-project PDF brief:

- exploratory data analysis
- descriptive statistics
- gender, age, region, infection-source, and recovery visualizations
- recovery-duration feature engineering
- exploratory linear regression for recovery time

## Project Structure

```text
.
├── data/
│   └── patient.csv
├── outputs/
│   ├── figures/
│   └── infectious_disease_case_analysis.md
├── infectious_disease_analysis.py
└── README.md
```

## How to Run

```bash
python infectious_disease_analysis.py
```

The script regenerates the Markdown report and all figures under `outputs/`.

## Notes

Many demographic, regional, infection-source, and exposure fields are missing in the dataset. The report calls this out directly so the conclusions are framed as early outbreak insights from available records rather than complete population estimates.
