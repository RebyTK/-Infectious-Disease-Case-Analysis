# Infectious Disease Case Analysis

## Project Context

HealthGuard Analytics Pvt. Ltd. is analyzing early COVID-19 case data for a public health authority. The goal is to understand who was infected, how infections spread, which regions were affected, how long recovery took, and whether available patient-level factors help explain recovery duration.

## Dataset Overview

- Records analyzed: **4,212** patient-level cases.
- Date range: **2020-01-20** to **2020-03-01**.
- Outcomes: **4,171 isolated**, **28 released**, and **13 deceased**.
- Known sex values: **318** (7.5% of records).
- Known age values: **292** (6.9% of records).
- Known region values: **305** (7.2% of records).
- Known infection reason values: **130** (3.1% of records).

The dataset is useful for early outbreak trend analysis, but demographic, exposure, and release-date fields are sparse. Findings based on those fields should be interpreted as known-case patterns, not full-population estimates.

## Descriptive Statistics

### Outcome Distribution

| state | Cases |
| --- | ---: |
| isolated | 4,171 |
| released | 28 |
| deceased | 13 |

### Demographic Patterns

- Among records with known sex, female cases account for **163** cases and male cases account for **155** cases.
- Known patient ages range from **2** to **83** years, with a median of **48** years.
- Most records are from **Korea**, indicating the dataset mainly captures Korea's early outbreak records.

![Gender distribution](figures/gender_distribution.png)

![Age distribution](figures/age_distribution.png)

### Regional Impact

| region | Cases |
| --- | ---: |
| Unknown | 3,907 |
| Gyeongsangbuk-do | 119 |
| capital area | 109 |
| Daegu | 34 |
| Gwangju | 10 |
| Daejeon | 10 |
| Gangwon-do | 5 |
| filtered at airport | 4 |
| Jeollabuk-do | 4 |
| Jeju-do | 2 |

![Regional cases](figures/regional_cases.png)

The largest number of known regional records appears in Gyeongsangbuk-do, the capital area, and Daegu. However, most records have missing region values, so regional conclusions should focus on the known subset.

### Infection Spread

| infection_reason | Cases |
| --- | ---: |
| Unknown | 4,082 |
| contact with patient | 66 |
| visit to Daegu | 40 |
| visit to Wuhan | 8 |
| pilgrimage to Israel | 6 |
| residence in Wuhan | 2 |
| visit to Thailand | 2 |
| contact with patient in Singapore | 2 |
| contact with patient in Japan | 1 |
| visit to China | 1 |

![Infection sources](figures/infection_sources.png)

Known infection sources show local patient contact and visits to Daegu as prominent early spread signals. Travel-related reasons such as visits to Wuhan, Thailand, China, Vietnam, and Israel also appear in the early cases.

### Timeline and Recovery

- Released cases with computable recovery duration: **28**.
- Mean recovery duration: **15.1 days**.
- Median recovery duration: **16.0 days**.
- Recovery duration range: **7 to 24 days**.
- Isolated cases remaining in the dataset: **4,171**.
- Deceased cases: **13**.

![Daily trend](figures/daily_confirmed_released_trend.png)

![Recovery duration](figures/recovery_duration_by_age_group.png)

Recovery-duration analysis is limited to released patients because isolated and deceased cases do not have a valid release date.

## Correlation Analysis

| Category | Correlation with recovery duration |
| --- | ---: |
| age | -0.076 |
| contact_number | -0.244 |
| infection_order | 0.018 |

These correlations are exploratory because the recovery sample is small and several candidate predictors are missing for most records.

## Linear Regression Model

- Model sample: **28** released cases with engineered target values.
- Train/test split: **21 train** and **7 test** rows.
- Mean absolute error: **11.93 days**.
- R-squared: **-8.496**.

Largest absolute coefficients:

| Category | Coefficient |
| --- | ---: |
| cat__infection_reason_contact with patient in Singapore | -18.038 |
| cat__infection_reason_visit to Thailand | 12.084 |
| cat__region_Jeollabuk-do | 9.346 |
| cat__region_Gyeongsangbuk-do | -8.367 |
| cat__infection_reason_contact with patient in Japan | 6.276 |
| cat__country_China | -6.017 |
| cat__country_Korea | 6.017 |
| cat__region_Gwangju | -5.239 |

The regression is included as an optional analytical extension. Because only 28 released cases have recovery duration, its coefficients should be treated as directional exploration rather than deployment-ready prediction.

## Public Health Insights

1. **Early records are dominated by active isolated cases.** Most patients had not yet reached release or death outcomes at the time captured by this dataset.
2. **Known infection pathways point to contact tracing value.** Contact with existing patients is the strongest named infection reason in the known subset.
3. **Regional surveillance should prioritize known hotspots while improving completeness.** Gyeongsangbuk-do, capital area, and Daegu stand out in known regional records, but missing region values reduce certainty.
4. **Recovery among released cases usually took about two weeks.** The observed median recovery duration is roughly 16 days from confirmation to release.
5. **Better demographic and exposure capture would improve modeling.** Sparse age, contact number, infection order, and region values constrain the strength of regression analysis.

## Recommendations

- Strengthen contact tracing around confirmed-patient exposure chains.
- Improve completeness of region, birth year, sex, infection reason, and contact number fields during early case intake.
- Use recovery-duration monitoring to plan isolation-bed capacity, but update estimates as more released cases become available.
- Treat the linear regression output as exploratory until the released-case sample is much larger.