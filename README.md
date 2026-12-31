# IFRS 9 PD and LGD Models Framework for Low-Default Portfolios via Bayesian Migration Matrix and Frye-Jacobs LGD

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-Statistical%20Modeling-red?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository implements a **migration matrix-based Probability of Default (PD)** model and a **systematic Loss Given Default (LGD)** model for **low-default portfolios** aligned with IFRS 9 Expected Credit Loss (ECL) requirements. Low-default portfolios, such as rated corporates, financial institutions and debt issuers, have too few internal defaults for the cohort method to produce stable estimates. The model combines scarce local rating transitions with a large external Transition Probability Matrix (TPM) by the **Bayesian method**, links it to macroeconomic variables through a **Cycle Factor (CF)** regression, and converts it into a **point-in-time (PiT) lifetime PD** term structure with the **Vasicek single-factor model**. LGD is linked to the same credit cycle with the **Frye-Jacobs LGD function**.

<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD and Model for low default ตั้งแต่ต้นจนจบ" src="images/overview.jpg" />
</p>

## Overview
This project implements a **Low-Default PD and LGD Model** designed to support IFRS 9 ECL calculation. Local rating data are sparse: most transitions concentrate in a few grades, many cells of the observed matrix are zero, and default rates of the sub-investment grades rest on a handful of issuers. The model uses the S&P Global TPM as prior information, lets the local data decide how much weight the prior receives, and adjusts the result into a proper Markov TPM. The resulting through-the-cycle (TTC) TPM is then shifted with a forward-looking cycle factor and chained over the lifetime horizon. LGD is derived from the PiT default rate and an expected LGD by seniority, so PD and LGD respond to the same economic conditions.

The implementation emphasises:
- Data-driven weighting between external and internal information, without expert overlay
- Strict ordering of default probabilities across rating grades
- A theoretically consistent Markov TPM with positive probabilities for every non-default transition
- Rating-specific asset correlation and threshold-based PiT shift of the whole migration matrix
- Forward-looking LGD without any parameter fitted to scarce LGD data
- Vectorised numerical computation for transparency, validation and reproducibility

The resulting PD and LGD term structures can be directly used in Stage 1 and Stage 2 ECL calculation. The project is intended to serve as a practical reference implementation for credit risk practitioners, model developers, and validators.

> Credit: the Bayesian TPM method follows Anya Khanthavit (2011), "Determining the transition probability matrix of credit ratings of Thai debt instruments by the Bayesian method", Journal of Business Administration, Thammasat University. The LGD function follows Jon Frye and Michael Jacobs (2012), "Credit loss and systematic loss given default", Journal of Credit Risk, and Jon Frye (2013), "Loss given default as a function of the default rate".

## Project Structure
```
pd_lgd_low_default/
├── model/                                        #Trained model and parameters (pkl.)
│   ├── cf_fwl_model.pkl
│   └── pit_lifetime_tpm.pkl
├── notebooks/
│   ├── 01_bayesian_tpm_unbias.ipynb
│   ├── 02_cf_regression_model.ipynb
│   ├── 03_vasicek_lifetime_carlibration.ipynb
│   └── 04_frye_jacobs_lgd.ipynb
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── bayesian_tpm.py
│   ├── regression_model.py
│   ├── stats_testing.py
│   ├── vasicek_lifetime.py
│   ├── frye_jacobs_lgd.py
│   └── plot_function.py
├── data/
│   ├── processed/
│   │   ├── final_tpm_weighted.parquet
│   │   ├── final_tpm_diagonal.parquet
│   │   ├── mev_transformed.parquet
│   │   ├── mev_sign_transformed.parquet
│   │   ├── cf_standardized_params.parquet
│   │   ├── cf_candidate_models.parquet
│   │   ├── lifetime_pd_pit.parquet
│   │   ├── lifetime_pd_ttc.parquet
│   │   └── lgd_term_structure.parquet
│   └── raw/
│       ├── sp_rating.csv                         #S&P Global TPM (%), used as the prior
│       ├── tris_count.csv                        #TRIS rating transition counts, used as the sample
│       ├── npl_ratio.csv                         #NPL ratio by segment of financial institutions
│       └── mev_data.csv                          #Macroeconomic variables
├── images/
├── requirements.txt
└── README.md
```

## Project Details
### 1. PD Model

<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD and Model for low default ตั้งแต่ต้นจนจบ" src="images/pd_overview.jpg" />
</p>

#### 1.1 Unbias Model
##### 1.1.1 Input Data
**Prior and Sample:** The S&P Global one-year TPM is used as the prior. The sample is the TRIS rating transition counts of 626 observations across 8 states (AAA, AA, A, BBB, BB, B, CCC/C and Default). The sample is concentrated in A and BBB, while BB, B and CCC/C have only 13, 2 and 1 observations, so the cohort method alone would produce unstable and non-monotonic default rates.

<div align="center">

| Rating | AAA | AA | A | BBB | BB | B | CCC/C |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Observations | 13 | 72 | 265 | 260 | 13 | 2 | 1 |
| Defaults | 0 | 1 | 1 | 8 | 2 | 1 | 1 |

</div>

<p align="center">
<img width="790" height="690" alt="S&P Global prior TPM" src="images/tpm_sp_prior.png" />
</p>

##### 1.1.2 Empirical Bayes Prior Weight
**Dirichlet-Multinomial Model:** Each row $i$ of the TPM is modelled as a multinomial distribution with a Dirichlet prior centred on the S&P row $\alpha_i$. The prior weight $M_i$ acts as a number of pseudo-observations drawn from S&P. It is chosen to maximise the marginal likelihood of the observed counts $n_{ij}$, with $N_i = \sum_j n_{ij}$:

```math
\ln L(M_i) = \sum_{j} \left[ \ln\Gamma(n_{ij} + M_i \alpha_{ij}) - \ln\Gamma(M_i \alpha_{ij}) \right] + \ln\Gamma(M_i) - \ln\Gamma(N_i + M_i)
```

Rows are solved sequentially from AAA downwards under the constraint that the posterior P(Default) of each grade is strictly greater than that of the better grade.

<div align="center">

| Rating | Observations | $M^{\ast}$ | Prior weight | Posterior PD |
|:---:|:---:|:---:|:---:|:---:|
| AAA | 13 | 22 | 62.86% | 0.00% |
| AA | 72 | $\to \infty$ | 100.00% | 0.02% |
| A | 265 | 146 | 35.52% | 0.27% |
| BBB | 260 | 76 | 22.62% | 2.44% |
| BB | 13 | 15 | 53.57% | 7.71% |
| B | 2 | 35 | 94.59% | 7.74% |
| CCC/C | 1 | $\to \infty$ | 100.00% | 32.03% |

</div>

> Note: When the local data agree with the prior, the marginal likelihood keeps rising with $M$ and the exact value of $M^{\ast}$ is not identified. It is reported as $M^{\ast} \to \infty$, meaning the posterior equals the prior.

##### 1.1.3 Posterior TPM
**Posterior Mean:** The posterior mean of the Dirichlet is a weighted average of the S&P row and the observed proportions, with weight $M^{\ast}_i / (M^{\ast}_i + N_i)$ on the prior:

```math
\pi^{\ast}_{ij} = \frac{M^{\ast}_i \, \alpha_{ij} + n_{ij}}{M^{\ast}_i + N_i} = \frac{M^{\ast}_i}{M^{\ast}_i + N_i} \, \alpha_{ij} + \frac{N_i}{M^{\ast}_i + N_i} \, \frac{n_{ij}}{N_i}
```

##### 1.1.4 Generator Matrix Adjustment
**Embedding Problem:** A one-year TPM $P$ and its generator matrix $Q$ are linked by $Q = \ln(P)$ and $P = \exp(Q)$. $Q$ is an exact generator when $q_{ij} \ge 0$ for $i \ne j$ and $\sum_j q_{ij} = 0$. The posterior still contains zero cells, so its generator has negative off-diagonal entries and does not describe a valid Markov process. Two adjustments restore an exact generator, both starting from $q^{\ast}_{ij} = \max(q_{ij}, 0)$ for $i \ne j$.

**Weighted Adjustment** spreads the correction over all non-zero entries in proportion to their size:

```math
q^{WA}_{ij} = q^{\ast}_{ij} - \lvert q^{\ast}_{ij} \rvert \, \frac{\sum_s q^{\ast}_{is}}{\sum_s \lvert q^{\ast}_{is} \rvert}
```

**Diagonal Adjustment** puts the whole correction on the diagonal:

```math
q^{DA}_{ij} = q^{\ast}_{ij} \quad (i \ne j), \qquad q^{DA}_{ii} = -\sum_{s \ne i} q^{\ast}_{is}
```

##### 1.1.5 Final TPM
**Unbias TPM:** The final TPM is $P = \exp(Q)$ from the adjusted generator. Every entry of the non-default rows becomes positive, so multi-step paths such as AAA to Default within one year receive a small probability. Both final TPMs satisfy the theoretical properties: all probabilities positive, rows sum to one, the diagonal is the largest entry of each row, and P(Default) strictly increases as the rating worsens. The TPM from the weighted adjustment is used as the TTC TPM in the following steps.

<p align="center">
<img width="790" height="690" alt="Final TPM - weighted adjustment" src="images/tpm_final_weighted.png" />
</p>

#### 1.2 Forward-looking Model
The forward-looking model follows the same process as the cohort PD model: MEV transformation, univariate analysis, variable clustering, all possible combinations, multiple linear regression with the statistical tests, and back-testing. The full description is in [pd_cohort_model](https://github.com/naenumtou/pd_cohort_model). This section only covers what differs for the low-default portfolio.

##### 1.2.1 Dependent Variable
**Cycle Factor (CF):** The rated portfolio has too few defaults to build a default rate time series. The quarterly NPL ratio of foreign bank branches in Thailand (Segment `ForeignBanks`) is used as a proxy of the default rate, because its level (below 0.15% from 2013 to 2019) is consistent with a low-default portfolio. The NPL ratio is a stock measure rather than a flow of new defaults. The default rate is mapped to the standard normal scale and standardized over the modelling window from 2013Q1 to 2019Q4 (28 observations):

```math
CF_t = \Phi^{-1}(DR_t), \qquad CF'_t = \frac{CF_t - \overline{CF}}{s_{CF}}
```

The MEVs are standardized in the same way, so the regression has no intercept. The means and standard deviations come from the modelling window only and are reused for forecasting.

```math
CF'_t = \sum_{k} \beta_k \, X'_{k,t} + \varepsilon_t, \qquad \widehat{DR}_t = \Phi\left(\widehat{CF'}_t \cdot s_{CF} + \overline{CF}\right)
```

##### 1.2.2 Model Selection
```
[Univariate analysis]
Number of passed variables: 217

[Multivariate analysis]
Number of clusters: 11
Number of passed variables: 42

[Possible combinations]
Combinations by size: {1: 42, 2: 684, 3: 5706}
Total combinations: 6432

Models passing the hard criteria: 25
Candidate models: 8
```

The selection criteria are the same as the cohort PD model (including the Engle-Granger cointegration test for residual stationarity and exceed rate of at most 25%), except that the breach rate threshold is 35%. With 28 quarterly observations, the out-of-sample back-testing uses a training window of 14 quarters that rolls forward by 1 quarter, and each round tests the next 4 quarters (11 rounds).

`MODEL_712` is selected. Both coefficients follow the expected sign, and the model passes the selection criteria with HAC (Newey-West) p-values because the Durbin-Watson statistic is below 1.

<div align="center">

| Variable | Coefficient | HAC p-value | VIF |
|:---:|:---:|:---:|:---:|
| GDP_MA12M | -0.7330 | 0.0000 | 1.8987 |
| LAB_MA12M | -0.2895 | 0.0024 | 1.8987 |

| Adj. R-Square | Normality | Heteroscedasticity | Durbin-Watson | Stationary | Exceed rate | Breach rate |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 90.63% | 0.0865 | 0.0614 | 0.9080 | 0.0927 | 0.00% | 27.27% |

</div>

<p align="center">
<img width="1000" height="500" alt="Back-testing MODEL_712" src="images/cf_backtest.png" />
</p>

> Note: MODEL_712 is selected from the candidate models for illustration. No expert input in this model.

#### 1.3 Lifetime Model
##### 1.3.1 Asset Correlation
**Basel Correlation:** The asset correlation follows the Basel formula for corporate, sovereign and bank exposures, so each rating has its own $\rho_i$ from its TTC PD. Low-PD ratings move more with the economy and receive a correlation close to 24%.

```math
\rho_i = 0.12\, w_i + 0.24\,(1 - w_i), \qquad w_i = \frac{1 - e^{-50\, PD_{TTC,i}}}{1 - e^{-50}}
```

<div align="center">

| Rating | AAA | AA | A | BBB | BB | B | CCC/C |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| PD TTC | 0.01% | 0.03% | 0.27% | 2.43% | 7.65% | 7.71% | 32.02% |
| $\rho$ | 23.93% | 23.84% | 22.47% | 15.55% | 12.26% | 12.25% | 12.00% |

</div>

##### 1.3.2 Conditional PiT Migration Matrix
**Vasicek Single-Factor Model:** For a starting rating $i$, the probability of ending in rating $j$ or worse is shifted by the forecast cycle factor $CF'_t$. The sign is positive because $CF'$ rises with the default rate:

```math
P^{PiT}_t(i, \ge j) = \Phi\left(\frac{\Phi^{-1}\big(P^{TTC}(i, \ge j)\big) + \sqrt{\rho_i}\, CF'_t}{\sqrt{1-\rho_i}}\right)
```

For the Default column this is the PiT PD:

```math
PD_{PiT,i} = \Phi\left(\frac{\Phi^{-1}(PD_{TTC,i}) + \sqrt{\rho_i}\, CF'_t}{\sqrt{1-\rho_i}}\right)
```

Shifting every threshold of the row keeps the row summing to one and moves downgrades in the same direction as defaults. The quarterly forecasts of $CF'$ are averaged per calendar year to match the one-year TPM.

```
Forecasting CF'
Year 1: -0.3160
Year 2:  0.1367
```

<p align="center">
<img width="790" height="690" alt="PiT TPM - Year 1" src="images/pit_tpm_year1.png" />
</p>

##### 1.3.3 Lifetime PD Term Structure
**Matrix Multiplication with Mean Reversion:** The cumulative TPM over $h$ years is obtained by chaining the yearly TPMs. The PiT TPM is used within the forecast horizon, and the TTC TPM afterwards because the average of the PiT TPM over all cycle factors is the TTC TPM (Mean reversion). The Default column of $\mathbf{P}(h)$ gives the cumulative PD of each starting rating.

```math
\mathbf{P}(h) = \prod_{t=1}^{h} \mathbf{P}_t, \qquad \mathbf{P}_t = \begin{cases} \mathbf{P}^{PiT}_t & t \le 2 \\ \mathbf{P}^{TTC} & t > 2 \end{cases}
```

<div align="center">

| Rating | Year 1 PiT | Year 1 TTC | Year 2 PiT | Year 2 TTC | Year 5 PiT | Year 5 TTC | Year 10 PiT | Year 10 TTC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AAA | 0.00% | 0.01% | 0.00% | 0.04% | 0.15% | 0.27% | 0.98% | 1.22% |
| AA | 0.00% | 0.03% | 0.02% | 0.10% | 0.40% | 0.65% | 2.07% | 2.54% |
| A | 0.04% | 0.27% | 0.18% | 0.64% | 1.52% | 2.19% | 5.04% | 5.94% |
| BBB | 1.13% | 2.43% | 2.96% | 4.87% | 10.11% | 11.96% | 20.74% | 22.39% |
| BB | 5.01% | 7.65% | 11.19% | 14.27% | 27.40% | 29.78% | 44.73% | 46.41% |
| B | 5.06% | 7.71% | 13.31% | 16.59% | 37.87% | 40.24% | 62.57% | 63.76% |
| CCC/C | 26.94% | 32.02% | 46.18% | 49.69% | 70.19% | 71.64% | 83.19% | 83.80% |

</div>

<p align="center">
<img width="1769" height="680" alt="Lifetime PD term structure" src="images/lifetime_pd.png" />
</p>

> Note: The TTC TPM comes from rated Thai issuers while the cycle factor comes from foreign bank branches in Thailand, so the approach assumes that both follow the same credit cycle.

### 2. LGD Model

<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD and Model for low default ตั้งแต่ต้นจนจบ" src="images/lgd_overview.jpg" />
</p>

#### 2.1 Expected LGD by Seniority
**External Benchmark:** A low-default portfolio has too few defaults and recoveries to estimate LGD internally. The long-run expected LGD (ELGD) is taken from the S&P LossStats recovery study (April 2017), which reports the average discounted ultimate recovery of bonds by seniority. Discounted ultimate recovery is consistent with the workout LGD concept of IFRS 9.

<div align="center">

| Seniority | Recovery | ELGD |
|:---:|:---:|:---:|
| Senior secured | 64.00% | 36.00% |
| Senior unsecured | 49.00% | 51.00% |
| Subordinated | 32.00% | 68.00% |
| Junior subordinated | 18.00% | 82.00% |

</div>

> Note: The benchmark comes mainly from North American defaults. Insolvency law and workout periods in Thailand differ, so it is used as an external benchmark rather than internal experience.

#### 2.2 LGD Function
**Frye-Jacobs LGD Function:** The default rate and the loss rate follow comonotonic Vasicek distributions with the same asset correlation. With expected loss $EL = PD \cdot ELGD$, the conditionally expected LGD (cLGD) is a function of the conditionally expected default rate (cDR):

```math
cLGD = \frac{\Phi\left[\Phi^{-1}(cDR) - k\right]}{cDR}, \qquad k = \frac{\Phi^{-1}(PD) - \Phi^{-1}(PD \cdot ELGD)}{\sqrt{1-\rho}}
```

The LGD risk index $k$ is fully determined by the TTC PD, the asset correlation $\rho$ of the PD model and ELGD, so no parameter is fitted to LGD data. A larger $k$ means a lower LGD for a given default rate.

<div align="center">

| Rating | Senior secured | Senior unsecured | Subordinated | Junior subordinated |
|:---:|:---:|:---:|:---:|:---:|
| AAA | 0.2893 | 0.1926 | 0.1112 | 0.0576 |
| AA | 0.3042 | 0.2027 | 0.1172 | 0.0607 |
| A | 0.3598 | 0.2408 | 0.1397 | 0.0725 |
| BBB | 0.4398 | 0.2968 | 0.1735 | 0.0906 |
| BB | 0.5223 | 0.3558 | 0.2099 | 0.1102 |
| B | 0.5231 | 0.3563 | 0.2102 | 0.1104 |
| CCC/C | 0.7802 | 0.5478 | 0.3334 | 0.1794 |

</div>

<p align="center">
<img width="990" height="590" alt="LGD function - BBB" src="images/lgd_function_bbb.png" />
</p>

#### 2.3 LGD Term Structure
**Conditional LGD with Mean Reversion:** The conditional default rate of year $t$ is the Default column of the PiT TPM of that year. Within the forecast horizon the LGD is cLGD at that default rate. After the horizon the LGD reverts to ELGD, the default-weighted average of cLGD over the cycle, consistent with the use of the TTC TPM for PD.

```math
LGD_{i,t} = \begin{cases} cLGD\big(cDR_{i,t}\big) & t \le 2 \\ ELGD & t > 2 \end{cases}
```

<div align="center">

| Rating | Year 1 Secured | Year 2 Secured | Year 1 Unsecured | Year 2 Unsecured | Year 1 Subordinated | Year 2 Subordinated | Year 1 Junior sub. | Year 2 Junior sub. |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AAA | 25.28% | 27.13% | 40.40% | 42.34% | 59.50% | 61.13% | 76.55% | 77.63% |
| AA | 25.30% | 27.24% | 40.42% | 42.45% | 59.52% | 61.23% | 76.57% | 77.70% |
| A | 25.88% | 28.10% | 41.02% | 43.35% | 60.03% | 61.97% | 76.90% | 78.18% |
| BBB | 28.89% | 31.21% | 44.10% | 46.46% | 62.57% | 64.49% | 78.56% | 79.81% |
| BB | 30.24% | 32.67% | 45.45% | 47.89% | 63.65% | 65.63% | 79.26% | 80.54% |
| B | 30.24% | 32.67% | 45.45% | 47.90% | 63.65% | 65.64% | 79.26% | 80.54% |
| CCC/C | 30.27% | 33.55% | 45.49% | 48.83% | 63.68% | 66.44% | 79.28% | 81.08% |

</div>

From year 3 the LGD equals ELGD of each seniority. Year 1 ($CF' < 0$) gives lower LGD than year 2 ($CF' > 0$), in the same direction as PD.

> Note: At $cDR = PD_{TTC}$ the LGD function gives a value below ELGD, because defaults cluster in bad years where LGD is also high.

## License
MIT · Built for learning purposes
