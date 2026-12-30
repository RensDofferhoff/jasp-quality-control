# Methods Card: Design of Experiments (DoE)

> **Tier 2 Analysis Specification** — Documents the factorial and response surface design generators, alias structures, coded-unit rank-revealing OLS ANOVA, Lenth screening, contour/surface diagnostics, Derringer–Suich multi-response desirability optimization, QML option mappings, and reference comparisons for all three DoE analyses in `jasp-quality-control`.

- **Analysis ID(s):** `doeFactorial`, `doeResponseSurfaceMethodology`, `doeAnalysis`
- **Source:** `python/modules/jasp-quality-control/src/jasp_quality_control/doe.py`, `_common.py`
- **Core Packages & Tier 1 Chapters:** `jasp_stats` (`qr_independent_cols`, `sum_contrast_matrix`, `safe_corrcoef_matrix`), `jasp_graphs` (`histogram_bin_edges`, `decode_label`); see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03: Linear Models, GLMs, LMMs & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspQualityControl` + `FrF2`, `rsm`, `car` (`Anova`), `stats` (`lm`, `step`, `optim`), `desirability`

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Two-Level Full/Fractional Factorial & General Factorial Designs (`doeFactorial`)

Implemented in `_generate_factorial_design_step` (`doe.py`):

- **Base $2^{k - p}$ design matrix (`_build_two_level_matrix`):** For $N_{\mathrm{runs}} = 2^k$ runs and $m = k + p$ two-level factors ($x_{ij} \in \lbrace -1, +1 \rbrace$), the first $k$ base columns follow Yates standard order ($x_{ij} = +1$ if bit $j$ of row $i$ is $1$, else $-1$). The $p$ added columns are products $x_{i, k + r} = s_r \prod_{j \in G_r} x_{ij}$ defined by:
  - **Minimum-aberration catalog (`_FRF2_MA_CATALOG`):** Exact Chen–Sun–Wu / `FrF2` minimum-aberration generator words for $3 \le m \le 12$ and $N_{\mathrm{runs}} \in \lbrace 4, 8, 16, 32, 64, 128 \rbrace$, with positional codes `A..H, J..Z, a..h, j..z` (omitting `I`/`i`) for $m \le 50$ and `F1..Fm` otherwise. For $m > 12$, falls back to odd-weight masks ($\ge 3$), then even-weight ($\ge 4$), then pairs.
  - **Custom generators (`_parse_custom_generators`):** Accepts $p$ signed words (either all with `LHS=RHS` naming the final $p$ factors or all RHS-only).
- **Blocking (`_choose_block_generators`):** Partitions $2^k$ runs into $B = 2^q$ blocks ($q \in \lbrace 1, 2, 3 \rbrace$) using $q$ independent $\mathrm{GF}(2)^k$ contrasts. Higher-order mode (`higherOrder2/4/8`) searches for the $q$ dimensional subspace minimizing confounded main effects, confounded 2FI slots, and total confounded 2FIs (maximizing lowest confounded order); legacy mode (`2/4/8`) selects low-weight non-main contrasts first.
- **Split-plot (`factorialTypeSplit`):** Groups runs by the first $n_{\mathrm{htc}} \in \lbrace 1, 2, 3 \rbrace$ hard-to-change factors, randomizes whole-plot order, and randomizes subplot runs within each whole plot.
- **General full factorial (`generalFullFactorial`):** Full Cartesian product of multi-level factors in Yates order (first factor varying fastest), randomized within each replicate.
- **Alias structure (`_compute_two_level_aliases`):** Hashes canonicalized contrast vectors for all main effects, 2FIs, and within-block constant contrasts (up to $200{,}000$ contrast evaluations) to report `Blocks = ...`, main-effect alias chains, and 2FI alias chains.

### 1.2 Response Surface Designs (`doeResponseSurfaceMethodology`)

Implemented in `_generate_rsm_design_step`:

- **Central Composite Design (CCD, $2 \le k \le 10$):** Stacks $2^k$ cube points ($\pm 1$), $n_{\mathrm{cube}}$ centerpoints ($0$), $2k$ axial points ($\pm \alpha e_j$), and $n_{\mathrm{axial}}$ axial centerpoints ($0$). The axial distance $\alpha$ (`_rsm_compute_alpha`) is:

```math
\alpha_{\mathrm{rot}} = 2^{(k - p) / 4}, \qquad
\alpha_{\mathrm{orth}} = \sqrt{\frac{(2k + n_{\mathrm{axial}})\, 2^{k - p}}{2\left(2^{k - p} + n_{\mathrm{cube}}\right)}}, \qquad
\alpha_{\mathrm{face}} = 1 \tag{1.1}
```

or user-specified `customAlphaValue`.
- **Box–Behnken Design (BBD, $k \in \lbrace 3, 4, 5, 6, 7, 9, 10 \rbrace$; $k = 8$ unsupported):** Uses exact BIBD/PBIBD incidence structures (`_BBD_STRUCTURES`), producing $3$ orthogonal blocks for $k = 4$, $2$ orthogonal blocks for $k = 5$, and $1$ block otherwise, with $n_0$ centerpoints per block.
- **Discrete factors & uncoded decoding:** Expands the base RSM design over the full Cartesian product of discrete factor levels (first factor fastest), randomizing runs within blocks when blocked. Uncoded continuous values map via $x_j = x_{\mathrm{coded}, j}\frac{\mathrm{high}_j - \mathrm{low}_j}{2} + \frac{\mathrm{high}_j + \mathrm{low}_j}{2}$.

### 1.3 Coded-Unit OLS, Aliasing, Stepwise Selection & ANOVA (`doeAnalysis`)

Implemented in `_fit_single_response_step`, `_fit_ols_from_matrix`, `_stepwise_select`, and `_compute_anova_table`:

- **Factor coding:** Continuous factors and 2-level discrete factors are coded to $[-1, +1]$ via:

```math
x_{\mathrm{coded}} = \frac{2(x - x_{\mathrm{low}})}{x_{\mathrm{high}} - x_{\mathrm{low}}} - 1 \tag{1.2}
```

using automatic observed min/max (or first/last factor level) or manual `codeFactorsManualTable` bounds. Multi-level discrete factors ($L > 2$) and blocks always use sum-to-zero contrasts (`jasp_stats.sum_contrast_matrix`).
- **Rank-revealing OLS & aliasing:** Identifies linearly independent columns left-to-right via `jasp_stats.qr_independent_cols(X, tol = 1e-7)`, solves the reduced QR factorization $X_k = Q R$, computes $\hat{\beta}_k = R^{-1} Q^\top y$, $(X_k^\top X_k)^{-1} = R^{-1} R^{-\top}$, leverages $h_{ii} = \lVert q_i \rVert_2^2$, and tests estimability via SVD null-space projection (`_is_estimable_rows`). Fully aliased terms are removed with their linear alias partners identified on the coded matrix (`_aliased_with_partners`), followed by a strict hierarchy check (`_missing_lower_terms`) and coded/uncoded column-space equivalence check (`_same_column_space`).
- **Model summary & effects:**

```math
S = \sqrt{\frac{\mathrm{RSS}}{\mathrm{df}_{\mathrm{res}}}}, \qquad
R^2_{\mathrm{adj}} = \max\!\left(0,\, 1 - (1 - R^2)\frac{n - 1}{\mathrm{df}_{\mathrm{res}}}\right), \qquad
R^2_{\mathrm{pred}} = \max\!\left(0,\, 1 - \frac{\sum_{i=1}^n \bigl(e_i / (1 - h_{ii})\bigr)^2}{\mathrm{TSS}}\right) \tag{1.3}
```

For 2-level discrete and coded continuous linear/interaction terms, $\mathrm{Effect}_j = 2\hat{\beta}_j$ and $\mathrm{SE}(\mathrm{Effect}_j) = 2 \mathrm{SE}(\hat{\beta}_j)$. Variance inflation factors (`_compute_vif`) are diagonal entries of $R_{XX}^{-1}$ over non-aliased non-intercept columns (`jasp_stats.safe_corrcoef_matrix`).
- **Stepwise AIC selection (`_stepwise_select`):** Evaluates R's `extractAIC` criterion $\mathrm{AIC} = n \ln(\mathrm{RSS}/n) + 2 \cdot \mathrm{rank}$ in coded units (`forward`, `backward`, or `both`), strictly respecting interaction hierarchy during candidate drops/additions and enforcing squared-term marginality afterward.
- **Type I / II / III ANOVA & Lack-of-Fit:** Always evaluated in coded units via QR residual sums of squares:
  - Type I: sequential reduction as terms enter in model order (forced when saturated, $\mathrm{df}_{\mathrm{res}} = 0$).
  - Type II: partial SS adjusting for all terms not containing the target term (automatic fallback when Type III is requested under aliasing).
  - Type III: marginal SS removing each term (or term group: Block, Covariates, Linear, Squared, Interaction) from the full model.
  - **Lack-of-Fit & Pure Error:** When replicated predictor combinations exist ($\mathrm{df}_{\mathrm{PE}} = n - n_{\mathrm{unique}} > 0$ and $\mathrm{df}_{\mathrm{LOF}} = \mathrm{df}_{\mathrm{res}} - \mathrm{df}_{\mathrm{PE}} > 0$):

```math
\mathrm{SS}_{\mathrm{PE}} = \sum_{g=1}^{n_{\mathrm{unique}}} \sum_{i \in g} (y_i - \bar{y}_g)^2, \qquad
\mathrm{SS}_{\mathrm{LOF}} = \max(0,\, \mathrm{RSS} - \mathrm{SS}_{\mathrm{PE}}), \qquad
F_{\mathrm{LOF}} = \frac{\mathrm{SS}_{\mathrm{LOF}} / \mathrm{df}_{\mathrm{LOF}}}{\mathrm{SS}_{\mathrm{PE}} / \mathrm{df}_{\mathrm{PE}}} \tag{1.4}
```

### 1.4 Pareto & Normal Effects Screening (Lenth's Method)

- **Unsaturated model ($\mathrm{df}_{\mathrm{res}} > 0$):** Plots standardized effects $t_j = \hat{\beta}_j / \mathrm{SE}(\hat{\beta}_j)$ with two-sided $\alpha = 0.05$ threshold $t_{0.975, \mathrm{df}_{\mathrm{res}}}$ on the Pareto chart and slope $1$ reference line on the two-sided Normal probability plot (Bernard plotting positions $p_i = (r_i - 0.3)/(m + 0.4)$).
- **Saturated orthogonal 2-level model ($\mathrm{df}_{\mathrm{res}} = 0$, `_lenth_screening`):** Verifies orthogonal equal-precision $\pm 1$ design columns and computes Lenth's (1989) pseudo standard error ($\mathrm{PSE}$) and margin of error ($\mathrm{ME}$):

```math
s_0 = 1.5\,\mathrm{median}(|E_j|), \qquad
\mathrm{PSE} = 1.5\,\mathrm{median}\bigl(|E_j| : |E_j| < 2.5\, s_0\bigr), \qquad
\mathrm{ME} = t_{0.975,\, m / 3}\, \mathrm{PSE} \tag{1.5}
```

Effects with $|E_j| > \mathrm{ME}$ are highlighted as significant; the normal reference line has slope $1/\mathrm{PSE}$. (Simultaneous margin of error $\mathrm{SME}$ is not computed.)

### 1.5 Multi-Response Desirability Optimization (`_derringer_suich_desirability`, `_optimize_responses`)

For each response $r \in \lbrace 1, \dots, R \rbrace$ with bounds $(L_r, U_r)$, target $T_r$, shape weight $w_r \in [0.1, 10]$, and importance $I_r \in [0.1, 10]$, individual Derringer & Suich (1980) desirability $d_r(\hat{y}_r) \in [0, 1]$ is:

```math
d_r(\hat{y}_r) = \begin{cases}
\left(\dfrac{\hat{y}_r - L_r}{T_r - L_r}\right)^{w_r} & \text{Maximize, } L_r \le \hat{y}_r < T_r \quad (0 \text{ if } < L_r,\; 1 \text{ if } \ge T_r) \\[8pt]
\left(\dfrac{U_r - \hat{y}_r}{U_r - T_r}\right)^{w_r} & \text{Minimize, } T_r < \hat{y}_r \le U_r \quad (1 \text{ if } \le T_r,\; 0 \text{ if } > U_r) \\[8pt]
\left(\dfrac{\hat{y}_r - L_r}{T_r - L_r}\right)^{w_r} \text{ or } \left(\dfrac{U_r - \hat{y}_r}{U_r - T_r}\right)^{w_r} & \text{Target, } L_r \le \hat{y}_r \le U_r \quad (0 \text{ outside, } 1 \text{ at } T_r)
\end{cases} \tag{1.6}
```

and composite desirability is the weighted geometric mean $D = \bigl(\prod_{r=1}^R d_r^{I_r}\bigr)^{1 / \sum_r I_r}$ (zero if any $d_r = 0$).

For each combination of discrete factor levels, `_optimize_responses` maximizes $D$ over the observed box bounds of continuous factors in three stages:
1. Multi-start `L-BFGS-B` from the top 5 unique design runs plus the box midpoint;
2. If $D = 0$, shrunk-margin feasibility-distance minimization (`margin` $\in \lbrace 0.01, 0.001, 0.0001, 0 \rbrace$) followed by `L-BFGS-B`;
3. Derivative-free polish (`Nelder-Mead` for $k > 1$, bounded scalar Brent for $k = 1$).

Predictions at optimal or manual settings average over blocks/unmentioned discrete factors and hold covariates at sample means (`_prediction_row_for_settings`), with $(1 - \alpha)$ mean CI $\hat{y}_0 \pm t_{1 - \alpha/2, \mathrm{df}} \mathrm{SE}(\hat{y}_0)$ and single-run PI $\hat{y}_0 \pm t_{1 - \alpha/2, \mathrm{df}} \sqrt{\mathrm{SE}(\hat{y}_0)^2 + \hat{\sigma}^2}$.

---

## 2. QML Option Mapping & Defaults

| Analysis ID | UI / QML Option | Python Field | Default | Role |
|---|---|---|---|---|
| `doeFactorial`, `doeResponseSurfaceMethodology` | `displayDesign`, `codedOutput`, `runOrder`, `actualExporter`, `exportDesignFile`, `setSeed`, `seed` | `display_design`, `coded_output`, `run_order`, `actual_exporter`, `export_design_file`, `set_seed`, `seed` | `True`, `False`, `"runOrderRandom"`, `False`, `""`, `False`, `1` / `123` | Controls table display, coded vs. uncoded values, randomization order, and NEO workspace dataset export (`report.output_dataset`). |
| `doeFactorial` | `factorialType`, `numberOfCategorical`, `categoricalNoLevels`, `categoricalVariables`, `selectedRow` | `factorial_type`, `number_of_categorical`, `categorical_no_levels`, `categorical_variables`, `selected_row` | `"factorialTypeDefault"`, `3`, `2`, `[]`, `-1` | Selects default $2^{k-p}$, custom generators, split-plot, or general full factorial. |
| `doeFactorial` | `factorialTypeSpecifyGenerators`, `blocks`, `centerpoints`, `replications`, `repetitions`, `showAliasStructure` | `factorial_type_specify_generators`, `blocks`, `centerpoints`, `replications`, `repetitions`, `show_alias_structure` | `""`, `"1"`, `0`, `1`, `0`, `False` | Configures custom generators, higher-order/legacy blocks, centerpoints, replicates, repetitions, and alias table. |
| `doeResponseSurfaceMethodology` | `designType`, `numberOfContinuous`, `numberOfCategorical`, `alphaType`, `customAlphaValue`, `centerPointType`, `custom{Cube,Axial}Block`, `replicates` | `design_type`, `number_of_continuous`, `number_of_categorical`, `alpha_type`, `custom_alpha_value`, `center_point_type`, `custom_*_block`, `replicates` | `"centralCompositeDesign"`, `2`, `0`, `"default"`, `1.0`, `"default"`, `0.0`, `1` | Configures CCD vs. BBD, $\alpha$ mode (`default`, `faceCentered`, `custom`), centerpoints, and replicates. |
| `doeAnalysis` | `designType`, `dependent*`, `fixedFactors*`, `continuousFactors*`, `covariates`, `blocks*`, `stepwiseMethod*` | `design_type`, `dependent_*`, `fixed_factors_*`, `continuous_factors_*`, `covariates`, `blocks_*`, `stepwise_method_*` | `"factorialDesign"`, `[]`, `""`, `"enter"` | Selects Factorial vs. RSM analysis, variables, and AIC stepwise method (`enter`, `forward`, `backward`, `both`). |
| `doeAnalysis` | `highestOrder`, `order`, `rsmPredefinedModel`, `rsmPredefinedTerms`, `modelTerms`, `squaredTerms`, `sumOfSquaresType` | `highest_order`, `order`, `rsm_predefined_model`, `rsm_predefined_terms`, `model_terms`, `squared_terms`, `sum_of_squares_type` | `True`, `2`, `True`, `"fullQuadratic"`, `[]`, `[]`, `"type3"` | Specifies model formula and Type I/II/III ANOVA sums of squares. |
| `doeAnalysis` | `codeFactors`, `codeFactorsMethod`, `codeFactorsManualTable`, `tableAlias`, `tableEquation`, `tableCoefficientsCi*` | `code_factors`, `code_factors_method`, `code_factors_manual_table`, `table_alias`, `table_equation`, `table_coefficients_ci*` | `True`, `"automatic"`, `[]`, `True`, `True`, `False` (`0.95`) | Controls coded vs. uncoded display, manual coding bounds, alias column, equation table, and coefficient CIs. |
| `doeAnalysis` | `plotPareto`, `normalEffectsPlot`, `mainEffectsPlot*`, `interactionPlot*`, `plot{Norm,Hist,Fitted,RunOrder}`, `fourInOneResidualPlot` | `plot_pareto`, `normal_effects_plot`, `main_effects_plot*`, `interaction_plot*`, `plot_*`, `four_in_one_residual_plot` | Plots `False`; effect CIs `True` (`0.95`) | Toggles Lenth/standardized effects plots, marginal effect/interaction plots, and residual diagnostics. |
| `doeAnalysis` | `contourSurfacePlot*`, `surfacePlot{Vertical,Horizontal}Rotation`, `responsesResponseOptimizer`, `optimization*` | `contour_surface_plot*`, `surface_plot_*_rotation`, `responses_response_optimizer`, `optimization_*` | Contour `False` (`5` divisions, $20^\circ / 330^\circ$); optimizer table/plot `True`, intervals `False` (`0.95`) | Configures 2D contour / 3D projected surface plots and Derringer–Suich multi-response optimization. |

---

## 3. Data Preprocessing, Scaling, Factor Encoding, Guardrails & Caching

1. **Missing-value handling (`doeAnalysis`):** Runs missing any predictor, block, or covariate are dropped globally across all responses; runs missing only a specific response are dropped per response (with exact run counts reported in Model Summary footnotes). Original 1-based row indices are retained for Residuals vs. Run Order.
2. **Factor-level preservation & D11 safety:** All discrete and block factor orderings preserve `jasp.factor_levels(..., observed_only=...)` (never re-sorting alphabetically). Levels with zero surviving runs are tracked and reported in a footnote; responses left with $< 2$ levels for any discrete/block factor fail cleanly with an error table without aborting other responses. Column labels use `decode_col` and node IDs use `slug`.
3. **Guardrails:**
   - `doeFactorial` caps designs at $100{,}000$ total runs, rejects duplicate factor names, and validates custom generator syntax/counts/base references.
   - `doeResponseSurfaceMethodology` enforces $2 \le k \le 10$ for CCD and $k \in \lbrace 3, 4, 5, 6, 7, 9, 10 \rbrace$ for BBD (rejecting $k = 8$).
   - `doeAnalysis` rejects `±Inf`, zero-variance continuous predictors/covariates, invalid manual coding bounds (non-distinct or absent from data), non-hierarchical models (before or after alias removal), and saturated backward stepwise ($\mathrm{AIC} = -\infty$).
4. **Content-addressed caching (`@jasp.step(cache="auto")`):** `_generate_factorial_design_step`, `_generate_rsm_design_step`, `_fit_single_response_step` (invoked **per response** outside the step loop), `_compute_contour_grid_step` (so changing 3D rotations or contour divisions reuses cached $35 \times 35$ grids), and `_optimize_responses_step`.

---

## 4. Output Tables, Plots & Footnotes

- **`doeFactorial` & `doeResponseSurfaceMethodology`:** **Design Summary** table, optional **Alias Structure** table (`doeFactorial` default mode), **Factorial Design** / **Response Surface Design** table (with hard-to-change and RNG seed footnotes), and optional in-workspace **`output_dataset`** (`design_dataset`) with a blank `Response` scale column ready for data entry.
- **`doeAnalysis` (per response section):** **Model Summary** ($S, R^2, R^2_{\mathrm{adj}}, R^2_{\mathrm{pred}}$), **Analysis of Variance** (Type I/II/III + Lack-of-Fit & Pure Error), **Factor Coding** (when non-identity), **Coded / Uncoded Coefficients** (Alias, Term, Effect, Coefficient, SE, $t$, $p$, VIF, optional CIs), **Discrete Predictor Levels**, **Regression equation**, optional **Stepwise results** table, **Pareto** and **Normal Plot of Effects**, individual and 4-in-1 **Residual** plots, **Contour** / 3D **Surface** plots (with slice-value subtitles and averaging notes), and **Main Effects** / **Interaction** plots.
- **`doeAnalysis` (multi-response optimizer):** **Response Optimizer Settings**, **Best Solution Found**, optional **Predicted Responses** (CI & PI), and **Optimization Plot** matrix ($(R + 1) \times P$ slicer panels with red optimal/manual crosshairs) plus **Optimization Plot Summary** table.

---

## 5. Known Differences vs. `jaspQualityControl` R & Reference R Packages

| Area | `jaspQualityControl` R + `FrF2` / `rsm` / `car` | `jasp-quality-control` (Python NG) |
|---|---|---|
| **Design Export Mechanism** | Writes a CSV file to disk (`write.csv`) via `exportDesignFile`. | Emits a sandbox-safe native workspace dataset directly via `report.output_dataset(..., commit="auto")` with zero disk I/O. |
| **Effects Screening Plots** | Two-sided Normal Probability Plot of Effects + Pareto Chart using Lenth's $\mathrm{PSE}$ and $\mathrm{ME}$ when saturated (no half-normal plot or $\mathrm{SME}$). | Exact match: implements the two-sided Normal Probability Plot (Bernard plotting positions) and Pareto Chart with Lenth's $\mathrm{PSE}$ and $\mathrm{ME}$ on saturated orthogonal 2-level models. |
| **3D Surface Plots** | Rendered via base R `persp()` static raster/vector images. | Rendered as interactive theme-free Vega-Lite v6 perspective-projected 3D wireframes + colored surface nodes (`_build_surface_3d_chart`) with hover coordinate tooltips and configurable azimuth/elevation angles. |
| **Steepest Ascent & RSM Analysis** | `doeAnalysis` focuses on coded/uncoded quadratic OLS, contour/surface plots, and Derringer–Suich multi-response optimization (does not include a separate path-of-steepest-ascent table). | Exact match: implements full quadratic / custom RSM regression, contour/surface plots, and 3-stage Derringer–Suich optimization (`L-BFGS-B` + feasibility search + `Nelder-Mead` / Brent polish). |
| **RNG Stream for Randomization** | Uses R's Mersenne Twister (`set.seed`). | Uses NumPy PCG64 (`np.random.default_rng(seed)`); identical design structure, balance, resolution, and blocking properties, with different randomized run permutations for a given integer seed. |
