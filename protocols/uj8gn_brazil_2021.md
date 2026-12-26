# PreFlight Study 2: label-free hospital-level error certificates on SIVEP-Gripe 2021 admissions

- Registration type: OSF Preregistration. This is a new registration; it follows OSF `j254u` (https://osf.io/j254u).
- Authors: Mohammad BaniSalman, Mohammad Aljaidi (Zarqa University).
- OSF ID: https://osf.io/uj8gn (submitted 2026-12-17, public, no embargo)
- Frozen code: commit `790a8c12f6de83c3f715710ade8b46de06c75acc` (full hash). It covers `src/`, `scripts/`, `configs/` and `results/phase3/study2_hospital_lists.json`. The confirmatory script is `scripts/run_phase3_study2_confirmatory.py`; its helpers are in `src/preflight/study2.py`.
- Code location: the archive `preflight-study2-790a8c1.zip`, attached to this OSF registration (SHA-256 `8feb2bda317c885633b64b54326f5d5be186d1542043e3520f02242ae9fe0f58`). It is `git archive` of commit 790a8c1 for `src/`, `scripts/`, `configs/`, `tests/`, `pyproject.toml` and `results/phase3/`.
- Authoritative text: the text submitted to OSF. After OSF accepts it, a documentation-only commit records the OSF URL in this file. That commit is tagged `phase3-prereg`.
- Data status at submission: no 2021 outcome (`EVOLUCAO`, `DT_EVOLUCA`) has been summarised, tabulated, analysed or written to any output.
  - The data loader used by Study 1 and by every development run reads complete rows of every yearly file, including the 2021 outcome columns. It discards rows outside the analysis window before any computation. 2021 outcome values were therefore held in memory but never used.
  - The only 2021 quantities computed are label-free (§3). They were produced by `scripts/count_sivep2021_label_free.py`, which does not read the outcome column.

## 0. Problem, definitions and what is not claimed

**Problem.** A clinical prediction model often reaches a new hospital before any outcome is recorded there. We want an upper bound on the model's error at that hospital that uses no outcome from it.

**Views and models.**
- Two patient-level models predict in-hospital death at admission.
- View C (clinical) sees only clinical state.
- View F (full) also sees practice signals: how the admission form was filled in.
- `f_C` and `f_F` are their predicted probabilities.
- "Source" means the training-pool patients (§3).

**Error.** The error at hospital h is `e_h = sqrt(mean over the hospital's patients of (f_F − Y)²)`, where Y = 1 for death and 0 for cure.

**Clinical–practice disagreement (CPD).** Over the hospital's patients:
- `cpd_rms = sqrt(mean of (f_F − f_C)²)`;
- `cpd_rank_disagreement = 1 − Spearman(f_F, f_C)`.

**Certificate.**
- A forecaster g predicts `e_h` from label-free hospital features `Z_h`.
- On a calibration set of hospitals, the scores are `s_h = (e_h − g(Z_h)) / w_h`.
- `q` is the ⌈(n_cal + 1)(1 − α)⌉-th smallest score, with α = 0.10.
- For a new hospital, `U_h = g(Z_h) + q·w_h`.
- Coverage is the share of hospitals with `e_h ≤ U_h`. Slack is `U_h − e_h`.
- Split conformal prediction guarantees coverage of at least 0.90 on average over hospitals that are exchangeable with the calibration hospitals. It does not guarantee coverage for each hospital.

**Hospital sets.**
- Each re-split divides the confirmatory hospitals into a fit set (35%, where g is fitted), a calibration set (40%) and an evaluation set (25%).
- The code names these B, C and D. In this text, "C" always means the clinical view.

**Not claimed.** Study 2 does not claim that CPD forecasts hospital error better than the best label-free baseline. No design on development data supported that claim (§1).

## 1. Background

**Study 1** (OSF `j254u`; 2022–2023 admissions; 283 confirmatory hospitals) tested whether CPD tightens these certificates.
- Coverage was near nominal: 0.904 for the constant source-error bound, 0.901 for the case-mix certificate and 0.903 for the CPD certificate.
- The case-mix forecaster was tighter than the unconditional bound in the bootstrap mean. The paired slack difference was −0.0185 (95% CI −0.0694 to 0.0206).
- CPD did not detectably tighten the case-mix certificate: slack ratio 1.03 (95% CI 0.72 to 1.43).
- Study 1 used additive scores and a fixed ridge penalty, not the estimator in §5.
- Source of these values: `paper/numbers.json` (`frozen` and `bootstrap` blocks).

**Design search.** After Study 1 we searched for a design with more practice signal. We used only data not used for confirmation: the 2022–2023 training pool and the 122 development hospitals. Each design had to pass two gates:
- **`G_P`:** the F model's AUROC beats the C model's by at least 0.03 in 5-fold cross-validation on the training pool.
- **Strict CPD gate:** adding CPD lowers the leave-one-hospital-out (LOHO) mean squared error of a forecast of the hospital AUROC drop by at least 10%. The baseline forecast already includes mean predicted risk.

| Design | `G_P` | Strict CPD gate |
|---|---|---|
| D2, admission-time task (the Study 1 task) | +0.024, not met | +0.1%, not met |
| D1, 48 h landmark: the F view adds flags for ICU entry, antiviral start, sampling, test results and imaging dated within one day of admission | +0.058, met | −2.3%, not met |
| D3, landmark plus practice residual (observed minus expected rate of each care event) | as D1 | −3.4%, not met |

Sources: `results/phase3/open_design_gates.json` and `results/phase3/d3_gates.json`. When `mean_p` was left out of the baseline, the strict CPD gate gave +25.0% for D2 (met) and +7.7% for D1. CPD's apparent gain therefore came from information that `mean_p` already carries.

**Development pilot.** Before the search, a development pilot on the same 122 hospitals computed certificates with 100 re-splits (`results/phase3/dev_pilot_diagnostics.json`, commit `5d11ff5`). It covered:
- six targets: `e_F`, recalibrated `e_F`, `e_F − e_C`, recalibrated `e_F − e_C`, AUROC drop of F, and AUROC gap C − F;
- additive scores and the normalised `RidgeCV` estimator of §5;
- the CPD response under documentation, ordering and timing shifts.

Study 2 uses `e_F`, the normalised estimator and the documentation shift:
- `e_F` is the protocol's primary target.
- Normalised scores account for hospital size.
- Documentation is the shift CPD is designed to detect.

Since Study 1, development hospitals were used only for the analyses recorded in these files:
- `dev_pilot_diagnostics.json`;
- `open_design_gates.json` (including the variant without `mean_p` and a hospital-grouped `G_P` check);
- `d3_label_free_check.json`;
- `d3_gates.json`;
- `study2_dev_gates.json`;
- `study2_dry_run_dev.json`.

All are in `results/phase3/`. Before that, Study 1 used the same hospitals for its development gates and a post hoc audit (`results/posthoc/p2_sivep_audit.json`).

**What Study 2 registers.** The primary hypothesis is that label-free certificates are tighter than the unconditional bound. This direction matches the point estimates in Study 1 and in development. The development confidence interval includes zero (§2). The two CPD hypotheses are secondary.

## 2. Development evidence used to fix this design

All values come from `results/phase3/study2_dev_gates.json` (122 development hospitals, 2022–2023, 200 re-splits). The gates and thresholds were committed (`9c57fd2`) before the gate values were computed.

**Gate A (H1).** Required a slack reduction of at least 10%, case-mix coverage of at least 0.85, and projected power of at least 0.80. Met.
- Mean slack was 0.0766 for the unconditional bound and 0.0632 for the case-mix certificate, a 17.6% reduction. Normalisation alone gave 0.0735.
- Case-mix coverage was 0.901.
- The paired difference was −0.0135 (development bootstrap 95% CI −0.0327 to 0.0064).

**Gate B (H3).** Required Spearman ≥ 0.30 with p < 0.05. Met.
- Under an injected documentation shift, Spearman(shift strength, change in `cpd_rms`) = 0.51, with p = 2×10⁻⁹.
- Mean predicted risk (Spearman 0.70) and self-confidence (Spearman 0.68) responded more strongly than CPD.

**H2 (no gate).** CPD added to the case-mix certificate changed slack by −0.0022 (95% CI −0.0057 to 0.0118).

**Dry run.** A dry run of the frozen confirmatory script on these 122 hospitals reproduces the point estimates and coverages above (`results/phase3/study2_dry_run_dev.json`).
- Its bootstrap used 10 replicates, so its intervals differ.
- It exercised every analysis step except the following:
  - 2021 loading;
  - the outcome lock;
  - the frozen-list check;
  - the overwrite guard.
- The development-facility exclusion (§7) was run on a stand-in set of 30 hospitals.

## 3. Data

**Source.** SIVEP-Gripe severe acute respiratory illness (SRAG) records, OpenDATASUS (https://opendatasus.saude.gov.br/dataset/srag-2021-a-2023).
- Rows admitted in 2021 are taken from all three files: `INFLUD21-01-05-2023.csv`, `INFLUD22-03-04-2023.csv` and `INFLUD23-29-01-2024.csv`.
- Columns were checked against the official data dictionary, version dated 19/09/2022.

**Cohort.** The Study 1 admission-time task (T1): adults (age ≥ 18 years) admitted from 2021-01-01 to 2021-12-31 with a populated notifying-facility code. This gives 1,466,271 admissions.

**Outcome.** In-hospital death versus cure (`EVOLUCAO` 2 versus 1). Any other value is unknown, and the record is excluded from labelled analysis.

**Hospital sets (fixed now, label-free).**
- Eligible means at least 300 adult 2021 admissions, counted without outcomes.
- The confirmatory set is the frozen list of the 1,386 eligible hospitals (SHA-256 `c2b6de67e379bc0034cab0e13c704e0ec1944a7659d9fa14f43a4e59a8dbdaea`).
- The training pool is the other 4,461 hospitals (SHA-256 `7b7cd4df3e2b5e5211b4e6744cf91a4f007554d71ac80767045cf05b0b6a108b`).
- Both lists are in `results/phase3/study2_hospital_lists.json`.
- Before any outcome is used, the confirmatory script checks that both sets, recomputed from the data, equal the frozen lists. If they differ, the run stops with an error that lists the differing hospitals. No outcome analysis proceeds, and the investigators report the mismatch before any rerun.
- Inside the run, hospitals with no known outcome drop out of all analyses. Their number is reported as `n_eligible_without_known_outcome`.

**Overlap with earlier studies.**
- Of the 1,386 eligible facilities, 117 are among the 122 development facilities.
- 261 are among the 282 Study 1 confirmatory facilities in the frozen Study 1 export (one of the 283 was suppressed there).
- Study 2 is therefore a temporal validation on new patients in largely the same hospital network, not a study of new hospitals.
- §7 adds a sensitivity analysis without the development facilities.

**Excluded inputs.** Race, education, municipality and state; ICU, ventilation, antiviral, final-classification, outcome, closure and notification fields.

## 4. Models, views and hospital features

**Views** (definitions identical to Study 1).
- View C: age, sex, comorbidity and symptom flags, and the saturation flag.
  - Unknown values are filled with seeded random draws from the source distribution.
  - There are no missingness indicators and no calendar quarter.
- View F: view C plus admission-time practice signals:
  - unknown-field counts and shares;
  - early imaging and sampling;
  - vaccination documentation and value;
  - onset-to-admission delay and whether it is missing.

**Models.**
- LightGBM with the Study 1 settings, run single-threaded and retrained on the 2021 training pool.
- 70% of training-pool patients fit the model. The other 30% are held out from model fitting and fit a Platt calibration.
- Seed 20261215. A second F model (seed 20261216) gives seed disagreement.
- The source error and source AUROC are computed on that 30% calibration split.

**Hospital features `Z_h`** (as in Study 1; no outcome of a confirmatory hospital enters them):
- case mix: mean age, share male and comorbidity burden;
- documentation rates;
- predicted-risk summaries: quantiles, `mean_p` (the mean of `f_F`), and self-confidence `sqrt(mean of f_F(1 − f_F))`;
- average thresholded confidence (ATC) and difference of confidences (DoC);
- the AUC of a domain classifier between source and hospital, and the maximum mean discrepancy (MMD);
- CPD;
- seed disagreement: the RMS difference between the two F models;
- patient count `n_h`: the number of the hospital's patients with a known outcome.

As in Study 1, every hospital feature, `n_h` and the H3 shift are computed over the hospital's patients whose outcome was recorded. Outcome values never enter, but outcome status decides which patients count. A certificate used in deployment would instead use all admitted patients (§9).

**Targets.**
- For H1 and H2: `e_F` (`e_h` in §0).
- Descriptive: AUROC drop, the source AUROC minus the hospital AUROC.

**Design choices.**
- Models are retrained on 2021 rather than carried over from 2022–2023. Carried-over models would add a between-year shift to every hospital's error.
- The case-mix feature set is Study 1's `case_mix` baseline.
- `w_h` and the ridge penalty grid were fixed in `5d11ff5`, before any Study 2 gate.

## 5. Certificates

**Re-splits.** 200 re-splits (seed 20261215) into fit, calibration and evaluation sets of 35%, 40% and 25%. That is about 346 evaluation hospitals per re-split. α = 0.10.

**Methods.**
- **Unconditional bound (comparator):** g is the source error, a constant, and `w_h = 1` (additive scores).
- **Case-mix certificate (H1):**
  - g is `RidgeCV` with penalties 0.5, 1, 3, 10, 30, 100 and 300.
  - The features are mean age, share male and `mean_p`.
  - Scores are normalised with `w_h = 1 + 10 / sqrt(max(n_h, 10))`.
  - `mean_p` is the F model's mean risk, which sees practice signals, so this certificate is not purely clinical.
- **Case-mix + CPD certificate (H2):** the same, adding `cpd_rms` and `cpd_rank_disagreement`.

**Statistics.** For each method and re-split, coverage and mean slack are computed over the evaluation set. Point estimates are means over the 200 re-splits.

**Uncertainty.** A hospital bootstrap with 1,000 replicates (seed 20261215 + 77).
- Each replicate resamples confirmatory hospitals with replacement.
- Copies of a hospital are placed in the same set within each re-split.
- Each replicate averages over the first 20 re-splits.
- Intervals are 95% percentile intervals.
- Because the point estimate averages 200 re-splits and each replicate only 20, the interval is slightly conservative and need not be centred on the point estimate.

## 6. Hypotheses

**H1 (primary).** The case-mix certificate (case-mix `RidgeCV` with normalised scores) is tighter than the unconditional bound (constant forecaster with additive scores).
- Supported if both hold:
  - the upper bound of the 95% bootstrap CI of [mean slack(case mix) − mean slack(unconditional)] is below 0;
  - the case-mix certificate's mean coverage is at least 0.88.
- The guarantee is ≥ 0.90 on average over exchangeable hospitals. The 0.88 floor allows for finite-sample and Monte Carlo variation with about 346 evaluation hospitals per re-split.
- The parts due to normalisation and to the features are reported descriptively (§7).

**H2 (secondary).** Adding CPD tightens the case-mix certificate.
- Supported if both hold:
  - the upper bound of the 95% bootstrap CI of [mean slack(case mix + CPD) − mean slack(case mix)] is below 0;
  - the case-mix + CPD certificate's mean coverage is at least 0.88.

**H3 (secondary; manipulation check).** CPD rises with injected practice shift.
- A documentation shift is applied to confirmatory records. At a hospital-specific rate, known onset, sampling, X-ray and CT dates and the vaccination field are set to unknown.
- Rates are drawn from a fixed normal distribution with mean 0.5 and SD 0.2, clipped to [0, 1], seed 20261215.
- Labels and view C are unchanged. CPD is recomputed with the models trained before the shift.
- Supported if Spearman(strength, change in hospital `cpd_rms`) > 0 with two-sided p < 0.05.
- The shift changes only inputs the F model sees, so a positive result is expected by construction. H3 shows that CPD responds to documentation shift. It does not show that CPD is specific to that shift; the specificity comparisons in §7 are the informative results.

**Testing.** Each secondary hypothesis is tested at the 5% level, without multiplicity correction.

## 7. Descriptive outcomes (no hypotheses)

- **Decomposition of H1:**
  - normalisation only: the constant forecaster with normalised scores versus the unconditional bound;
  - features given normalisation: the case-mix certificate versus the constant forecaster with normalised scores.
- **Specificity under the documentation shift:**
  - Spearman of shift strength with the change in `mean_p`, in self-confidence and in `e_F`;
  - Spearman of the change in `cpd_rms` with the change in `e_F`.
- **Sensitivity:** H1 and H2 point estimates, and case-mix coverage, after excluding the development facilities.
- **All Study 1 methods with the Study 2 estimator** (normalised scores, `RidgeCV`): coverage, mean slack and scope-check abstention rate.
  - The methods: source error, random-effects interval, self-confidence, ATC, DoC, domain AUC/MMD, case mix, label-free ridge, seed disagreement, CPD structural and CPD ridge.
  - The scope check is a conformal novelty p-value from a robust Mahalanobis distance, fitted on the fit set. It abstains when p < 0.05.
- **AUROC-drop certificates:** unconditional versus case mix, with additive scores. Hospitals whose labelled patients are all one class have no AUROC. They are left out of this analysis, and their number is reported.
- **Cohort description.** Hospital rows with fewer than 10 patients are suppressed in every export.

## 8. Sample size and power

There are 1,386 confirmatory hospitals before the known-outcome filter.

**Method.** The projected standard error is the development bootstrap SD × √(122 / 1,386). Power is for a two-sided test at α = 0.05, using a normal approximation.

**H1.** Power is about 0.998 for the development effect (−0.0135, projected SE 0.0028) and about 0.67 for half that effect. The development effect is the one that survived the design search, so the half-effect figure is the more conservative guide.

**H2.** Power is about 0.35, so H2 may be inconclusive.

## 9. Risks and limitations

- **Change of year.** The design was fixed on 2022–2023 data. 2021 was a different epidemic phase: the Gamma variant, higher mortality and the vaccine rollout. Exchangeability is claimed only among 2021 hospitals; transfer across years is not claimed.
- **Facility overlap and marginal coverage.** See §3 and §0. The §7 sensitivity analysis shows how much of any H1 effect depends on the development facilities.
- **Known-outcome patients.** Hospital features use only patients whose outcome was recorded (§4), as in Study 1. Performance when the features are computed on all admitted patients is not tested.
- **Fewer hospitals.** If fewer hospitals than expected have a known outcome, the analysis still runs on those that do, and the realised N is reported.
- **Vaccination field.** In 2021 the meaning of the vaccination field changes with calendar time (rollout), and calendar time is not an input. The F view and H3 both use this field.
- **Early-2021 admissions.** Admissions in early January 2021 with onset in 2020 sit in the 2020 file, which is not an approved source. They are missing.
- **A crash after outcomes are read.** A rerun with unchanged frozen code is not a deviation. The script never overwrites a completed output.
- **Departure from rule P2.9.** The project's Phase 2 rule P2.9 foresaw a replication with the Study 1 code plus a new configuration. Study 2 instead uses new analysis code (§4–§5). The investigators decided this on 2026-12-17, and it is logged in the project's `DEVIATIONS.md`.

## 10. Procedure and deviations

1. **Register.** The code-freeze commit named above already contains the frozen hospital lists. Fill in the freeze hash and the code location in the header, then submit this text on OSF. Then record the OSF URL in this file in a documentation-only commit, and tag that commit `phase3-prereg`.
2. **Run.** Run `scripts/run_phase3_study2_confirmatory.py --osf-id <id>`. Before it reads any 2021 row, the script checks that:
   - the file at tag `phase3-prereg` records `osf.io/<id>`, and `<id>` is not the placeholder;
   - every frozen path, both at HEAD and in the working tree, equals the code-freeze commit;
   - the hospital sets equal the frozen lists.

   The script records the commit and the package versions in its output.
3. **Report.** Every hypothesis and descriptive outcome is reported, whatever it shows.
   - The first output, `results/phase3/study2_confirmatory.json`, is the registered result.
   - A coding error found afterwards is fixed in a logged commit. The corrected run writes a separate file, and both outputs are reported.
   - No threshold, hypothesis, cohort rule, seed or re-split count changes after 2021 outcomes are read.

## 11. Data availability

All data are open (OpenDATASUS, CC BY). Raw data are not redistributed. Code and aggregate results are released at the code location given in the header.

## Appendix: map to OSF Preregistration fields

| OSF field | Section |
|---|---|
| Study information: hypotheses | §0, §6 |
| Design plan: study type | Observational; existing data, with outcomes not yet analysed (header) |
| Design plan: blinding | Outcome lock (§10) |
| Design plan: randomisation | Hospital re-splits, seed 20261215 (§5) |
| Sampling plan: existing data | Header, "Data status at submission" |
| Sampling plan: data collection | §3 |
| Sampling plan: sample size and rationale | §3, §8 |
| Variables | §4 |
| Analysis plan: statistical models | §5 |
| Analysis plan: inference criteria | §6 |
| Analysis plan: data exclusion and missing data | §3, §4, §7 |
| Analysis plan: exploratory analysis | §7 |
| Other | §1, §2, §9, §11 |
