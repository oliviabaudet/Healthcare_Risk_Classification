Briefing for Member C (slides 10 to 14)

The project in 30 seconds

We used a public dataset of US hospitals (1999–2008). It has 99,343 hospital stays of diabetic patients. The question is whether a patient comes back within 30 days of discharge.

- Target: 1 = readmitted within 30 days, 0 = not.
- Class balance: only about 11% of stays are 1, so the data is unbalanced.
- Split: 79,541 stays for training and 19,802 for testing. The split is by patient, so one patient is never in both sets.
- Models: five were compared. They are logistic regression (LR), decision tree, random forest, KNN and HistGradientBoosting (HGB).
- Result before your part: LR, random forest and HGB are tied at a ROC-AUC of about 0.67. The score is modest.

Member A covered the data. Member B covered the protocol and the baseline results. You cover what happens after that: tuning, which variables matter, how to read the results, the limits, and the conclusion.

Slide 10: Tuning and threshold

Tuning means adjusting the settings of each model to get a better score. We used RandomizedSearchCV, which tries a few random combinations. We did this on about 26,500 training rows (one third), with at most 8 tries per model. Then we retrained on the full training set. It is a light search, not a deep one.

Effect on test ROC-AUC (base → tuned):

┌─────────────────────┬───────┬───────┐
│        Model        │ Base  │ Tuned │
├─────────────────────┼───────┼───────┤
│ Logistic regression │ 0.656 │ 0.670 │
├─────────────────────┼───────┼───────┤
│ Random forest       │ 0.662 │ 0.671 │
├─────────────────────┼───────┼───────┤
│ HGB                 │ 0.670 │ 0.668 │
├─────────────────────┼───────┼───────┤
│ Decision tree       │ 0.625 │ 0.650 │
├─────────────────────┼───────┼───────┤
│ KNN                 │ 0.563 │ 0.624 │
└─────────────────────┴───────┴───────┘

Say it plainly: tuning helped a little, and not for everyone. HGB did not improve at all. The gains for LR, forest and HGB are about as small as the normal variation between cross-validation folds (about 0.010).

Threshold: the model gives each stay a probability. We predict "1" above a cut-off. The default is 0.5, and we also found an optimized cut-off.

- We chose the cut-off on the training data only, never on the test set. That keeps the test fair.
- The threshold does not change how patients are ranked, so the AUC stays the same.
- It only moves the trade-off. Recall goes down, precision goes up, and F1 barely moves (+0.002 to +0.009).
- Do not say the threshold "improves the model". Say it "moves the trade-off".

KNN detail: tuned KNN at 0.5 raises only 40 alerts out of 19,802 stays (recall 0.009). That is not a bug. With the optimized threshold (0.117), recall is 0.535 and F1 is 0.245. KNN was also trained on only 20,000 rows.

Slide 11: Feature importance

- In the random forest, number_inpatient (number of earlier hospital stays) dominates, at about 0.13. The next variable, discharge_disposition_id_1, is at about 0.04.
- It is also the variable most correlated with the target (r = 0.165). This matches what Member A showed.
- The LR coefficients with the largest values belong to very rare diagnosis codes (3 to 6 stays). They are unstable and are not risk factors.
- These are associations, never causes. Do not say that earlier stays "cause" readmission.

Slide 12: Reading the results with caution

Four messages:

1. 0.888 accuracy is misleading. A model that always says "no readmission" gets 0.888 and finds nobody. KNN tuned at 0.5 reaches 0.888 with a recall of 0.009.
2. ≈ 0.67 ROC-AUC with no clear winner. HGB, forest and LR differ by less than the cross-validation variation. We have one test split and no confidence interval.
3. ≈ 0.2 precision. At a recall of about 0.5, roughly 4 alerts out of 5 are false alarms. The model ranks patients better than chance, but it is not precise enough to decide alone.
4. KNN is not a fair comparison. It predicts almost always 0 (recall 0.045), and it was trained on fewer rows.

Slide 13: Limitations

- Method: one test split, no confidence interval, a light tuning search, KNN on 20,000 rows.
- Data: US hospitals, 1999–2008, so it may not hold today or in other countries. Deaths and hospice stays were removed. Missing values were filled in simply.
- Not done: probability calibration, and fairness analysis across patient groups.
- Timing: some variables, such as discharge type, are only known at discharge. The model only makes sense at discharge time.
- Without validation and expert review, it cannot support clinical decisions.

Slide 14: Recommendations and next steps

- Best use: a screening tool to prioritize follow-up, never an automatic decision.
- Threshold choice: set it by follow-up capacity. A low threshold finds more cases but gives more false alarms.
- Clearest signal: earlier hospitalizations (association only).
- Ideas we did not test:
  - new variables (comorbidities, grouped diagnoses, patient history)
  - more recent data
  - multiple splits
  - wider tuning on the full training set
  - calibration
  - XGBoost or LightGBM
  - SMOTE (listed in the report, not in the slides)
  - fairness analysis

Present all of these as ideas, not as results.

Closing line (end of the talk)

"To conclude: on 99,343 stays, our models separate 30-day readmissions a little better than chance (ROC-AUC ≈ 0.67), with no clear winner between HGB, forest and logistic regression, and about 4 false alerts out of 5. At best this is a screening tool, not a clinical one. Thank you, we are ready for your questions."screening tool, not a clinical one. Thank you, we are ready for your questions."

Numbers to know by heart

- 99,343 stays kept (2,423 removed), 11% positive.
- Accuracy of "always 0": 0.888.
- ROC-AUC ≈ 0.67.
- HGB in cross-validation: F1 0.279 ± 0.009, ROC-AUC 0.669 ± 0.010.
- Precision ≈ 0.2 at recall ≈ 0.5.
- number_inpatient: r = 0.165.
- Tuned thresholds: LR 0.521, tree 0.549, forest 0.516, KNN 0.117, HGB 0.535.
- Tuned parameters (for reference):
  - LR: C = 0.01
  - Forest: 200 trees
  - HGB: learning rate 0.05
  - KNN: k = 101

Likely questions

- Did tuning help? Slightly and unevenly. Not at all for HGB.
- Why pick the threshold on the training set? So the test set stays independent. Picking it on the test set would make the score too optimistic.
- Is it usable in a hospital? No. The scores are modest, there are many false alarms, and calibration and fairness were not checked. It covers one dataset from 1999–2008.
- Why no clear winner? The gaps are the same size as the fold-to-fold variation, and we have one test split.
- Is the KNN F1 of 0.019 a bug? No. At 0.5 almost nothing passes the threshold.
- Are the probabilities reliable? No. We used class_weight, which inflates them (average predicted ≈ 0.45 against a real rate of 0.11). We did not calibrate.

What not to say

- Don't say tuning "clearly improves" the models.
- Don't say the model "predicts readmissions" without "modestly".
- Don't read importances or coefficients as causes or risk factors.
- Don't claim the model is fair, calibrated or generalizable.
- When you don't know, say "we did not measure that" (fairness, calibration, causality).

Suggested timing for your part is about 3 minutes: tuning 50 s, variables 30 s, analysis 40 s, limits 20 s, next steps 30 s.

I wrote this from report/guide_equipe.md and README.md and didn't re-check the numbers against the result files. The guide says it was verified against the report.