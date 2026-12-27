# The project story

*Bogdan (zititank)*

## TL;DR

The project reached the oral defense stage of an international medical AI hackathon (name withheld under the data
agreement). Its resting-EEG model scored AUC 0.816 against all controls, but only 0.435 against the 20 valid
controls. An audit found no alpha peak in 46 recordings from one control batch; file metadata alone separated the
groups with AUC 0.97. The results point to a recording-batch problem, not a PTSD biomarker.

![Brain signal vs non-brain signal (synthetic illustration)](../media/brain_vs_nonbrain.gif)

## What happened

We trained a model on one-minute, eyes-closed recordings from a six-electrode dry headset: about 90 people, including
24 with PTSD. It used four features from the occipital alpha rhythm and scored AUC 0.816 in leave-one-subject-out
validation.

While preparing for the oral defense, I reviewed the model weights. Its strongest feature assigned higher scores
to recordings with more alpha, opposite to the direction expected from the literature. That prompted an audit of
the recordings. None of the 46 rest files from control batch B had an alpha peak, and a classifier using only EDF
header fields reached AUC 0.97. Against the 20 controls with valid recordings, the model's AUC was 0.435.

The model scored best against recordings that failed the alpha check. Against valid controls, it performed at
chance.

I built the pipeline and audit checks with substantial help from AI coding agents. I focused on reviewing the
model, fixing the validation rules before comparing candidates, and checking the results. The pipeline keeps each
person in one fold, fits learned steps within the training fold, checks for leakage, and records the selection
rule's hash. Scripts compare reported numbers with the result tables; retraining reproduces within 5e-16.

Recordings from different batches may not be comparable, even when they share a format. Subject-level validation
helps prevent leakage, but does not correct recording-quality problems.

## Lessons, with the numbers behind them

1. **Check recording quality before modeling.** None of the 46 rest recordings in control batch B has an alpha peak.
   ![Brain vs non-brain (synthetic illustration)](../media/brain_vs_nonbrain.gif) ·
   [video](../media/brain_vs_nonbrain.mp4) ·
   [synthetic figure](../figures/brain_vs_nonbrain.png)

2. **Compare results across control groups.** The same model scores 0.816 [0.750, 0.875] against all controls,
   0.982 [0.937, 1.000] against control batch B alone, and 0.435 [0.256, 0.604] against valid controls. Always report
   the results for each group.
   ![The ROC falls apart](../media/roc_falls_apart.gif) · [ROC with CIs](../figures/roc_ci.png)

3. **Test metadata as a control.** File headers alone reached AUC 0.97, showing that acquisition information could
   distinguish the groups.
   ![Metadata leak](../media/metadata_leak.gif)

4. **Split by person and fit within each training fold.** Nested leave-one-subject-out validation covered 90 people
   with 90 × 100 bagged shrinkage-LDA fits. A label-permutation run gave AUC 0.349, within the null range
   [0.142, 0.580]. These checks address leakage, not recording quality.
   ![LOSO folds](../media/loso_folds.gif) · [nested LOSO diagram](../figures/loso_diagram.png)

5. **Review whether model weights make biological sense.** `clr_alpha_O` has mean weight +1.57 and is positive in
   98.7% of 9000 fits, opposite to the expected direction. This prompted the recording audit.
   [coefficient spread](../figures/coefficient_spread.png)

6. **Set model-selection rules in advance.** The rule selected the shipped model because it flagged fewer
   somatoform and 65+ patients (21/97 → 13/97); sensitivity decreased from 9/24 to 5/24.
   [decision rule](../figures/decision_rule.png) · [v3 vs shipped model](../figures/v3_vs_c2g.png)

7. **Review AI-assisted work.** AI agents drafted most of the code. Retraining reproduces within 5e-16, the clean
   environment difference is 0.0, and a script checks the reported numbers. Details: [ai_assistance.md](ai_assistance.md).

## Team

| Who | GitHub | Role |
|---|---|---|
| Bogdan (zititank) | [@zititank](https://github.com/zititank) | Main contributor; pipeline, audits, pre-registration, presentation, oral defense and this repository |
| AdetyTy | [@AdetyTy](https://github.com/AdetyTy) | Technical lead and ML engineer; model implementation and data analysis |
| Qwertyqwerty579 | [@Qwertyqwerty579](https://github.com/Qwertyqwerty579) | Hackathon team lead; overall model design and leave-one-subject-out validation |

Thanks to the people who recorded the data and to the organisers, who are not named here because of the data
agreement. Mistakes in this repository are mine.
