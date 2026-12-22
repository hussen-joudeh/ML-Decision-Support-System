# Experiment log

The sequence below uses seed 42 throughout. See results/run.txt and the matching CSVs for exact values.

|Trial|Observation|Interpretation and decision|
|---|---|---|
|Training audit|No missing training cells. Fixed acidity had 183 IQR flags.|Keep unusual measurements because flags alone cannot establish errors. Use a median fallback for later missing cells.|
|Raw and standardized distances|KNN F1 rose from .2238 to .4756. Raw SVM missed all 202 positives despite .7839 AUC.|Mixed units distort distances. Raw SVM failed at its default boundary. Keep standardized versions.|
|First feature selection attempt|Six fixed ANOVA inputs lowered logistic validation F1 from .4353 to .3828.|One fixed k is not a fair test. Replaced by a fold search over k.|
|ANOVA input count by fold AUC|k = 2 gave .7933, k = 6 gave .8153, all 12 gave .8338.|Every added input helped. Keep all features.|
|First model comparison|Only the tree was tuned. KNN used k = 7 without justification.|Unfair comparison. Tune every model on the same folds.|
|Tuning all models|KNN best k = 51 (fold AUC .8259, k = 3 only .7478). SVM C = 0.1. Logistic C = 10. Tree depth 4. Forest leaf 1.|Larger k reduced KNN variance. Choose the winner by mean fold AUC, not validation.|
|Tree depth|Depth 1 fold AUC .7005, depth 4 .7870, depth 20 .6429.|The stump separated too few cases. The deep tree fit training almost perfectly and generalized poorly. Keep depth 4.|
|Forest leaf size|Training AUC 1.0000 at leaf 1 and .9477 at leaf 10. Fold AUC .8408 and .8380.|Larger leaves reduced memorisation without helping held-out folds. Keep leaf 1 and report the gap.|
|Learning curve|Forest fold AUC rose from .7936 at 255 rows to .8395 at 2,553. Training stayed 1.0.|High variance. More data would probably help.|
|Validation comparison|Forest fold AUC .8408, logistic .8338. Forest validation AUC .8482. NumPy and sklearn KNN agreed on every validation label at k = 51, both AUC .8335.|Forest selected. The lead over logistic regression is within one fold standard deviation.|
|Cost search|Cutoff .275 reduced validation cost to 443.|Extra referrals were cheaper than misses at the assumed ratio. Freeze before testing.|
|Cutoff stability|200 bootstrap resamples gave cutoffs from .085 to .35 (5th to 95th percentile), median .255.|The chosen value is one reasonable point on a flat cost curve. Report the range.|
|First robustness attempt|Pandas tried to align a vector of column scales with an entire noise matrix and raised a length error.|Convert scales to a NumPy array for column-wise broadcasting. Reran unchanged model selection and seeds before scoring the holdout.|
|Final evaluation|Clean cost 409, missing 530, noise 442, alcohol shift 454.|Missing values increased misses. Noise and shift increased false alarms. No subsequent tuning.|
