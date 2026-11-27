# Viva preparation: likely questions and short answers

Every team member should be able to answer all of these.

1. **Why is this a machine-learning problem?** Malignancy is a combination of 30 correlated measurements. The best single-feature rule gets F1 0.837; logistic regression gets 0.950 on the same test set.
2. **Why standardise?** Features live on very different scales (area in hundreds, smoothness below 1). Without it RBF-SVM F1 drops from 0.967 to 0.826. It is fitted inside the pipeline, on training folds only, so nothing leaks.
3. **Why three splits?** Train fits and tunes (5-fold CV), validation picks the model and the threshold, test is read once for the final numbers.
4. **Why logistic regression, when the SVM scored higher on test?** Selection is by validation ROC-AUC, then validation F1, then the simpler model. Switching after seeing test would be test-set tuning. The gap is 3 patients out of 114 and inside the bootstrap interval; repeated CV puts both at F1 about 0.97.
5. **Why is recall emphasised?** A missed malignancy is costlier than a false alarm. That is why we tuned the threshold with F2.
6. **What does lowering the threshold do?** Threshold 0.26 instead of 0.50: test misses 4 to 2, false alarms 0 to 1. One split, so encouraging not proven.
7. **Which objective failed?** O3 at the default threshold (recall 0.905 < 0.95). It passes only after threshold tuning.
8. **Why no deep learning?** We have 30 extracted measurements, not images, and 569 rows. CNNs need far more data.
9. **What are the errors?** 14 out-of-fold errors (10 misses, 4 false alarms). Misses are small tumours (median radius 13.8) that look benign. The explanation for false alarms is a hypothesis, not confirmed.
10. **Biggest limitations?** One dataset, small test set, no external validation, CV slightly optimistic because hyper-parameters were tuned on the training split. Not a clinical tool.
11. **What does ROC-AUC mean?** Probability that a random malignant case scores higher than a random benign one. 0.994 here, 0.953 for the rule.
12. **How do I reproduce it?** `pip install -r requirements.txt`, then `python run_experiments.py` (about 2 minutes). Everything is seeded with 42.
