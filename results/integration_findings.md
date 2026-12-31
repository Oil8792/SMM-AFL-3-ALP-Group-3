# Integration findings

1. Across the 10 largest reply communities (≥ 30 comments, 5,771 comments), the share of comments predicted as bad-faith attacks ranges from 6.8% (C11, n=410) to 27.2% (C6, n=525); χ²(18) = 225.8, p = 6.65e-38, Cramér's V = 0.14. This is an association based on model predictions (Japanese BERT). Shuffling community membership across authors (2,000 times, so that one author counts once) gives p = 0.0005. NMI between community and video is 0.49. Communities only partly follow videos.

2. Bridge accounts (n=859) have an average predicted bad-faith share of 15.0%, compared with 14.7% for non-bridge accounts (n=5,521): 0.2 percentage points higher, permutation p = 0.853, not distinguishable from chance on this dataset. This is an association based on model predictions. Controlling for activity (only accounts with at least 2 comments): bridges 16.3% (n=685) vs others 13.5% (n=2,009), permutation p = 0.0065.
