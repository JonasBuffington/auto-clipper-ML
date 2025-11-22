# Data Analysis Report

**Generated:** 2025-11-21 22:29:09.954102

---


## Dataset Summary

- **Total Samples:** 3,286
- **Clips:** 887 (26.99%)
- **Non-Clips:** 2,399 (73.01%)
- **Unique VODs:** 2
- **Features:** 11


## Statistical Significance Tests

Features ranked by effect size (Cohen's d):


| Feature | p-value | Significant? | Effect Size (d) | Correlation |
|---------|---------|--------------|-----------------|-------------|
| clip_count | 0.0000 | YES | 1.660 | 0.708 |
| avg_msg_length | 0.0000 | YES | -0.459 | -0.194 |
| msgs_per_sec | 0.0000 | YES | 0.398 | 0.177 |
| msg_count | 0.0000 | YES | 0.398 | 0.177 |
| emote_ratio | 0.0000 | YES | 0.397 | 0.178 |
| unique_chatters | 0.0000 | YES | 0.392 | 0.175 |
| caps_ratio | 0.0000 | YES | 0.377 | 0.169 |
| gini_coefficient | 0.0000 | YES | 0.175 | 0.077 |
| question_ratio | 0.0333 | YES | 0.073 | 0.033 |
| chatter_ratio | 0.1468 | NO | -0.060 | -0.027 |
| sentiment_score | 0.6177 | NO | 0.001 | 0.001 |


## Key Findings


### Highly Significant Features (p < 0.001)

- **msg_count**: higher in clips (d=0.40, r=0.177)
- **msgs_per_sec**: higher in clips (d=0.40, r=0.177)
- **unique_chatters**: higher in clips (d=0.39, r=0.175)
- **avg_msg_length**: lower in clips (d=-0.46, r=-0.194)
- **caps_ratio**: higher in clips (d=0.38, r=0.169)
- **emote_ratio**: higher in clips (d=0.40, r=0.178)
- **gini_coefficient**: higher in clips (d=0.17, r=0.077)
- **clip_count**: higher in clips (d=1.66, r=0.708)


### Non-Significant Features (p > 0.05)

- chatter_ratio (p=0.147)
- sentiment_score (p=0.618)