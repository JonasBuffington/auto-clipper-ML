# Data Analysis Report

**Generated:** 2025-11-21 22:17:37.051747

---


## Dataset Summary

- **Total Samples:** 3,286
- **Clips:** 896 (27.27%)
- **Non-Clips:** 2,390 (72.73%)
- **Unique VODs:** 2
- **Features:** 10


## Statistical Significance Tests

Features ranked by effect size (Cohen's d):


| Feature | p-value | Significant? | Effect Size (d) | Correlation |
|---------|---------|--------------|-----------------|-------------|
| avg_msg_length | 0.0000 | YES | -0.495 | -0.209 |
| msg_count | 0.0000 | YES | 0.450 | 0.200 |
| msgs_per_sec | 0.0000 | YES | 0.450 | 0.200 |
| unique_chatters | 0.0000 | YES | 0.446 | 0.198 |
| emote_ratio | 0.0000 | YES | 0.395 | 0.178 |
| caps_ratio | 0.0000 | YES | 0.372 | 0.168 |
| gini_coefficient | 0.0000 | YES | 0.168 | 0.073 |
| question_ratio | 0.0002 | YES | 0.147 | 0.069 |
| chatter_ratio | 0.1754 | NO | -0.049 | -0.022 |
| sentiment_score | 0.4899 | NO | 0.023 | 0.010 |


## Key Findings


### Highly Significant Features (p < 0.001)

- **msg_count**: higher in clips (d=0.45, r=0.200)
- **msgs_per_sec**: higher in clips (d=0.45, r=0.200)
- **unique_chatters**: higher in clips (d=0.45, r=0.198)
- **avg_msg_length**: lower in clips (d=-0.50, r=-0.209)
- **caps_ratio**: higher in clips (d=0.37, r=0.168)
- **question_ratio**: higher in clips (d=0.15, r=0.069)
- **emote_ratio**: higher in clips (d=0.40, r=0.178)
- **gini_coefficient**: higher in clips (d=0.17, r=0.073)


### Non-Significant Features (p > 0.05)

- chatter_ratio (p=0.175)
- sentiment_score (p=0.490)