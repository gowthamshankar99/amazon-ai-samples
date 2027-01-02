# Scoring report

**fine-tuned** vs **original**: 82.0% -> 92.7% correct (+10.7 points). On the 3080 rows both answered it fixed 418 and broke 89 (z = 14.6, p = 2.4e-48).

| Run | Thinking | Rows | Correct | 95% range | Median output tokens | Median seconds | Not valid | Cut off |
|---|---|---|---|---|---|---|---|---|
| original | on | 3080 | 82.0% | 80.6-83.3% | 133 | 3.47 | 1 | 0 |
| original-no-thinking | off | 3080 | 65.8% | 64.1-67.5% | 6 | 1.1 | 61 | 0 |
| fine-tuned | off | 3080 | 92.7% | 91.7-93.5% | 6 | 1.2 | 2 | 0 |

| Merge | Value |
|---|---|
| adapter | /work/checkpoints/banking77/epoch_3_step_1799/model |
| tensors merged | 256 |
| scale (alpha / r) | 2.0 |
| weight files rewritten / unchanged | 64 / 1 |
| update lost to rounding, mean | 0.047 |
| update lost to rounding, max | 0.100 |

![Share of correct answers, with the range chance alone allows (95%).](accuracy.png)
![The same rows, answered by both models. |z| of 2 or more is a real difference, not chance.](fixed-and-broken.png)
![Accuracy of each label before and after. Labels with few rows move in large steps.](labels.png)
![Tokens the model wrote, thinking included; they drive time and cost. Box: the middle half of the answers; whiskers: up to 1.5 box widths beyond it.](output-tokens.png)
![Time from request to answer, at each run's own concurrency. Box and whiskers as above.](seconds.png)
![Answers that are not a valid answer at all, or stopped at the output limit.](unusable.png)
![Loss during fine-tuning. Decide with the score, not the loss.](loss.png)
