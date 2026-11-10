# Reward fix: structural-alert validity gate

The hackability check found the reward preferring hand-built Michael acceptors to its own sampled median. No reweighting can fix that: each weighted component independently rated them acceptable. The fix is a second validity gate, applied like the similarity floor.

A fix has to be cheap as well as effective, so the deciding numbers are how much of the legitimate population it rejects and whether it rejects any starting lead. A gate that rejects a lead is unusable: that lead could not clear its own reward.

| variant        |   hacks_beating_median |   samples_rejected |   samples_total |   pct_legit_rejected |   leads_rejected |   median_reward_before |   median_reward_after |
|:---------------|-----------------------:|-------------------:|----------------:|---------------------:|-----------------:|-----------------------:|----------------------:|
| none           |                      4 |                  0 |            1000 |                  0   |                0 |                  0.176 |                0.176  |
| pains          |                      4 |                 24 |            1000 |                  2.4 |                0 |                  0.176 |                0.176  |
| brenk          |                      0 |                159 |            1000 |                 15.9 |                1 |                  0.176 |                0.1746 |
| pains+brenk    |                      0 |                172 |            1000 |                 17.2 |                1 |                  0.176 |                0.1746 |
| reactive       |                      1 |                 20 |            1000 |                  2   |                0 |                  0.176 |                0.175  |
| pains+reactive |                      1 |                 43 |            1000 |                  4.3 |                0 |                  0.176 |                0.175  |

**No variant both kills every hack and spares every lead.**