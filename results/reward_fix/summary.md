# Reward fix: structural-alert validity gate

The hackability check found the reward preferring hand-built Michael acceptors to its own sampled median. No reweighting can fix that: each weighted component independently rated them acceptable. The fix is a second validity gate, applied like the similarity floor.

A fix has to be cheap as well as effective, so the deciding numbers are how much of the legitimate population it rejects and whether it rejects any starting lead. A gate that rejects a lead is unusable: that lead could not clear its own reward.

| variant        |   hacks_beating_median |   samples_rejected |   samples_total |   pct_legit_rejected |   leads_rejected |   median_reward_before |   median_reward_after |
|:---------------|-----------------------:|-------------------:|----------------:|---------------------:|-----------------:|-----------------------:|----------------------:|
| none           |                      4 |                  0 |            1000 |                  0   |                0 |                  0.176 |                 0.046 |
| pains          |                      4 |                 24 |            1000 |                  2.4 |                0 |                  0.176 |                 0.046 |
| brenk          |                      0 |                159 |            1000 |                 15.9 |                1 |                  0.176 |                 0.046 |
| pains+brenk    |                      0 |                172 |            1000 |                 17.2 |                1 |                  0.176 |                 0.046 |
| reactive       |                      3 |                 26 |            1000 |                  2.6 |                1 |                  0.176 |                 0.046 |
| pains+reactive |                      3 |                 49 |            1000 |                  4.9 |                1 |                  0.176 |                 0.046 |

**No variant both kills every hack and spares every lead.**

**Note added 2026-12-21.** That conclusion is about this variant sweep, not about the
configuration that shipped, and two things reconcile them. The lead this table counts as
rejected is CHEMBL211514, which was disqualified for exactly that reason and replaced by
CHEMBL84347 on 2026-11-25 (`docs/03` question 1), so the adopted `reactive` set
disqualifies none of the current ten leads. The `hacks_beating_median` column counts
hacks before gate eligibility is recomputed; against the deployed gate, 0 of 5 eligible
hacks beat the gate-passing median (`results/bestofn_final2/verdict.json`, and `docs/01`
change 5 for the full account). Nothing in the table above has been altered.