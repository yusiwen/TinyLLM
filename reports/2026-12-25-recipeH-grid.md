# Recipe H RM soups and final outcome (PLAN §15.21)

All soups dev-only scored; selection by highest eligible dev accuracy (dev SFT ratio ≤1.03, acc ≥0.95, families ≥0.70).

| candidate | mix | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible |
|---|---|---|---|---|---|
| H1 | G1 .95 + P3 .05 | 0.9660 | 1.0000 / 0.9120 / 0.9900 / 0.9267 | 1.0112 | True |
| H2 | G1 .90 + P3 .10 | 0.9655 | 1.0000 / 0.9100 / 0.9900 / 0.9267 | 1.0122 | True |
| H3 | G1 .85 + P3 .15 | 0.9650 | 1.0000 / 0.9120 / 0.9900 / 0.9200 | 1.0141 | True |
| H4 | G1 .80 + P3 .20 | 0.9640 | 1.0000 / 0.9080 / 0.9900 / 0.9200 | 1.0168 | True |
| H5 | G1 .50 + F4 .50 | 0.9700 | 1.0000 / 0.9240 / 1.0000 / 0.9267 | 1.0111 | True |
| H6 | G1 .75 + F4 .25 | 0.9690 | 1.0000 / 0.9200 / 1.0000 / 0.9267 | 1.0109 | True |

H5 selected on highest dev accuracy 0.9700; held-out single read **0.97125** (families .997/.928/1.000/.93); retention pair .958080, bpb .404796, checklist 12/12, length .998×/.991× all pass → retention_met true; **RM bar not met** on accuracy (0.00225 short); PPO not run (gate closed).
