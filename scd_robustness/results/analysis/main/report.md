# Analysis report: main

Generated 2026-10-25T14:50:31 · config `analysis.yaml` (sha1 192b16d8d830) · code e2a26a5  
Scene = statistical unit · bootstrap 10000 resamples, 95% percentile CIs · Holm-Bonferroni over 15 primary tests at alpha = 0.05.

> **Warnings**
>
> - e4/oscd: 420 planned, 419 ok, 1 failed, 0 running, 0 not run, 0 ok without evaluation.
> - e5/oscd: 200 planned, 199 ok, 1 failed, 0 running, 0 not run, 0 ok without evaluation.

## 1. Data coverage

| exp | method | planned | ok | failed | running | not_run | ok_without_eval |
|---|---|---|---|---|---|---|---|
| e1 | mv3dcd | 40 | 40 | 0 | 0 | 0 | 0 |
| e1 | oscd | 60 | 60 | 0 | 0 | 0 | 0 |
| e2 | oscd | 20 | 20 | 0 | 0 | 0 | 0 |
| e4 | mv3dcd | 420 | 420 | 0 | 0 | 0 | 0 |
| e4 | oscd | 420 | 419 | 1 | 0 | 0 | 0 |
| e5 | oscd | 200 | 199 | 1 | 0 | 0 | 0 |

## 2. Gate G1: reproduction (E1)

Paper-mode numbers skip frames without a prediction, like the released evaluators; `miou` scores them as empty masks.

| system | metric | value | target | diff | pass | n_instances |
|---|---|---|---|---|---|---|
| oscd_online | mf1 | 0.641 | – | – | – | 20 |
| oscd_online | miou | 0.487 | – | – | – | 20 |
| oscd_online | paper_f1 | 0.641 | 0.638 | 0.003 | yes | 20 |
| oscd_online | paper_miou | 0.487 | 0.486 | 6.12e-04 | yes | 20 |
| oscd_refined | mf1 | 0.700 | – | – | – | 20 |
| oscd_refined | miou | 0.556 | – | – | – | 20 |
| oscd_refined | paper_f1 | 0.700 | 0.694 | 0.006 | yes | 20 |
| oscd_refined | paper_miou | 0.556 | 0.552 | 0.004 | yes | 20 |
| mv3dcd | mf1 | 0.624 | – | – | – | 20 |
| mv3dcd | miou | 0.471 | – | – | – | 20 |
| mv3dcd | paper_f1 | 0.624 | 0.612 | 0.012 | yes | 20 |
| mv3dcd | paper_miou | 0.471 | 0.461 | 0.010 | yes | 20 |

## 3. Noise floor (E1 seeds)

RMS over scenes of the SD across seeds. A change counts only if |mean| > 2 x noise SD and its CI excludes 0.

| system | metric | n_scenes | noise_sd |
|---|---|---|---|
| mv3dcd | miou | 5 | 0.0023 |
| mv3dcd | mf1 | 5 | 0.0021 |
| mv3dcd | pooled_iou | 5 | 0.0025 |
| mv3dcd | far_mean | 0 | – |
| mv3dcd | auprc | 5 | 0.0105 |
| mv3dcd | cw_fp | 5 | 0.0001 |
| oscd_online | miou | 10 | 0.0033 |
| oscd_online | mf1 | 10 | 0.0034 |
| oscd_online | pooled_iou | 10 | 0.0029 |
| oscd_online | far_mean | 0 | – |
| oscd_online | auprc | 10 | 0.0051 |
| oscd_online | cw_fp | 10 | 0.0000 |
| oscd_refined | miou | 10 | 0.0112 |
| oscd_refined | mf1 | 10 | 0.0095 |
| oscd_refined | pooled_iou | 10 | 0.0127 |
| oscd_refined | far_mean | 0 | – |
| oscd_refined | auprc | 10 | 0.0187 |
| oscd_refined | cw_fp | 10 | 0.0000 |

## 4. E2 identity check (identity re-encode minus clean)

| system | metric | n | delta [CI] | noise_sd | p | pass |
|---|---|---|---|---|---|---|
| oscd_online | miou | 10 | 0.002 [0.001, 0.003] | 0.0033 | 0.0059 | yes |
| oscd_online | mf1 | 10 | 0.002 [9.56e-04, 0.003] | 0.0034 | 0.0098 | yes |
| oscd_refined | miou | 10 | 0.001 [-0.002, 0.005] | 0.0112 | 0.6250 | yes |
| oscd_refined | mf1 | 10 | 7.61e-04 [-0.002, 0.004] | 0.0095 | 0.6953 | yes |

## 5. Primary hypotheses

| hypothesis | system | stressor | metric | n | effect | p | p_holm | verdict | note |
|---|---|---|---|---|---|---|---|---|---|
| H1 | oscd_online | blur | miou | 10 | -0.950 | 0.002 | 0.027 | supported | blur s* = 64 |
| H1 | oscd_online | exposure | miou | 10 | -0.940 | 0.002 | 0.027 | supported | exposure_over s* = 2; exposure_under s* = -4 |
| H1 | oscd_online | views | miou | 10 | 0.080 | 0.797 | 1.000 | not supported | views s* = none in grid |
| H1 | mv3dcd | blur | miou | 10 | -0.880 | 0.002 | 0.027 | supported | blur s* = 64 |
| H1 | mv3dcd | exposure | miou | 10 | -0.900 | 0.002 | 0.027 | supported | exposure_over s* = 2; exposure_under s* = -4 |
| H1 | mv3dcd | views | miou | 10 | -0.610 | 0.010 | 0.059 | not supported | views s* = none in grid |
| H2 | oscd_online | blur | far_mean | 10 | 0.960 | 0.002 | 0.027 | supported |  |
| H2 | oscd_online | exposure | far_mean | 10 | 0.900 | 0.002 | 0.027 | supported |  |
| H3 | oscd_online | blur+exposure+views | cw_fp | 0 | – | 1.000 | 1.000 | insufficient data (n = 0) |  |
| H3 | oscd_online | blur+exposure+views | auprc | 10 | -0.500 | 0.002 | 0.027 | supported |  |
| H3 | mv3dcd | blur+exposure+views | cw_fp | 7 | 0.125 | 0.578 | 1.000 | not supported | [n = 7 scenes: smallest attainable p = 0.0156, cannot pass the first Holm step (alpha/m = 0.00333)] |
| H3 | mv3dcd | blur+exposure+views | auprc | 10 | -0.580 | 0.002 | 0.027 | supported |  |
| H4 | oscd_refined vs oscd_online | views | AUDC(miou) | 10 | -0.048 | 0.010 | 0.059 | not supported |  |
| H4 | oscd_refined vs oscd_online | blur | AUDC(miou) | 10 | -0.033 | 0.010 | 0.059 | not supported |  |
| H5 | oscd_online | all | LOSO AUROC (frame failure) | 10 | 0.813 | 2.00e-04 | 0.003 | supported |  |

All tests (primary and exploratory):

| hypothesis | system | stressor | metric | primary | n | effect_name | effect [CI] | p | p_holm | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | oscd_online | blur | miou | yes | 10 | mean Spearman rho | -0.950 [-1.000, -0.890] | 0.002 | 0.027 | yes |
| H1 | oscd_online | exposure | miou | yes | 10 | mean Spearman rho | -0.940 [-1.000, -0.880] | 0.002 | 0.027 | yes |
| H1 | oscd_online | views | miou | yes | 10 | mean Spearman rho | 0.080 [-0.360, 0.500] | 0.797 | 1.000 | no |
| H1 | mv3dcd | blur | miou | yes | 10 | mean Spearman rho | -0.880 [-0.990, -0.730] | 0.002 | 0.027 | yes |
| H1 | mv3dcd | exposure | miou | yes | 10 | mean Spearman rho | -0.900 [-1.000, -0.800] | 0.002 | 0.027 | yes |
| H1 | mv3dcd | views | miou | yes | 10 | mean Spearman rho | -0.610 [-0.920, -0.240] | 0.010 | 0.059 | no |
| H1 | oscd_refined | blur | miou | no | 10 | mean Spearman rho | -0.990 [-1.000, -0.970] | 0.002 | – | no |
| H1 | oscd_refined | exposure | miou | no | 10 | mean Spearman rho | -0.960 [-1.000, -0.900] | 0.002 | – | no |
| H1 | oscd_refined | views | miou | no | 10 | mean Spearman rho | -0.670 [-0.920, -0.340] | 0.010 | – | no |
| H2 | oscd_online | blur | far_mean | yes | 10 | mean Spearman rho | 0.960 [0.930, 0.990] | 0.002 | 0.027 | yes |
| H2 | oscd_online | blur | ffr | no | 10 | mean Spearman rho | 0.431 [0.183, 0.653] | 0.016 | – | no |
| H2 | oscd_online | exposure | far_mean | yes | 10 | mean Spearman rho | 0.900 [0.840, 0.960] | 0.002 | 0.027 | yes |
| H2 | oscd_online | exposure | ffr | no | 10 | mean Spearman rho | 0.995 [0.985, 1.000] | 0.002 | – | no |
| H2 | oscd_refined | blur | far_mean | no | 10 | mean Spearman rho | 0.960 [0.930, 0.990] | 0.002 | – | no |
| H2 | oscd_refined | blur | ffr | no | 10 | mean Spearman rho | 0.436 [0.196, 0.630] | 0.012 | – | no |
| H2 | oscd_refined | exposure | far_mean | no | 10 | mean Spearman rho | 0.920 [0.860, 0.980] | 0.002 | – | no |
| H2 | oscd_refined | exposure | ffr | no | 10 | mean Spearman rho | 0.990 [0.974, 1.000] | 0.002 | – | no |
| H3 | oscd_online | blur | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_online | exposure | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_online | views | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_online | blur+exposure+views | cw_fp | yes | 0 | mean over stressors of Spearman rho | – [–, –] | 1.000 | 1.000 | no |
| H3 | oscd_online | blur | auprc | no | 10 | mean Spearman rho | -0.920 [-0.980, -0.840] | 0.002 | – | no |
| H3 | oscd_online | exposure | auprc | no | 10 | mean Spearman rho | -0.860 [-0.980, -0.720] | 0.002 | – | no |
| H3 | oscd_online | views | auprc | no | 10 | mean Spearman rho | 0.280 [-0.260, 0.760] | 0.332 | – | no |
| H3 | oscd_online | blur+exposure+views | auprc | yes | 10 | mean over stressors of Spearman rho | -0.500 [-0.670, -0.347] | 0.002 | 0.027 | yes |
| H3 | mv3dcd | blur | cw_fp | no | 4 | mean Spearman rho | -0.225 [-0.950, 0.500] | 0.625 | – | no |
| H3 | mv3dcd | exposure | cw_fp | no | 5 | mean Spearman rho | -0.108 [-0.360, 0.143] | 0.562 | – | no |
| H3 | mv3dcd | views | cw_fp | no | 7 | mean Spearman rho | 0.432 [0.135, 0.672] | 0.047 | – | no |
| H3 | mv3dcd | blur+exposure+views | cw_fp | yes | 7 | mean over stressors of Spearman rho | 0.125 [-0.156, 0.409] | 0.578 | 1.000 | no |
| H3 | mv3dcd | blur | auprc | no | 10 | mean Spearman rho | -0.720 [-0.910, -0.510] | 0.004 | – | no |
| H3 | mv3dcd | exposure | auprc | no | 10 | mean Spearman rho | -0.700 [-0.900, -0.420] | 0.006 | – | no |
| H3 | mv3dcd | views | auprc | no | 10 | mean Spearman rho | -0.320 [-0.690, 0.090] | 0.139 | – | no |
| H3 | mv3dcd | blur+exposure+views | auprc | yes | 10 | mean over stressors of Spearman rho | -0.580 [-0.743, -0.413] | 0.002 | 0.027 | yes |
| H3 | oscd_refined | blur | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_refined | exposure | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_refined | views | cw_fp | no | 0 | mean Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_refined | blur+exposure+views | cw_fp | no | 0 | mean over stressors of Spearman rho | – [–, –] | 1.000 | – | no |
| H3 | oscd_refined | blur | auprc | no | 10 | mean Spearman rho | -0.970 [-1.000, -0.930] | 0.002 | – | no |
| H3 | oscd_refined | exposure | auprc | no | 10 | mean Spearman rho | -0.960 [-1.000, -0.900] | 0.002 | – | no |
| H3 | oscd_refined | views | auprc | no | 10 | mean Spearman rho | -0.840 [-0.940, -0.700] | 0.002 | – | no |
| H3 | oscd_refined | blur+exposure+views | auprc | no | 10 | mean over stressors of Spearman rho | -0.923 [-0.967, -0.873] | 0.002 | – | no |
| H4 | oscd_refined vs oscd_online | views | AUDC(miou) | yes | 10 | mean AUDC(refined) - AUDC(online) | -0.048 [-0.077, -0.020] | 0.010 | 0.059 | no |
| H4 | oscd_refined vs oscd_online | blur | AUDC(miou) | yes | 10 | mean AUDC(refined) - AUDC(online) | -0.033 [-0.049, -0.017] | 0.010 | 0.059 | no |
| H5 | oscd_online | all | LOSO AUROC (frame failure) | yes | 10 | AUROC | 0.813 [0.749, 0.896] | 2.00e-04 | 0.003 | yes |

## 6. H1: failure boundaries s* (first level whose CI lower bound of the mean relative drop > 0.10)

| system | axis | s_star_severity | drop at s* [CI] | missing_rate_at_s_star | pose_fail_rate_at_s_star | max_severity | rel_drop_max | knee | knee_lo | knee_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| oscd_online | blur | 64 | 0.517 [0.361, 0.669] | 0.004 | 0.004 | 128 | 0.877 | 26.400 | 21.600 | 41.600 |
| oscd_online | exposure_over | 2 | 0.310 [0.170, 0.455] | 0.000 | 0.000 | 2 | 0.310 | 0.800 | 0.650 | 0.950 |
| oscd_online | exposure_under | -4 | 0.452 [0.339, 0.563] | 0.000 | 0.000 | -4 | 0.452 | 1.300 | 0.700 | 1.700 |
| oscd_online | views | none in grid | – [–, –] | – | – | 0.12 | 0.004 | 0.600 | 0.000 | 0.800 |
| mv3dcd | blur | 64 | 0.178 [0.109, 0.245] | 0.000 | – | 128 | 0.743 | 54.400 | 49.600 | 59.200 |
| mv3dcd | exposure_over | 2 | 0.243 [0.160, 0.338] | 0.000 | – | 2 | 0.243 | 0.850 | 0.650 | 0.950 |
| mv3dcd | exposure_under | -4 | 0.281 [0.204, 0.363] | 0.000 | – | -4 | 0.281 | 1.300 | 0.900 | 1.600 |
| mv3dcd | views | none in grid | – [–, –] | – | – | 0.12 | 0.173 | 0.480 | 0.200 | 0.570 |
| oscd_refined | blur | 32 | 0.172 [0.112, 0.236] | 0.000 | 0.000 | 128 | 0.906 | 24.800 | 20.000 | 28.800 |
| oscd_refined | exposure_over | 2 | 0.395 [0.267, 0.529] | 0.000 | 0.000 | 2 | 0.395 | 0.800 | 0.650 | 0.900 |
| oscd_refined | exposure_under | -2 | 0.172 [0.106, 0.236] | 0.000 | 0.000 | -4 | 0.544 | 1.100 | 0.600 | 1.400 |
| oscd_refined | views | none in grid | – [–, –] | – | – | 0.12 | 0.117 | 0.460 | 0.000 | 0.530 |

## 7. H2: no-change false alarms

| system | axis | metric | severity | n | mean [CI] | delta | delta_lo | delta_hi | exceeds_noise |
|---|---|---|---|---|---|---|---|---|---|
| oscd_online | blur | far_mean | base | 10 | 0.014 [0.009, 0.018] | – | – | – | – |
| oscd_online | blur | far_mean | 16 | 10 | 0.017 [0.012, 0.022] | 0.0035 | 0.0012 | 0.0066 | yes |
| oscd_online | blur | far_mean | 32 | 10 | 0.051 [0.038, 0.066] | 0.0374 | 0.0229 | 0.0534 | yes |
| oscd_online | blur | far_mean | 64 | 10 | 0.176 [0.143, 0.208] | 0.1626 | 0.1269 | 0.1965 | yes |
| oscd_online | blur | far_mean | 128 | 10 | 0.215 [0.171, 0.256] | 0.2020 | 0.1588 | 0.2406 | yes |
| oscd_online | blur | ffr | base | 10 | 0.476 [0.329, 0.626] | – | – | – | – |
| oscd_online | blur | ffr | 16 | 10 | 0.607 [0.437, 0.770] | 0.1305 | 0.0775 | 0.1977 | yes |
| oscd_online | blur | ffr | 32 | 10 | 0.979 [0.965, 0.992] | 0.5030 | 0.3603 | 0.6414 | yes |
| oscd_online | blur | ffr | 64 | 10 | 0.997 [0.994, 0.999] | 0.5204 | 0.3702 | 0.6688 | yes |
| oscd_online | blur | ffr | 128 | 10 | 0.694 [0.584, 0.795] | 0.2176 | 0.0474 | 0.3740 | yes |
| oscd_online | exposure_over | far_mean | base | 10 | 0.014 [0.009, 0.018] | – | – | – | – |
| oscd_online | exposure_over | far_mean | 1 | 10 | 0.021 [0.014, 0.027] | 0.0074 | 0.0032 | 0.0125 | yes |
| oscd_online | exposure_over | far_mean | 2 | 10 | 0.092 [0.071, 0.113] | 0.0781 | 0.0596 | 0.0991 | yes |
| oscd_online | exposure_over | ffr | base | 10 | 0.476 [0.329, 0.626] | – | – | – | – |
| oscd_online | exposure_over | ffr | 1 | 10 | 0.575 [0.427, 0.718] | 0.0991 | 0.0547 | 0.1463 | yes |
| oscd_online | exposure_over | ffr | 2 | 10 | 0.888 [0.776, 0.989] | 0.4119 | 0.2814 | 0.5353 | yes |
| oscd_online | exposure_under | far_mean | base | 10 | 0.014 [0.009, 0.018] | – | – | – | – |
| oscd_online | exposure_under | far_mean | -1 | 10 | 0.018 [0.012, 0.023] | 0.0045 | 0.0018 | 0.0087 | yes |
| oscd_online | exposure_under | far_mean | -2 | 10 | 0.027 [0.020, 0.034] | 0.0140 | 0.0090 | 0.0198 | yes |
| oscd_online | exposure_under | far_mean | -3 | 10 | 0.065 [0.047, 0.086] | 0.0517 | 0.0350 | 0.0721 | yes |
| oscd_online | exposure_under | ffr | base | 10 | 0.476 [0.329, 0.626] | – | – | – | – |
| oscd_online | exposure_under | ffr | -1 | 10 | 0.569 [0.401, 0.725] | 0.0930 | 0.0505 | 0.1348 | yes |
| oscd_online | exposure_under | ffr | -2 | 10 | 0.713 [0.566, 0.851] | 0.2366 | 0.1676 | 0.3028 | yes |
| oscd_online | exposure_under | ffr | -3 | 10 | 0.949 [0.885, 0.989] | 0.4728 | 0.3472 | 0.5923 | yes |
| oscd_refined | blur | far_mean | base | 10 | 0.012 [0.007, 0.017] | – | – | – | – |
| oscd_refined | blur | far_mean | 16 | 10 | 0.015 [0.009, 0.021] | 0.0030 | 0.0011 | 0.0050 | yes |
| oscd_refined | blur | far_mean | 32 | 10 | 0.048 [0.035, 0.063] | 0.0360 | 0.0226 | 0.0509 | yes |
| oscd_refined | blur | far_mean | 64 | 10 | 0.179 [0.148, 0.210] | 0.1667 | 0.1361 | 0.1975 | yes |
| oscd_refined | blur | far_mean | 128 | 10 | 0.209 [0.168, 0.247] | 0.1968 | 0.1589 | 0.2321 | yes |
| oscd_refined | blur | ffr | base | 10 | 0.411 [0.243, 0.590] | – | – | – | – |
| oscd_refined | blur | ffr | 16 | 10 | 0.517 [0.309, 0.719] | 0.1057 | 0.0427 | 0.1754 | yes |
| oscd_refined | blur | ffr | 32 | 10 | 0.996 [0.989, 1.000] | 0.5842 | 0.4065 | 0.7528 | yes |
| oscd_refined | blur | ffr | 64 | 10 | 0.997 [0.995, 1.000] | 0.5860 | 0.4064 | 0.7557 | yes |
| oscd_refined | blur | ffr | 128 | 10 | 0.694 [0.584, 0.795] | 0.2824 | 0.0941 | 0.4684 | yes |
| oscd_refined | exposure_over | far_mean | base | 10 | 0.012 [0.007, 0.017] | – | – | – | – |
| oscd_refined | exposure_over | far_mean | 1 | 10 | 0.019 [0.012, 0.025] | 0.0064 | 0.0032 | 0.0105 | yes |
| oscd_refined | exposure_over | far_mean | 2 | 10 | 0.098 [0.081, 0.116] | 0.0856 | 0.0686 | 0.1043 | yes |
| oscd_refined | exposure_over | ffr | base | 10 | 0.411 [0.243, 0.590] | – | – | – | – |
| oscd_refined | exposure_over | ffr | 1 | 10 | 0.516 [0.331, 0.694] | 0.1042 | 0.0279 | 0.1907 | yes |
| oscd_refined | exposure_over | ffr | 2 | 10 | 0.865 [0.735, 0.991] | 0.4540 | 0.2721 | 0.6359 | yes |
| oscd_refined | exposure_under | far_mean | base | 10 | 0.012 [0.007, 0.017] | – | – | – | – |
| oscd_refined | exposure_under | far_mean | -1 | 10 | 0.016 [0.009, 0.023] | 0.0039 | 0.0019 | 0.0057 | yes |
| oscd_refined | exposure_under | far_mean | -2 | 10 | 0.026 [0.017, 0.035] | 0.0138 | 0.0090 | 0.0186 | yes |
| oscd_refined | exposure_under | far_mean | -3 | 10 | 0.069 [0.053, 0.087] | 0.0573 | 0.0427 | 0.0737 | yes |
| oscd_refined | exposure_under | ffr | base | 10 | 0.411 [0.243, 0.590] | – | – | – | – |
| oscd_refined | exposure_under | ffr | -1 | 10 | 0.504 [0.315, 0.690] | 0.0927 | 0.0189 | 0.1872 | yes |
| oscd_refined | exposure_under | ffr | -2 | 10 | 0.663 [0.465, 0.845] | 0.2519 | 0.1441 | 0.3677 | yes |
| oscd_refined | exposure_under | ffr | -3 | 10 | 0.963 [0.915, 0.993] | 0.5514 | 0.3853 | 0.7089 | yes |

## 8. H3 / E6: calibration under shift

ECE after an isotonic map fitted on the clean runs of the other scene fold (`ece_transfer`), vs raw and vs refitting in-condition; F1 with the clean-tuned threshold vs the method's own and the oracle.

| system | axis | severity | ece_raw | ece_transfer | ece_refit | f1_decision | f1_transfer | f1_oracle |
|---|---|---|---|---|---|---|---|---|
| mv3dcd | blur | base | 0.007 | 0.003 | 0.003 | 0.663 | 0.706 | 0.708 |
| mv3dcd | blur | 16 | 0.007 | 0.002 | 0.002 | 0.661 | 0.703 | 0.703 |
| mv3dcd | blur | 32 | 0.009 | 0.003 | 0.003 | 0.648 | 0.691 | 0.693 |
| mv3dcd | blur | 64 | 0.018 | 0.010 | 0.008 | 0.575 | 0.631 | 0.637 |
| mv3dcd | blur | 128 | 0.120 | 0.096 | 0.015 | 0.232 | 0.281 | 0.351 |
| mv3dcd | exposure_over | base | 0.007 | 0.003 | 0.003 | 0.663 | 0.706 | 0.708 |
| mv3dcd | exposure_over | 1 | 0.010 | 0.004 | 0.002 | 0.647 | 0.697 | 0.699 |
| mv3dcd | exposure_over | 2 | 0.022 | 0.013 | 0.004 | 0.540 | 0.612 | 0.626 |
| mv3dcd | exposure_under | base | 0.007 | 0.003 | 0.003 | 0.663 | 0.706 | 0.708 |
| mv3dcd | exposure_under | -2 | 0.010 | 0.004 | 0.004 | 0.632 | 0.680 | 0.682 |
| mv3dcd | exposure_under | -4 | 0.022 | 0.016 | 0.007 | 0.548 | 0.617 | 0.626 |
| mv3dcd | views | base | 0.007 | 0.003 | 0.003 | 0.663 | 0.706 | 0.708 |
| mv3dcd | views | 0.6 | 0.009 | 0.003 | 0.002 | 0.646 | 0.704 | 0.706 |
| mv3dcd | views | 0.4 | 0.012 | 0.005 | 0.002 | 0.627 | 0.679 | 0.695 |
| mv3dcd | views | 0.2 | 0.017 | 0.011 | 0.004 | 0.593 | 0.620 | 0.663 |
| mv3dcd | views | 0.12 | 0.018 | 0.014 | 0.005 | 0.583 | 0.606 | 0.653 |
| oscd_online | blur | base | 0.508 | 0.006 | 0.006 | 0.667 | 0.663 | 0.670 |
| oscd_online | blur | 16 | 0.508 | 0.006 | 0.005 | 0.666 | 0.663 | 0.667 |
| oscd_online | blur | 32 | 0.510 | 0.008 | 0.003 | 0.638 | 0.628 | 0.640 |
| oscd_online | blur | 64 | 0.521 | 0.048 | 0.007 | 0.393 | 0.376 | 0.436 |
| oscd_online | blur | 128 | 0.343 | 0.094 | 0.020 | 0.160 | 0.151 | 0.168 |
| oscd_online | exposure_over | base | 0.508 | 0.006 | 0.006 | 0.667 | 0.663 | 0.670 |
| oscd_online | exposure_over | 1 | 0.508 | 0.005 | 0.004 | 0.651 | 0.645 | 0.651 |
| oscd_online | exposure_over | 2 | 0.515 | 0.024 | 0.006 | 0.506 | 0.488 | 0.518 |
| oscd_online | exposure_under | base | 0.508 | 0.006 | 0.006 | 0.667 | 0.663 | 0.670 |
| oscd_online | exposure_under | -2 | 0.509 | 0.011 | 0.005 | 0.611 | 0.603 | 0.617 |
| oscd_online | exposure_under | -4 | 0.520 | 0.040 | 0.013 | 0.423 | 0.407 | 0.448 |
| oscd_online | views | base | 0.508 | 0.006 | 0.006 | 0.667 | 0.663 | 0.670 |
| oscd_online | views | 0.6 | 0.529 | 0.009 | 0.007 | 0.654 | 0.649 | 0.658 |
| oscd_online | views | 0.4 | 0.546 | 0.012 | 0.008 | 0.643 | 0.637 | 0.656 |
| oscd_online | views | 0.2 | 0.568 | 0.017 | 0.006 | 0.595 | 0.608 | 0.633 |
| oscd_online | views | 0.12 | 0.575 | 0.020 | 0.005 | 0.579 | 0.611 | 0.653 |
| oscd_refined | blur | base | 0.477 | 0.002 | 0.002 | 0.736 | 0.740 | 0.740 |
| oscd_refined | blur | 16 | 0.478 | 0.002 | 0.001 | 0.725 | 0.731 | 0.732 |
| oscd_refined | blur | 32 | 0.480 | 0.008 | 0.002 | 0.672 | 0.689 | 0.701 |
| oscd_refined | blur | 64 | 0.494 | 0.056 | 0.003 | 0.377 | 0.411 | 0.455 |
| oscd_refined | blur | 128 | 0.331 | 0.111 | 0.019 | 0.150 | 0.159 | 0.171 |
| oscd_refined | exposure_over | base | 0.477 | 0.002 | 0.002 | 0.736 | 0.740 | 0.740 |
| oscd_refined | exposure_over | 1 | 0.479 | 0.004 | 9.30e-04 | 0.696 | 0.705 | 0.709 |
| oscd_refined | exposure_over | 2 | 0.488 | 0.034 | 0.003 | 0.464 | 0.491 | 0.519 |
| oscd_refined | exposure_under | base | 0.477 | 0.002 | 0.002 | 0.736 | 0.740 | 0.740 |
| oscd_refined | exposure_under | -2 | 0.480 | 0.008 | 0.001 | 0.648 | 0.661 | 0.668 |
| oscd_refined | exposure_under | -4 | 0.494 | 0.049 | 0.009 | 0.400 | 0.429 | 0.460 |
| oscd_refined | views | base | 0.477 | 0.002 | 0.002 | 0.736 | 0.740 | 0.740 |
| oscd_refined | views | 0.6 | 0.478 | 0.003 | 0.004 | 0.720 | 0.728 | 0.730 |
| oscd_refined | views | 0.4 | 0.478 | 0.004 | 0.004 | 0.700 | 0.710 | 0.713 |
| oscd_refined | views | 0.2 | 0.479 | 0.008 | 0.006 | 0.664 | 0.676 | 0.682 |
| oscd_refined | views | 0.12 | 0.478 | 0.009 | 0.004 | 0.667 | 0.679 | 0.687 |

## 9. H4 / E7: online vs refined vs iteration-matched

_no data_

## 10. H5: frame-level trust signals

| population | signal | risk | AUROC [CI] | aurc | n_frames | n_missing_raw |
|---|---|---|---|---|---|---|
| real | log_n_ba_inliers | low | 0.666 [0.611, 0.731] | 0.225 | 6477 | 0 |
| real | log_n_pnp_inliers | low | 0.666 [0.611, 0.731] | 0.225 | 6477 | 0 |
| real | log_n_corr | low | 0.601 [0.559, 0.652] | 0.266 | 6477 | 0 |
| real | log_pose_ok | low | 0.555 [0.535, 0.580] | 0.390 | 6477 | 0 |
| real | log_ssf_loss_frame | high | 0.825 [0.763, 0.898] | 0.114 | 6268 | 209 |
| real | log_cue_mean | high | 0.829 [0.769, 0.902] | 0.112 | 6268 | 209 |
| real | lap_var | low | 0.731 [0.660, 0.812] | 0.197 | 6477 | 0 |
| real | brightness | high | 0.531 [0.464, 0.602] | 0.294 | 6477 | 0 |
| real | clipped_frac | high | 0.461 [0.378, 0.533] | 0.393 | 6477 | 0 |
| real | pred_area_frac | high | 0.613 [0.514, 0.743] | 0.329 | 6477 | 0 |
| real | score_entropy | high | 0.433 [0.361, 0.501] | 0.299 | 6268 | 209 |
| real | LOSO model | model | 0.813 [0.749, 0.896] | 0.142 | 6477 | 0 |

Trust rule (thresholds chosen on 9 scenes, tested on the held-out scene, rotated):

| rule | heldout_coverage | heldout_risk_kept | risk_all | heldout_rejection_precision | heldout_failure_recall | min_coverage |
|---|---|---|---|---|---|---|
| reject if log_n_ba_inliers < 195.5 or lap_var < 223.2 | 0.709 | 0.185 | 0.295 | 0.563 | 0.556 | 0.700 |

## 11. Compute used (T5)

| exp | method | arm | runs | gpu_hours | median_minutes | gpus | median_online_fps |
|---|---|---|---|---|---|---|---|
| e1 | mv3dcd | default | 40 | 3.970 | 5.879 | NVIDIA A100-SXM4-80GB, 81920 MiB | – |
| e1 | oscd | default | 60 | 1.007 | 0.774 | NVIDIA A100-SXM4-80GB, 81920 MiB | 6.509 |
| e2 | oscd | default | 20 | 0.644 | 1.378 | NVIDIA A100-SXM4-80GB, 81920 MiB | 4.401 |
| e4 | mv3dcd | default | 420 | 40.998 | 5.638 | NVIDIA A100-SXM4-80GB, 81920 MiB | – |
| e4 | oscd | default | 419 | 5.381 | 0.735 | NVIDIA A100-SXM4-80GB, 81920 MiB | 5.933 |
| e5 | oscd | default | 199 | 3.531 | 1.049 | NVIDIA A100-SXM4-80GB, 81920 MiB | 5.977 |

## Files

`tables/` holds every table as CSV (inputs of `scripts/make_figures.py`); `data/` holds the loaded runs, frames, components and histograms.
