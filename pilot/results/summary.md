# Summary

Tasks: entsoe_1H, epf_de, epf_np, kdd_cup_2022_1D, proenfo_gfc14, solar_with_weather_1H

## Mean SQL over evaluated windows (lower is better)

gmean_ratio: geometric mean over tasks of SQL / SQL of chronos-3-base.

| forecast              |   entsoe_1H |   epf_de |   epf_np |   kdd_cup_2022_1D |   proenfo_gfc14 |   solar_with_weather_1H |   gmean_ratio |
|:----------------------|------------:|---------:|---------:|------------------:|----------------:|------------------------:|--------------:|
| chronos-3-base        |      0.2559 |   0.4865 |   0.5347 |            0.7279 |          0.2357 |                  0.7375 |        1.0000 |
| chronos-3-small       |      0.2772 |   0.4803 |   0.5465 |            0.7255 |          0.2483 |                  0.7378 |        1.0233 |
| best_past             |      0.2772 |   0.4803 |   0.5626 |            0.7203 |          0.2483 |                  0.7453 |        1.0287 |
| ens_greedy            |      0.2737 |   0.4888 |   0.5585 |            0.7190 |          0.2451 |                  0.7698 |        1.0313 |
| best_past+lightgbm-q  |      0.2772 |   0.4803 |   0.5779 |            0.7203 |          0.2483 |                  0.7486 |        1.0341 |
| ens_greedy+lightgbm-q |      0.2737 |   0.4898 |   0.5955 |            0.7261 |          0.2451 |                  0.7677 |        1.0440 |
| ens_median            |      0.3126 |   0.4875 |   0.5560 |            0.7230 |          0.2452 |                  0.7553 |        1.0509 |
| ens_pool              |      0.3074 |   0.4949 |   0.5656 |            0.7240 |          0.2594 |                  0.7406 |        1.0603 |
| ens_mean              |      0.3130 |   0.4964 |   0.5673 |            0.7240 |          0.2611 |                  0.7593 |        1.0701 |
| timestral-209m        |      0.3124 |   0.5562 |   0.5626 |            0.7168 |          0.2601 |                  0.7808 |        1.0914 |
| ens_median+lightgbm-q |      0.3293 |   0.4987 |   0.6026 |            0.7246 |          0.2707 |                  0.7405 |        1.0932 |
| ens_pool+lightgbm-q   |      0.3285 |   0.5031 |   0.6304 |            0.7271 |          0.2851 |                  0.7443 |        1.1137 |
| ens_mean+lightgbm-q   |      0.3315 |   0.5015 |   0.6291 |            0.7339 |          0.2867 |                  0.7575 |        1.1205 |
| chronos-2             |      0.4365 |   0.5694 |   0.7013 |            0.7329 |          0.4050 |                  0.8651 |        1.3210 |
| lightgbm-q            |      0.5257 |   0.6474 |   0.9899 |            0.8414 |          0.5014 |                  0.8323 |        1.5533 |

## H1: does the pool's median ensemble beat chronos-3-base?

### ens_median

| task                  |   sql_ens |   sql_cmp |   ratio |   mean_diff |   ci_low |   ci_high |   p_not_better |   n |
|:----------------------|----------:|----------:|--------:|------------:|---------:|----------:|---------------:|----:|
| entsoe_1H             |    0.3126 |    0.2559 |  1.2218 |      0.0567 |   0.0213 |    0.1124 |         1.0000 |  15 |
| epf_de                |    0.4875 |    0.4865 |  1.0021 |      0.0010 |  -0.0327 |    0.0354 |         0.5192 |  15 |
| epf_np                |    0.5560 |    0.5347 |  1.0398 |      0.0213 |  -0.0155 |    0.0589 |         0.8644 |  15 |
| kdd_cup_2022_1D       |    0.7230 |    0.7279 |  0.9932 |     -0.0049 |  -0.0149 |    0.0044 |         0.1650 |   8 |
| proenfo_gfc14         |    0.2452 |    0.2357 |  1.0402 |      0.0095 |  -0.0022 |    0.0201 |         0.9468 |  15 |
| solar_with_weather_1H |    0.7553 |    0.7375 |  1.0242 |      0.0178 |  -0.0584 |    0.0824 |         0.7060 |  15 |

Wins 1/6 tasks; Wilcoxon p = 0.0938; geometric-mean SQL ratio = 1.0509.

### ens_greedy

| task                  |   sql_ens |   sql_cmp |   ratio |   mean_diff |   ci_low |   ci_high |   p_not_better |   n |
|:----------------------|----------:|----------:|--------:|------------:|---------:|----------:|---------------:|----:|
| entsoe_1H             |    0.2737 |    0.2559 |  1.0697 |      0.0178 |   0.0063 |    0.0329 |         1.0000 |  15 |
| epf_de                |    0.4888 |    0.4865 |  1.0047 |      0.0023 |  -0.0257 |    0.0299 |         0.5590 |  15 |
| epf_np                |    0.5585 |    0.5347 |  1.0445 |      0.0238 |  -0.0113 |    0.0614 |         0.9004 |  15 |
| kdd_cup_2022_1D       |    0.7190 |    0.7279 |  0.9878 |     -0.0089 |  -0.0193 |    0.0016 |         0.0482 |   8 |
| proenfo_gfc14         |    0.2451 |    0.2357 |  1.0398 |      0.0094 |  -0.0013 |    0.0186 |         0.9564 |  15 |
| solar_with_weather_1H |    0.7698 |    0.7375 |  1.0438 |      0.0323 |  -0.0511 |    0.1276 |         0.7578 |  15 |

Wins 1/6 tasks; Wilcoxon p = 0.0938; geometric-mean SQL ratio = 1.0313.

## H2: error correlation between single models (scaled median errors)

| model_a         | model_b        |   pearson |   spearman |
|:----------------|:---------------|----------:|-----------:|
| chronos-2       | chronos-3-base |     0.769 |      0.730 |
| chronos-2       | lightgbm-q     |     0.747 |      0.649 |
| chronos-2       | timestral-209m |     0.779 |      0.727 |
| chronos-3-base  | lightgbm-q     |     0.711 |      0.637 |
| chronos-3-small | chronos-2      |     0.779 |      0.733 |
| chronos-3-small | chronos-3-base |     0.955 |      0.919 |
| chronos-3-small | lightgbm-q     |     0.709 |      0.619 |
| chronos-3-small | timestral-209m |     0.902 |      0.844 |
| timestral-209m  | chronos-3-base |     0.888 |      0.842 |
| timestral-209m  | lightgbm-q     |     0.737 |      0.649 |

Mean greedy weight per member:

| task                  |   chronos-2 |   chronos-3-small |   timestral-209m |
|:----------------------|------------:|------------------:|-----------------:|
| entsoe_1H             |        0.00 |              0.84 |             0.16 |
| epf_de                |        0.12 |              0.75 |             0.13 |
| epf_np                |        0.01 |              0.17 |             0.82 |
| kdd_cup_2022_1D       |        0.07 |              0.00 |             0.93 |
| proenfo_gfc14         |        0.00 |              0.79 |             0.21 |
| solar_with_weather_1H |        0.09 |              0.79 |             0.12 |

## H3: coverage over the last third of the horizon

Nominal 80%:

|                         |   entsoe_1H |   epf_de |   epf_np |   kdd_cup_2022_1D |   proenfo_gfc14 |   solar_with_weather_1H |
|:------------------------|------------:|---------:|---------:|------------------:|----------------:|------------------------:|
| chronos-2 / aci         |       0.777 |    0.758 |    0.792 |             0.753 |           0.732 |                   0.783 |
| chronos-2 / cqr         |       0.783 |    0.750 |    0.783 |             0.755 |           0.690 |                   0.750 |
| chronos-2 / raw         |       0.753 |    0.858 |    0.942 |             0.675 |           0.820 |                   0.708 |
| chronos-2 / split       |       0.739 |    0.692 |    0.808 |             0.728 |           0.796 |                   0.783 |
| chronos-3-base / aci    |       0.811 |    0.817 |    0.817 |             0.732 |           0.855 |                   0.758 |
| chronos-3-base / cqr    |       0.818 |    0.808 |    0.817 |             0.740 |           0.858 |                   0.750 |
| chronos-3-base / raw    |       0.865 |    0.817 |    0.933 |             0.707 |           0.860 |                   0.633 |
| chronos-3-base / split  |       0.737 |    0.742 |    0.825 |             0.716 |           0.821 |                   0.708 |
| chronos-3-small / aci   |       0.830 |    0.825 |    0.808 |             0.735 |           0.832 |                   0.783 |
| chronos-3-small / cqr   |       0.837 |    0.817 |    0.783 |             0.736 |           0.851 |                   0.742 |
| chronos-3-small / raw   |       0.851 |    0.842 |    0.883 |             0.713 |           0.854 |                   0.633 |
| chronos-3-small / split |       0.722 |    0.717 |    0.808 |             0.728 |           0.785 |                   0.742 |
| ens_greedy / aci        |       0.839 |    0.825 |    0.783 |             0.755 |           0.839 |                   0.775 |
| ens_greedy / cqr        |       0.847 |    0.833 |    0.742 |             0.750 |           0.855 |                   0.733 |
| ens_greedy / raw        |       0.864 |    0.867 |    0.842 |             0.713 |           0.876 |                   0.658 |
| ens_greedy / split      |       0.737 |    0.717 |    0.800 |             0.732 |           0.786 |                   0.725 |
| ens_median / aci        |       0.807 |    0.800 |    0.817 |             0.738 |           0.817 |                   0.800 |
| ens_median / cqr        |       0.815 |    0.817 |    0.792 |             0.738 |           0.819 |                   0.742 |
| ens_median / raw        |       0.836 |    0.842 |    0.908 |             0.705 |           0.880 |                   0.650 |
| ens_median / split      |       0.735 |    0.725 |    0.800 |             0.731 |           0.770 |                   0.717 |
| timestral-209m / aci    |       0.804 |    0.817 |    0.775 |             0.741 |           0.826 |                   0.800 |
| timestral-209m / cqr    |       0.812 |    0.825 |    0.733 |             0.740 |           0.832 |                   0.775 |
| timestral-209m / raw    |       0.821 |    0.808 |    0.825 |             0.715 |           0.862 |                   0.650 |
| timestral-209m / split  |       0.762 |    0.733 |    0.792 |             0.734 |           0.805 |                   0.733 |

Nominal 90%:

|                         |   entsoe_1H |   epf_de |   epf_np |   kdd_cup_2022_1D |   proenfo_gfc14 |   solar_with_weather_1H |
|:------------------------|------------:|---------:|---------:|------------------:|----------------:|------------------------:|
| chronos-2 / aci         |       0.870 |    0.883 |    0.900 |             0.850 |           0.845 |                   0.917 |
| chronos-2 / cqr         |       0.873 |    0.867 |    0.917 |             0.836 |           0.818 |                   0.900 |
| chronos-2 / raw         |       0.854 |    0.933 |    0.975 |             0.815 |           0.923 |                   0.792 |
| chronos-2 / split       |       0.843 |    0.775 |    0.900 |             0.789 |           0.896 |                   0.900 |
| chronos-3-base / aci    |       0.914 |    0.908 |    0.925 |             0.848 |           0.917 |                   0.883 |
| chronos-3-base / cqr    |       0.918 |    0.900 |    0.942 |             0.834 |           0.913 |                   0.858 |
| chronos-3-base / raw    |       0.949 |    0.900 |    1.000 |             0.856 |           0.917 |                   0.733 |
| chronos-3-base / split  |       0.859 |    0.833 |    0.933 |             0.787 |           0.921 |                   0.875 |
| chronos-3-small / aci   |       0.927 |    0.908 |    0.917 |             0.845 |           0.921 |                   0.917 |
| chronos-3-small / cqr   |       0.933 |    0.917 |    0.925 |             0.833 |           0.920 |                   0.917 |
| chronos-3-small / raw   |       0.936 |    0.900 |    1.000 |             0.835 |           0.913 |                   0.758 |
| chronos-3-small / split |       0.840 |    0.867 |    0.917 |             0.802 |           0.900 |                   0.892 |
| ens_greedy / aci        |       0.935 |    0.917 |    0.917 |             0.850 |           0.923 |                   0.900 |
| ens_greedy / cqr        |       0.944 |    0.917 |    0.917 |             0.837 |           0.923 |                   0.900 |
| ens_greedy / raw        |       0.944 |    0.925 |    0.950 |             0.851 |           0.917 |                   0.767 |
| ens_greedy / split      |       0.858 |    0.858 |    0.900 |             0.791 |           0.901 |                   0.858 |
| ens_median / aci        |       0.919 |    0.883 |    0.925 |             0.846 |           0.915 |                   0.925 |
| ens_median / cqr        |       0.928 |    0.883 |    0.917 |             0.835 |           0.918 |                   0.925 |
| ens_median / raw        |       0.926 |    0.917 |    1.000 |             0.831 |           0.926 |                   0.783 |
| ens_median / split      |       0.854 |    0.842 |    0.908 |             0.798 |           0.889 |                   0.900 |
| timestral-209m / aci    |       0.916 |    0.900 |    0.917 |             0.844 |           0.925 |                   0.900 |
| timestral-209m / cqr    |       0.927 |    0.900 |    0.900 |             0.829 |           0.933 |                   0.908 |
| timestral-209m / raw    |       0.916 |    0.900 |    0.942 |             0.854 |           0.915 |                   0.783 |
| timestral-209m / split  |       0.874 |    0.867 |    0.900 |             0.798 |           0.905 |                   0.925 |

Nominal 98%:

|                         |   entsoe_1H |   epf_de |   epf_np |   kdd_cup_2022_1D |   proenfo_gfc14 |   solar_with_weather_1H |
|:------------------------|------------:|---------:|---------:|------------------:|----------------:|------------------------:|
| chronos-2 / aci         |       0.964 |    0.950 |    0.958 |             0.906 |           0.921 |                   0.933 |
| chronos-2 / cqr         |       0.965 |    0.950 |    0.975 |             0.873 |           0.924 |                   0.933 |
| chronos-2 / raw         |       0.953 |    0.992 |    1.000 |             0.999 |           0.982 |                   0.942 |
| chronos-2 / split       |       0.974 |    0.900 |    0.958 |             0.852 |           0.970 |                   0.942 |
| chronos-3-base / aci    |       0.986 |    0.958 |    1.000 |             0.887 |           0.961 |                   0.942 |
| chronos-3-base / cqr    |       0.987 |    0.958 |    1.000 |             0.882 |           0.961 |                   0.942 |
| chronos-3-base / raw    |       0.989 |    0.975 |    1.000 |             0.993 |           0.971 |                   0.842 |
| chronos-3-base / split  |       0.982 |    0.967 |    0.992 |             0.836 |           0.964 |                   0.942 |
| chronos-3-small / aci   |       0.989 |    0.967 |    1.000 |             0.887 |           0.957 |                   0.933 |
| chronos-3-small / cqr   |       0.990 |    0.967 |    1.000 |             0.877 |           0.957 |                   0.933 |
| chronos-3-small / raw   |       0.988 |    0.992 |    1.000 |             0.963 |           0.965 |                   0.900 |
| chronos-3-small / split |       0.975 |    0.983 |    0.975 |             0.836 |           0.952 |                   0.942 |
| ens_greedy / aci        |       0.988 |    0.975 |    0.992 |             0.896 |           0.957 |                   0.933 |
| ens_greedy / cqr        |       0.990 |    0.975 |    0.992 |             0.845 |           0.957 |                   0.933 |
| ens_greedy / raw        |       0.989 |    0.992 |    1.000 |             0.973 |           0.979 |                   0.917 |
| ens_greedy / split      |       0.977 |    0.975 |    0.975 |             0.838 |           0.954 |                   0.942 |
| ens_median / aci        |       0.987 |    0.950 |    1.000 |             0.889 |           0.952 |                   0.933 |
| ens_median / cqr        |       0.988 |    0.950 |    1.000 |             0.882 |           0.952 |                   0.933 |
| ens_median / raw        |       0.987 |    0.992 |    1.000 |             0.976 |           0.988 |                   0.933 |
| ens_median / split      |       0.973 |    0.958 |    0.967 |             0.838 |           0.954 |                   0.942 |
| timestral-209m / aci    |       0.988 |    0.975 |    0.958 |             0.888 |           0.968 |                   0.933 |
| timestral-209m / cqr    |       0.990 |    0.975 |    0.958 |             0.875 |           0.968 |                   0.933 |
| timestral-209m / raw    |       0.984 |    0.983 |    1.000 |             0.972 |           0.983 |                   0.900 |
| timestral-209m / split  |       0.971 |    0.950 |    0.975 |             0.833 |           0.957 |                   0.942 |

Mean coverage, scaled interval score and scaled width over tasks and evaluated windows:

| forecast        | method   |   coverage |   cov |   msis |   width |
|:----------------|:---------|-----------:|------:|-------:|--------:|
| chronos-2       | aci      |      0.800 | 0.797 |  3.738 |   2.540 |
| chronos-2       | aci      |      0.900 | 0.892 |  4.960 |   3.686 |
| chronos-2       | aci      |      0.980 | 0.962 |  8.225 |   5.885 |
| chronos-2       | cqr      |      0.800 | 0.790 |  3.663 |   2.421 |
| chronos-2       | cqr      |      0.900 | 0.890 |  4.714 |   3.386 |
| chronos-2       | cqr      |      0.980 | 0.959 |  8.269 |   5.897 |
| chronos-2       | raw      |      0.800 | 0.801 |  3.640 |   2.464 |
| chronos-2       | raw      |      0.900 | 0.902 |  4.567 |   3.321 |
| chronos-2       | raw      |      0.980 | 0.983 |  7.487 |   5.484 |
| chronos-2       | split    |      0.800 | 0.773 |  4.338 |   2.202 |
| chronos-2       | split    |      0.900 | 0.877 |  6.079 |   3.497 |
| chronos-2       | split    |      0.980 | 0.953 | 13.230 |   6.469 |
| chronos-3-base  | aci      |      0.800 | 0.812 |  2.965 |   2.026 |
| chronos-3-base  | aci      |      0.900 | 0.905 |  4.082 |   3.050 |
| chronos-3-base  | aci      |      0.980 | 0.968 |  6.757 |   4.568 |
| chronos-3-base  | cqr      |      0.800 | 0.811 |  2.919 |   1.956 |
| chronos-3-base  | cqr      |      0.900 | 0.900 |  3.848 |   2.770 |
| chronos-3-base  | cqr      |      0.980 | 0.967 |  6.808 |   4.574 |
| chronos-3-base  | raw      |      0.800 | 0.821 |  2.890 |   1.952 |
| chronos-3-base  | raw      |      0.900 | 0.915 |  3.633 |   2.599 |
| chronos-3-base  | raw      |      0.980 | 0.976 |  6.161 |   3.852 |
| chronos-3-base  | split    |      0.800 | 0.774 |  3.422 |   1.718 |
| chronos-3-base  | split    |      0.900 | 0.878 |  4.962 |   2.896 |
| chronos-3-base  | split    |      0.980 | 0.958 | 11.290 |   5.631 |
| chronos-3-small | aci      |      0.800 | 0.816 |  2.986 |   2.075 |
| chronos-3-small | aci      |      0.900 | 0.912 |  4.134 |   3.106 |
| chronos-3-small | aci      |      0.980 | 0.969 |  7.519 |   4.973 |
| chronos-3-small | cqr      |      0.800 | 0.812 |  2.930 |   2.011 |
| chronos-3-small | cqr      |      0.900 | 0.910 |  3.889 |   2.859 |
| chronos-3-small | cqr      |      0.980 | 0.967 |  7.608 |   5.016 |
| chronos-3-small | raw      |      0.800 | 0.819 |  2.900 |   1.984 |
| chronos-3-small | raw      |      0.900 | 0.917 |  3.637 |   2.661 |
| chronos-3-small | raw      |      0.980 | 0.980 |  6.396 |   3.906 |
| chronos-3-small | split    |      0.800 | 0.773 |  3.472 |   1.741 |
| chronos-3-small | split    |      0.900 | 0.878 |  5.028 |   2.869 |
| chronos-3-small | split    |      0.980 | 0.956 | 11.924 |   5.959 |
| ens_greedy      | aci      |      0.800 | 0.815 |  3.017 |   2.080 |
| ens_greedy      | aci      |      0.900 | 0.912 |  4.190 |   3.144 |
| ens_greedy      | aci      |      0.980 | 0.969 |  7.233 |   4.834 |
| ens_greedy      | cqr      |      0.800 | 0.811 |  2.952 |   1.996 |
| ens_greedy      | cqr      |      0.900 | 0.909 |  3.913 |   2.852 |
| ens_greedy      | cqr      |      0.980 | 0.965 |  7.314 |   4.854 |
| ens_greedy      | raw      |      0.800 | 0.822 |  2.901 |   1.982 |
| ens_greedy      | raw      |      0.900 | 0.922 |  3.597 |   2.631 |
| ens_greedy      | raw      |      0.980 | 0.984 |  6.263 |   3.974 |
| ens_greedy      | split    |      0.800 | 0.774 |  3.500 |   1.782 |
| ens_greedy      | split    |      0.900 | 0.878 |  5.084 |   2.873 |
| ens_greedy      | split    |      0.980 | 0.958 | 11.651 |   5.731 |
| ens_median      | aci      |      0.800 | 0.819 |  3.037 |   2.088 |
| ens_median      | aci      |      0.900 | 0.910 |  4.176 |   3.131 |
| ens_median      | aci      |      0.980 | 0.967 |  7.168 |   4.893 |
| ens_median      | cqr      |      0.800 | 0.815 |  2.979 |   2.026 |
| ens_median      | cqr      |      0.900 | 0.910 |  3.935 |   2.894 |
| ens_median      | cqr      |      0.980 | 0.965 |  7.245 |   4.923 |
| ens_median      | raw      |      0.800 | 0.844 |  2.953 |   2.077 |
| ens_median      | raw      |      0.900 | 0.926 |  3.699 |   2.757 |
| ens_median      | raw      |      0.980 | 0.987 |  6.246 |   4.196 |
| ens_median      | split    |      0.800 | 0.772 |  3.597 |   1.764 |
| ens_median      | split    |      0.900 | 0.879 |  5.199 |   2.931 |
| ens_median      | split    |      0.980 | 0.956 | 11.934 |   5.750 |
| timestral-209m  | aci      |      0.800 | 0.811 |  3.179 |   2.154 |
| timestral-209m  | aci      |      0.900 | 0.899 |  4.417 |   3.274 |
| timestral-209m  | aci      |      0.980 | 0.964 |  7.340 |   4.985 |
| timestral-209m  | cqr      |      0.800 | 0.807 |  3.127 |   2.081 |
| timestral-209m  | cqr      |      0.900 | 0.899 |  4.147 |   2.995 |
| timestral-209m  | cqr      |      0.980 | 0.961 |  7.409 |   5.005 |
| timestral-209m  | raw      |      0.800 | 0.817 |  3.053 |   2.052 |
| timestral-209m  | raw      |      0.900 | 0.907 |  3.773 |   2.697 |
| timestral-209m  | raw      |      0.980 | 0.981 |  6.323 |   4.157 |
| timestral-209m  | split    |      0.800 | 0.776 |  3.830 |   1.852 |
| timestral-209m  | split    |      0.900 | 0.881 |  5.463 |   3.100 |
| timestral-209m  | split    |      0.980 | 0.953 | 11.575 |   5.726 |

## H4: adding an extra member, electricity-price tasks

ens_median with vs without lightgbm-q:

| task   |   sql_ens |   sql_cmp |   ratio |   mean_diff |   ci_low |   ci_high |   p_not_better |   n |
|:-------|----------:|----------:|--------:|------------:|---------:|----------:|---------------:|----:|
| epf_de |    0.4987 |    0.4875 |  1.0230 |      0.0112 |  -0.0140 |    0.0406 |         0.7766 |  15 |
| epf_np |    0.6026 |    0.5560 |  1.0838 |      0.0466 |   0.0129 |    0.0943 |         0.9990 |  15 |

Wins 0/2; Wilcoxon p = 0.5000.

ens_greedy with vs without lightgbm-q:

| task   |   sql_ens |   sql_cmp |   ratio |   mean_diff |   ci_low |   ci_high |   p_not_better |   n |
|:-------|----------:|----------:|--------:|------------:|---------:|----------:|---------------:|----:|
| epf_de |    0.4898 |    0.4888 |  1.0021 |      0.0010 |  -0.0044 |    0.0084 |         0.5772 |  15 |
| epf_np |    0.5955 |    0.5585 |  1.0662 |      0.0370 |   0.0067 |    0.0750 |         0.9948 |  15 |

Wins 0/2; Wilcoxon p = 0.5000.

## Pre-specified tests (ANALYSIS_PLAN.md, frozen 16 Dec 2026)

Each test predicts x < y per task. agree: tasks that agree; p: exact two-sided Wilcoxon across tasks; p_holm: Holm-adjusted within its family (3 primary tests, 9 secondary); holds: p_holm < 0.05 in the predicted direction. Only the primary tests feed the decision rule.

| id | family | x | y | claim |
|---|---|---|---|---|
| H1 | primary | ens_median | chronos-3-base | the pool's median ensemble has lower SQL than Chronos-3 Base |
| H2 | secondary | r(chronos-3-small, timestral-209m) | r(chronos-3-small, chronos-2) | Chronos-3 Small errors correlate less with Timestral-209M than with Chronos-2 |
| H3a-C3B-80 | primary | chronos-3-base aci | chronos-3-base raw | ACI brings Chronos-3 Base's long-horizon 80% coverage closer to nominal than its raw intervals |
| H3a-C3B-90 | secondary | chronos-3-base aci | chronos-3-base raw | ACI brings Chronos-3 Base's long-horizon 90% coverage closer to nominal than its raw intervals |
| H3a-C3B-98 | secondary | chronos-3-base aci | chronos-3-base raw | ACI brings Chronos-3 Base's long-horizon 98% coverage closer to nominal than its raw intervals |
| H3a-ens-80 | secondary | ens_median aci | ens_median raw | ACI brings the median ensemble's long-horizon 80% coverage closer to nominal than its raw intervals |
| H3a-ens-90 | secondary | ens_median aci | ens_median raw | ACI brings the median ensemble's long-horizon 90% coverage closer to nominal than its raw intervals |
| H3a-ens-98 | secondary | ens_median aci | ens_median raw | ACI brings the median ensemble's long-horizon 98% coverage closer to nominal than its raw intervals |
| H3b-80 | primary | ens_median aci | chronos-3-base aci | after ACI, the median ensemble's 80% intervals score better (lower scaled interval score) than Chronos-3 Base's |
| H3b-90 | secondary | ens_median aci | chronos-3-base aci | after ACI, the median ensemble's 90% intervals score better (lower scaled interval score) than Chronos-3 Base's |
| H3b-98 | secondary | ens_median aci | chronos-3-base aci | after ACI, the median ensemble's 98% intervals score better (lower scaled interval score) than Chronos-3 Base's |
| H4 | secondary | ens_median+lightgbm-q | ens_median | adding LightGBM to the pool lowers the median ensemble's SQL (all tasks, not only prices) |

No held-out task was evaluated, so there is no confirmatory result in this run.

### Description only: all 6 evaluated tasks

Six pilot tasks shaped the plan, so these p-values are not confirmatory.

| id         | family    |   n_tasks |   agree |   mean_x |   mean_y |   effect | effect_kind   | direction    |      p |   p_holm | holds   |
|:-----------|:----------|----------:|--------:|---------:|---------:|---------:|:--------------|:-------------|-------:|---------:|:--------|
| H1         | primary   |         6 |       1 |   0.5133 |   0.4964 |   1.0509 | gmean x/y     | against      | 0.0938 |   0.1875 | False   |
| H2         | secondary |         6 |       1 |   0.9018 |   0.7789 |   0.1228 | mean x-y      | against      | 0.0625 |   0.5000 | False   |
| H3a-C3B-80 | primary   |         6 |       5 |   0.0348 |   0.0891 |  -0.0543 | mean x-y      | as predicted | 0.0625 |   0.1875 | False   |
| H3a-C3B-90 | secondary |         6 |       3 |   0.0220 |   0.0627 |  -0.0407 | mean x-y      | as predicted | 0.3125 |   0.9375 | False   |
| H3a-C3B-98 | secondary |         6 |       2 |   0.0331 |   0.0324 |   0.0007 | mean x-y      | against      | 0.8125 |   0.9375 | False   |
| H3a-ens-80 | secondary |         6 |       6 |   0.0170 |   0.0851 |  -0.0681 | mean x-y      | as predicted | 0.0312 |   0.2812 | False   |
| H3a-ens-90 | secondary |         6 |       5 |   0.0257 |   0.0591 |  -0.0333 | mean x-y      | as predicted | 0.0625 |   0.5000 | False   |
| H3a-ens-98 | secondary |         6 |       0 |   0.0371 |   0.0162 |   0.0210 | mean x-y      | against      | 0.1250 |   0.7500 | False   |
| H3b-80     | primary   |         6 |       2 |   3.1634 |   3.1022 |   1.0396 | gmean x/y     | against      | 0.5625 |   0.5625 | False   |
| H3b-90     | secondary |         6 |       2 |   4.2671 |   4.1810 |   1.0387 | gmean x/y     | against      | 0.4375 |   0.9375 | False   |
| H3b-98     | secondary |         6 |       1 |   7.2055 |   6.8129 |   1.0657 | gmean x/y     | against      | 0.2188 |   0.8750 | False   |
| H4         | secondary |         6 |       1 |   0.5277 |   0.5133 |   1.0402 | gmean x/y     | against      | 0.1562 |   0.7812 | False   |

## Leaderboard check: SQL over all windows vs published fev-bench

| task                  | forecast        |   SQL_all_windows |   SQL_published |
|:----------------------|:----------------|------------------:|----------------:|
| entsoe_1H             | chronos-3-small |            0.2614 |          0.2614 |
| entsoe_1H             | chronos-2       |            0.4293 |          0.4293 |
| entsoe_1H             | timestral-209m  |            0.2983 |          0.2983 |
| entsoe_1H             | chronos-3-base  |            0.2433 |          0.2433 |
| entsoe_1H             | lightgbm-q      |            0.5226 |        nan      |
| epf_de                | chronos-3-small |            0.4170 |          0.4170 |
| epf_de                | chronos-2       |            0.4911 |          0.4911 |
| epf_de                | timestral-209m  |            0.4805 |          0.4805 |
| epf_de                | chronos-3-base  |            0.4206 |          0.4206 |
| epf_de                | lightgbm-q      |            0.5962 |        nan      |
| epf_np                | chronos-3-small |            0.5486 |          0.5486 |
| epf_np                | chronos-2       |            0.6581 |          0.6581 |
| epf_np                | timestral-209m  |            0.5372 |          0.5372 |
| epf_np                | chronos-3-base  |            0.5403 |          0.5405 |
| epf_np                | lightgbm-q      |            0.8446 |        nan      |
| proenfo_gfc14         | chronos-3-small |            0.2502 |          0.2502 |
| proenfo_gfc14         | chronos-2       |            0.4301 |          0.4301 |
| proenfo_gfc14         | timestral-209m  |            0.2707 |          0.2707 |
| proenfo_gfc14         | chronos-3-base  |            0.2413 |          0.2413 |
| proenfo_gfc14         | lightgbm-q      |            0.5191 |        nan      |
| solar_with_weather_1H | chronos-3-small |            0.6438 |          0.6436 |
| solar_with_weather_1H | chronos-2       |            0.7673 |          0.7673 |
| solar_with_weather_1H | timestral-209m  |            0.6763 |          0.6763 |
| solar_with_weather_1H | chronos-3-base  |            0.6439 |          0.6439 |
| solar_with_weather_1H | lightgbm-q      |            0.7356 |        nan      |
| kdd_cup_2022_1D       | chronos-3-small |            0.6987 |          0.6987 |
| kdd_cup_2022_1D       | chronos-2       |            0.7034 |          0.7035 |
| kdd_cup_2022_1D       | timestral-209m  |            0.6908 |          0.6908 |
| kdd_cup_2022_1D       | chronos-3-base  |            0.7001 |          0.7001 |
| kdd_cup_2022_1D       | lightgbm-q      |            0.8008 |        nan      |
