## Stage 7, test FVE (600/600 runs)

| condition | SAE | global | local | adaptive | global - SAE | local - SAE | adaptive - SAE |
|---|---|---|---|---|---|---|---|
| single|circle|0.01 | 0.990 | 0.991 | 0.990 | 0.990 | +0.000 WIN | -0.000 LOSS | -0.000 tie |
| single|circle|0.1 | 0.915 | 0.916 | 0.910 | 0.914 | +0.001 tie | -0.005 LOSS | -0.001 tie |
| single|curve0.5|0.01 | 0.990 | 0.979 | 0.979 | 0.990 | -0.011 LOSS | -0.010 LOSS | +0.000 tie |
| single|curve0.5|0.1 | 0.911 | 0.902 | 0.897 | 0.910 | -0.009 tie | -0.014 LOSS | -0.001 tie |
| single|curve1.0|0.01 | 0.989 | 0.964 | 0.967 | 0.987 | -0.025 LOSS | -0.022 LOSS | -0.002 tie |
| single|curve1.0|0.1 | 0.910 | 0.889 | 0.891 | 0.906 | -0.021 LOSS | -0.019 LOSS | -0.003 LOSS |
| single|disk|0.01 | 0.991 | 0.991 | 0.990 | 0.990 | +0.000 WIN | -0.001 LOSS | -0.000 LOSS |
| single|disk|0.1 | 0.916 | 0.917 | 0.911 | 0.916 | +0.001 WIN | -0.005 LOSS | -0.000 tie |
| single|sphere|0.01 | 0.990 | 0.990 | 0.990 | 0.990 | -0.000 LOSS | -0.001 tie | -0.000 LOSS |
| single|sphere|0.1 | 0.914 | 0.912 | 0.906 | 0.912 | -0.003 LOSS | -0.008 tie | -0.002 tie |
| single|torus|0.01 | 0.990 | 0.990 | 0.989 | 0.990 | +0.000 tie | -0.001 tie | -0.000 tie |
| single|torus|0.1 | 0.912 | 0.912 | 0.907 | 0.911 | -0.000 tie | -0.004 tie | -0.000 tie |
| super|circle|0.01 | 0.992 | 0.969 | 0.750 | 0.967 | -0.023 LOSS | -0.242 LOSS | -0.026 LOSS |
| super|circle|0.1 | 0.950 | 0.930 | 0.704 | 0.930 | -0.021 LOSS | -0.246 LOSS | -0.021 LOSS |
| super|curve0.5|0.01 | 0.859 | 0.860 | 0.629 | 0.823 | +0.001 tie | -0.231 LOSS | -0.036 LOSS |
| super|curve0.5|0.1 | 0.817 | 0.833 | 0.600 | 0.789 | +0.016 WIN | -0.218 LOSS | -0.028 LOSS |
| super|curve1.0|0.01 | 0.603 | 0.568 | 0.418 | 0.552 | -0.035 LOSS | -0.185 LOSS | -0.052 LOSS |
| super|curve1.0|0.1 | 0.572 | 0.549 | 0.396 | 0.528 | -0.022 LOSS | -0.176 LOSS | -0.044 LOSS |
| super|disk|0.01 | 0.991 | 0.968 | 0.685 | 0.969 | -0.023 LOSS | -0.306 LOSS | -0.022 LOSS |
| super|disk|0.1 | 0.950 | 0.930 | 0.668 | 0.931 | -0.021 LOSS | -0.282 LOSS | -0.019 LOSS |
| super|sphere|0.01 | 0.893 | 0.932 | 0.572 | 0.907 | +0.039 WIN | -0.321 LOSS | +0.014 tie |
| super|sphere|0.1 | 0.834 | 0.892 | 0.546 | 0.875 | +0.057 WIN | -0.288 LOSS | +0.041 WIN |
| super|torus|0.01 | 0.734 | 0.892 | 0.516 | 0.827 | +0.158 WIN | -0.218 LOSS | +0.092 WIN |
| super|torus|0.1 | 0.690 | 0.857 | 0.501 | 0.805 | +0.166 WIN | -0.189 LOSS | +0.114 WIN |

## Stage 7, FVE vs clean signal (600/600 runs)

| condition | SAE | global | local | adaptive | global - SAE | local - SAE | adaptive - SAE |
|---|---|---|---|---|---|---|---|
| single|circle|0.01 | 0.999 | 0.999 | 0.999 | 0.999 | -0.000 LOSS | +0.000 tie | +0.000 tie |
| single|circle|0.1 | 0.991 | 0.992 | 0.995 | 0.993 | +0.001 tie | +0.004 WIN | +0.002 WIN |
| single|curve0.5|0.01 | 0.999 | 0.988 | 0.988 | 0.999 | -0.011 LOSS | -0.011 LOSS | +0.000 tie |
| single|curve0.5|0.1 | 0.991 | 0.986 | 0.980 | 0.993 | -0.005 tie | -0.011 LOSS | +0.002 tie |
| single|curve1.0|0.01 | 0.999 | 0.973 | 0.976 | 0.996 | -0.025 LOSS | -0.023 LOSS | -0.002 tie |
| single|curve1.0|0.1 | 0.990 | 0.971 | 0.974 | 0.989 | -0.019 LOSS | -0.016 tie | -0.001 tie |
| single|disk|0.01 | 0.999 | 0.999 | 0.999 | 0.999 | -0.000 LOSS | -0.000 tie | +0.000 tie |
| single|disk|0.1 | 0.991 | 0.992 | 0.995 | 0.993 | +0.001 WIN | +0.004 WIN | +0.002 WIN |
| single|sphere|0.01 | 0.999 | 1.000 | 0.999 | 0.999 | +0.000 WIN | -0.000 tie | +0.000 WIN |
| single|sphere|0.1 | 0.992 | 0.996 | 0.991 | 0.994 | +0.004 WIN | -0.001 tie | +0.003 WIN |
| single|torus|0.01 | 0.999 | 1.000 | 0.998 | 0.999 | +0.000 WIN | -0.001 tie | -0.000 LOSS |
| single|torus|0.1 | 0.994 | 0.996 | 0.992 | 0.995 | +0.002 WIN | -0.002 tie | +0.001 tie |
| super|circle|0.01 | 0.996 | 0.973 | 0.753 | 0.971 | -0.024 LOSS | -0.243 LOSS | -0.026 LOSS |
| super|circle|0.1 | 0.986 | 0.968 | 0.732 | 0.966 | -0.019 LOSS | -0.254 LOSS | -0.020 LOSS |
| super|curve0.5|0.01 | 0.862 | 0.864 | 0.631 | 0.826 | +0.001 tie | -0.231 LOSS | -0.036 LOSS |
| super|curve0.5|0.1 | 0.846 | 0.867 | 0.621 | 0.819 | +0.021 WIN | -0.225 LOSS | -0.027 LOSS |
| super|curve1.0|0.01 | 0.605 | 0.570 | 0.420 | 0.553 | -0.035 LOSS | -0.185 LOSS | -0.052 LOSS |
| super|curve1.0|0.1 | 0.587 | 0.566 | 0.407 | 0.543 | -0.021 LOSS | -0.180 LOSS | -0.044 LOSS |
| super|disk|0.01 | 0.995 | 0.972 | 0.688 | 0.973 | -0.023 LOSS | -0.307 LOSS | -0.022 LOSS |
| super|disk|0.1 | 0.985 | 0.967 | 0.694 | 0.967 | -0.019 LOSS | -0.292 LOSS | -0.019 LOSS |
| super|sphere|0.01 | 0.896 | 0.936 | 0.574 | 0.911 | +0.040 WIN | -0.322 LOSS | +0.014 tie |
| super|sphere|0.1 | 0.861 | 0.928 | 0.566 | 0.910 | +0.067 WIN | -0.295 LOSS | +0.049 WIN |
| super|torus|0.01 | 0.736 | 0.896 | 0.518 | 0.830 | +0.160 WIN | -0.219 LOSS | +0.094 WIN |
| super|torus|0.1 | 0.709 | 0.891 | 0.518 | 0.835 | +0.182 WIN | -0.191 LOSS | +0.126 WIN |

## Stage 7, subspace recovery (600/600 runs)

| condition | SAE | global | local | adaptive | global - SAE | local - SAE | adaptive - SAE |
|---|---|---|---|---|---|---|---|
| single|circle|0.01 | 1.000 | 1.000 | 0.993 | 0.884 | +0.000 WIN | -0.007 tie | -0.115 tie |
| single|circle|0.1 | 0.998 | 1.000 | 0.993 | 0.855 | +0.001 WIN | -0.005 tie | -0.144 tie |
| single|curve0.5|0.01 | 0.936 | 0.979 | 0.900 | 0.884 | +0.044 tie | -0.035 tie | -0.052 tie |
| single|curve0.5|0.1 | 0.948 | 0.970 | 0.869 | 0.854 | +0.022 tie | -0.080 tie | -0.094 tie |
| single|curve1.0|0.01 | 0.959 | 0.961 | 0.943 | 0.899 | +0.002 tie | -0.016 tie | -0.060 tie |
| single|curve1.0|0.1 | 0.953 | 0.968 | 0.977 | 0.901 | +0.015 tie | +0.024 tie | -0.052 tie |
| single|disk|0.01 | 1.000 | 1.000 | 0.730 | 0.683 | +0.000 WIN | -0.270 tie | -0.317 tie |
| single|disk|0.1 | 0.999 | 1.000 | 0.814 | 0.859 | +0.000 WIN | -0.186 tie | -0.140 tie |
| single|sphere|0.01 | 1.000 | 1.000 | 1.000 | 0.464 | +0.000 WIN | +0.000 WIN | -0.536 LOSS |
| single|sphere|0.1 | 0.998 | 1.000 | 0.998 | 0.757 | +0.001 WIN | -0.000 tie | -0.242 tie |
| single|torus|0.01 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 WIN | +0.000 WIN | +0.000 tie |
| single|torus|0.1 | 0.998 | 1.000 | 1.000 | 0.999 | +0.002 WIN | +0.001 WIN | +0.001 WIN |
| super|circle|0.01 | 0.868 | 0.526 | 0.640 | 0.583 | -0.341 LOSS | -0.228 LOSS | -0.285 LOSS |
| super|circle|0.1 | 0.904 | 0.519 | 0.577 | 0.611 | -0.385 LOSS | -0.327 LOSS | -0.293 LOSS |
| super|curve0.5|0.01 | 0.458 | 0.513 | 0.385 | 0.463 | +0.055 WIN | -0.073 LOSS | +0.005 tie |
| super|curve0.5|0.1 | 0.457 | 0.516 | 0.397 | 0.482 | +0.060 WIN | -0.059 LOSS | +0.026 tie |
| super|curve1.0|0.01 | 0.406 | 0.474 | 0.406 | 0.425 | +0.068 WIN | -0.000 tie | +0.020 tie |
| super|curve1.0|0.1 | 0.410 | 0.480 | 0.390 | 0.417 | +0.070 WIN | -0.020 tie | +0.007 tie |
| super|disk|0.01 | 0.899 | 0.512 | 0.565 | 0.579 | -0.387 LOSS | -0.334 LOSS | -0.320 LOSS |
| super|disk|0.1 | 0.933 | 0.519 | 0.561 | 0.596 | -0.415 LOSS | -0.372 LOSS | -0.337 LOSS |
| super|sphere|0.01 | 0.787 | 0.773 | 0.669 | 0.515 | -0.013 tie | -0.118 LOSS | -0.272 LOSS |
| super|sphere|0.1 | 0.799 | 0.756 | 0.671 | 0.535 | -0.043 tie | -0.128 LOSS | -0.264 LOSS |
| super|torus|0.01 | 0.674 | 0.609 | 0.546 | 0.583 | -0.065 tie | -0.128 LOSS | -0.091 LOSS |
| super|torus|0.1 | 0.661 | 0.611 | 0.553 | 0.629 | -0.050 tie | -0.109 LOSS | -0.033 tie |

## Stage 8, real manifolds, test FVE vs SAE-v2 (120/120 runs)

| condition | SAE | global | local | adaptive | global - SAE | local - SAE | adaptive - SAE |
|---|---|---|---|---|---|---|---|
| years | 0.739 | 0.716 | 0.635 | 0.668 | -0.023 LOSS | -0.103 LOSS | -0.071 LOSS |
| days | 0.917 | 0.917 | 0.902 | 0.884 | -0.000 tie | -0.015 tie | -0.033 tie |
| colors | 0.926 | 0.893 | 0.872 | 0.900 | -0.033 LOSS | -0.054 LOSS | -0.026 LOSS |
| geography | 0.722 | 0.697 | 0.690 | 0.709 | -0.025 LOSS | -0.032 LOSS | -0.013 LOSS |
| age | 0.820 | 0.827 | 0.802 | 0.822 | +0.008 WIN | -0.018 tie | +0.002 tie |
| formality | 0.269 | 0.282 | 0.250 | 0.277 | +0.013 WIN | -0.019 LOSS | +0.007 WIN |
| sent_length | 0.442 | 0.449 | 0.423 | 0.443 | +0.007 WIN | -0.019 LOSS | +0.001 tie |
| temperature | 0.664 | 0.677 | 0.533 | 0.651 | +0.013 tie | -0.131 LOSS | -0.013 tie |
