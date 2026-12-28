# HPO: BO method ranking across emulator model families

50 iterations, 10 initial points, methods ['RANDOM', 'TS', 'LogNEI', 'TPE']. MLP = existing sweep truncated to 50 iterations. Normalised regret per source (0 = best found by any method within the window). Random ordering of 4 methods: E[rho] = 0, pairwise agreement 0.5.

## Final normalised regret (mean over seeds, lower is better)

| method_base | Real  | Emulated (MLP) | Emulated (GP (Matérn-5/2, ARD)) | Emulated (Kernel ridge (Laplacian)) | Emulated (Gradient boosting) | Emulated (Scaling law) | Emulated (Ridge (quadratic)) |
|-------------|-------|----------------|---------------------------------|-------------------------------------|------------------------------|------------------------|------------------------------|
| RANDOM      | 0.128 | 0.258          | 0.333                           | 0.319                               | 0.361                        | 0.63                   | 0.466                        |
| TS          | 0.112 | 0.212          | 0.185                           | 0.221                               | 0.242                        | 0.537                  | 0.352                        |
| LogNEI      | 0.152 | 0.185          | 0.198                           | 0.231                               | 0.232                        | 0.388                  | 0.387                        |
| TPE         | 0.104 | 0.13           | 0.194                           | 0.173                               | 0.205                        | 0.463                  | 0.305                        |

## Method-ranking agreement with the MLP emulator (all 10 seeds, steps 1..N)

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (GP (Matérn-5/2, ARD))     | 0.595    | 0.632      | 1.0      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.744    | 0.949      | 0.88     | 0.833          |
| Emulated (Gradient boosting)        | 0.799    | 0.8        | 0.96     | 0.833          |
| Emulated (Scaling law)              | 0.903    | 0.949      | 1.0      | 1.0            |
| Emulated (Ridge (quadratic))        | 0.825    | 0.949      | 1.0      | 0.833          |

## Method-ranking agreement with the real runs (seeds [0, 1, 2, 3, 4])

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (MLP)                      | 0.581    | 0.6        | 0.9      | 1.0            |
| Emulated (GP (Matérn-5/2, ARD))     | 0.041    | 0.1        | 0.5      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.499    | 0.738      | 0.76     | 0.833          |
| Emulated (Gradient boosting)        | 0.47     | 0.516      | 0.8      | 0.833          |
| Emulated (Scaling law)              | 0.512    | 0.616      | 0.78     | 1.0            |
| Emulated (Ridge (quadratic))        | 0.452    | 0.6        | 0.68     | 0.833          |

## Method-ranking agreement with the real runs, last 20 steps (31..50; seeds [0, 1, 2, 3, 4])

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (MLP)                      | 0.91     | 0.949      | 1.0      | 1.0            |
| Emulated (GP (Matérn-5/2, ARD))     | 0.61     | 0.632      | 1.0      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.892    | 0.949      | 1.0      | 0.833          |
| Emulated (Gradient boosting)        | 0.776    | 0.8        | 1.0      | 0.833          |
| Emulated (Scaling law)              | 0.91     | 0.949      | 1.0      | 1.0            |
| Emulated (Ridge (quadratic))        | 0.889    | 0.949      | 1.0      | 0.833          |

## Method-ranking agreement with the MLP emulator, last 20 steps (31..50)

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (GP (Matérn-5/2, ARD))     | 0.406    | 0.4        | 1.0      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.977    | 1.0        | 1.0      | 0.833          |
| Emulated (Gradient boosting)        | 0.884    | 0.874      | 1.0      | 0.833          |
| Emulated (Scaling law)              | 0.934    | 0.949      | 1.0      | 1.0            |
| Emulated (Ridge (quadratic))        | 0.696    | 0.817      | 1.0      | 0.833          |
