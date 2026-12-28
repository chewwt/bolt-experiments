# DM: BO method ranking across emulator model families

50 iterations, 10 initial points, methods ['RANDOM', 'TS', 'LogNEI', 'UCB(beta=2.0)']. MLP = existing sweep truncated to 50 iterations. Normalised regret per source (0 = best found by any method within the window). Random ordering of 4 methods: E[rho] = 0, pairwise agreement 0.5.

## Final normalised regret (mean over seeds, lower is better)

| method_base   | Real  | Emulated (MLP) | Emulated (GP (Matérn-5/2, ARD)) | Emulated (Kernel ridge (Laplacian)) | Emulated (Gradient boosting) | Emulated (Mixing law) | Emulated (Ridge (quadratic)) |
|---------------|-------|----------------|---------------------------------|-------------------------------------|------------------------------|-----------------------|------------------------------|
| RANDOM        | 0.438 | 0.399          | 0.322                           | 0.306                               | 0.408                        | 0.463                 | 0.412                        |
| TS            | 0.448 | 0.267          | 0.237                           | 0.193                               | 0.422                        | 0.283                 | 0.281                        |
| LogNEI        | 0.279 | 0.341          | 0.195                           | 0.231                               | 0.358                        | 0.281                 | 0.213                        |
| UCB(beta=2.0) | 0.243 | 0.266          | 0.236                           | 0.18                                | 0.358                        | 0.284                 | 0.158                        |

## Method-ranking agreement with the MLP emulator (all 10 seeds, steps 1..N)

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (GP (Matérn-5/2, ARD))     | 0.507    | 0.4        | 0.98     | 0.5            |
| Emulated (Kernel ridge (Laplacian)) | 0.649    | 0.8        | 0.98     | 0.833          |
| Emulated (Gradient boosting)        | 0.41     | 0.4        | 0.76     | 0.667          |
| Emulated (Mixing law)               | 0.778    | 0.949      | 0.96     | 1.0            |
| Emulated (Ridge (quadratic))        | 0.687    | 0.8        | 0.96     | 0.833          |

## Method-ranking agreement with the real runs (seeds [0, 1, 2, 3, 4])

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (MLP)                      | 0.743    | 0.844      | 0.92     | 0.833          |
| Emulated (GP (Matérn-5/2, ARD))     | 0.335    | 0.4        | 0.7      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.425    | 0.316      | 0.86     | 0.5            |
| Emulated (Gradient boosting)        | 0.595    | 0.6        | 1.0      | 0.667          |
| Emulated (Mixing law)               | 0.602    | 0.616      | 1.0      | 0.833          |
| Emulated (Ridge (quadratic))        | 0.641    | 0.833      | 0.88     | 1.0            |

## Method-ranking agreement with the real runs, last 20 steps (31..50; seeds [0, 1, 2, 3, 4])

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (MLP)                      | 0.946    | 0.949      | 1.0      | 0.833          |
| Emulated (GP (Matérn-5/2, ARD))     | 0.454    | 0.738      | 0.8      | 0.667          |
| Emulated (Kernel ridge (Laplacian)) | 0.359    | 0.316      | 1.0      | 0.5            |
| Emulated (Gradient boosting)        | 0.492    | 0.5        | 1.0      | 0.667          |
| Emulated (Mixing law)               | 0.553    | 0.5        | 1.0      | 0.833          |
| Emulated (Ridge (quadratic))        | 0.916    | 0.949      | 1.0      | 1.0            |

## Method-ranking agreement with the MLP emulator, last 20 steps (31..50)

| index                               | mean_rho | median_rho | frac_pos | pairwise_final |
|-------------------------------------|----------|------------|----------|----------------|
| Emulated (GP (Matérn-5/2, ARD))     | 0.286    | 0.316      | 1.0      | 0.5            |
| Emulated (Kernel ridge (Laplacian)) | 0.861    | 0.8        | 1.0      | 0.833          |
| Emulated (Gradient boosting)        | 0.162    | 0.105      | 0.65     | 0.667          |
| Emulated (Mixing law)               | 0.959    | 0.949      | 1.0      | 1.0            |
| Emulated (Ridge (quadratic))        | 0.803    | 0.8        | 1.0      | 0.833          |
