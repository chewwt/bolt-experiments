# Emulator model family transferability

Agreement between BBO method rankings on emulators and real evaluations. Entries are Spearman correlations averaged over the indicated iterations, using method rankings averaged over the five matched seeds. Higher is better. The scaling / mixing law row uses the scaling law for HPO and the mixing law for DMO.

| Emulator                 | HPO–8B: iterations 1–50 | HPO–8B: iterations 31–50 | DMO–4B: iterations 1–50 | DMO–4B: iterations 31–50 |
|--------------------------|-------------------------|--------------------------|-------------------------|--------------------------|
| MLP (ours)               | 0.581                   | 0.910                    | 0.743                   | 0.946                    |
| GP (Matérn-5/2, ARD)     | 0.041                   | 0.610                    | 0.335                   | 0.454                    |
| Kernel ridge (Laplacian) | 0.499                   | 0.892                    | 0.425                   | 0.359                    |
| Gradient boosting trees  | 0.470                   | 0.776                    | 0.595                   | 0.492                    |
| Scaling / mixing law     | 0.512                   | 0.910                    | 0.602                   | 0.553                    |
| Ridge (quadratic)        | 0.452                   | 0.889                    | 0.641                   | 0.916                    |
