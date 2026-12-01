# Release verification

Reference: the November 26, 2026 manuscript and its accompanying supplement. The comparison uses Linux x86-64, Python 3.12.3, the pinned environment, and Poppler 24.02.0.

## Rebuild from the recorded results

`python export.py && python verify_displays.py` reproduces 11 manuscript tables, 6 figure rasters (720 dpi) and 30 supplement tables, including the 6 unnumbered tables. All 47 match the publication reference digests.

`python reconcile.py && python supplement_data.py` regenerates all eleven full-precision CSV files; each is byte-identical to its shipped counterpart. The three revised Table 1 heat values at 32 requests (gPINN, Adaptive and DeepONet) are 0.102, 0.201 and 0.219.

## Independent CPU reruns

The two commands below pass 74 comparisons (46 + 28) in 19.6 minutes of combined wall time. Neural workloads start with the published seeds. Timings are descriptive, not pass/fail thresholds. These are representative reruns, not a new execution of the complete design.

```bash
python smoke.py --out output/smoke
python smoke_extended.py --out output/smoke-extended
```

The benchmark uses a relative comparison tolerance of 1e-8 and an absolute tolerance of 1e-12; the long-stream and deployment errors use 2e-8 and 1e-11. Exact counts must agree. Each benchmark count of 64 compares two scores (relative field error and weak RMS) for each of the 32 individual requests.

| Compared measurement | Stored | Rerun |
|---|---:|---:|
| fd median relative error | 9.460836204e-06 | 9.460836204e-06 |
| fd median weak RMS | 2.138754358e-06 | 2.138754358e-06 |
| fd matched request scores | 64 | 64 |
| fem median relative error | 2.212091799e-05 | 2.212091799e-05 |
| fem median weak RMS | 8.827866073e-06 | 8.827866073e-06 |
| fem matched request scores | 64 | 64 |
| deeponet median relative error | 0.2188270567 | 0.2188270567 |
| deeponet median weak RMS | 0.04129248844 | 0.04129248844 |
| deeponet matched request scores | 64 | 64 |
| gpinn median relative error | 0.1017550184 | 0.1017550184 |
| gpinn median weak RMS | 0.03176457573 | 0.03176457573 |
| gpinn matched request scores | 64 | 64 |
| adaptive median relative error | 0.2005282044 | 0.2005282044 |
| adaptive median weak RMS | 0.07543177484 | 0.07543177484 |
| adaptive matched request scores | 64 | 64 |
| pinn median relative error | 0.2002581475 | 0.2002581475 |
| pinn median weak RMS | 0.08054939839 | 0.08054939839 |
| pinn matched request scores | 64 | 64 |
| spectral P4 median error | 5.417539376e-15 | 5.417539376e-15 |
| spectral fixed median error | 6.342165101e-15 | 6.342165101e-15 |
| spectral bank median error | 1.047046201e-13 | 1.047046201e-13 |
| spectral new median error | 2.191593957e-12 | 2.191593957e-12 |
| feature P4 median error | 7.75306481e-11 | 7.75306481e-11 |
| feature fixed median error | 3.654961717e-10 | 3.654961717e-10 |
| feature bank median error | 5.701751145e-08 | 5.701751145e-08 |
| feature new median error | 1.852248214e-07 | 1.852248214e-07 |
| modal P4 median error | 0.1036894713 | 0.1036894713 |
| modal fixed median error | 0.2708122626 | 0.2708122626 |
| modal bank median error | 0.2034571161 | 0.2034571161 |
| modal new median error | 0.1956310594 | 0.1956310594 |
| deeponet P4 median error | 0.2078798399 | 0.2078798399 |
| deeponet fixed median error | 0.3752752013 | 0.3752752013 |
| deeponet bank median error | 0.3616163787 | 0.3616163787 |
| deeponet new median error | 0.3681461461 | 0.3681461461 |
| modal 1024 fixed | 0.2708122626 | 0.2708122626 |
| modal 1024 bank | 0.2034571161 | 0.2034571161 |
| modal 1024 new | 0.1956310594 | 0.1956310594 |
| modal 1024 validation | 0.2035971372 | 0.2035971372 |
| modal 10240 fixed | 0.224871006 | 0.224871006 |
| modal 10240 bank | 0.1706982267 | 0.1706982267 |
| modal 10240 new | 0.1719959703 | 0.1719959703 |
| modal 10240 validation | 0.1648616851 | 0.1648616851 |
| modal 102400 fixed | 0.07410476468 | 0.07410476468 |
| modal 102400 bank | 0.0716808284 | 0.0716808284 |
| modal 102400 new | 0.07532070218 | 0.07532070218 |
| modal 102400 validation | 0.07019215561 | 0.07019215561 |
| gpinn complete requests | 32 | 32 |
| gpinn high relative_l2 | 0.08828463966 | 0.08828463966 |
| gpinn high weak_rms | 0.01957879138 | 0.01957879138 |
| pinn complete requests | 32 | 32 |
| pinn high relative_l2 | 0.03772241338 | 0.03772241338 |
| pinn high weak_rms | 0.01514458984 | 0.01514458984 |
| adaptive complete requests | 32 | 32 |
| adaptive high relative_l2 | 0.04375189228 | 0.04375189228 |
| adaptive high weak_rms | 0.01359860121 | 0.01359860121 |
| DeepONet 1024 fixed | 0.3752752013 | 0.3752752013 |
| DeepONet 1024 bank | 0.3616163787 | 0.3616163787 |
| DeepONet 1024 new | 0.3681461461 | 0.3681461461 |
| DeepONet 1024 validation | 0.3627316142 | 0.3627316142 |
| DeepONet 10240 fixed | 0.3338603204 | 0.3338603204 |
| DeepONet 10240 bank | 0.2657017996 | 0.2657017996 |
| DeepONet 10240 new | 0.2625134896 | 0.2625134896 |
| DeepONet 10240 validation | 0.2873143176 | 0.2873143176 |
| DeepONet 102400 fixed | 0.1262048653 | 0.1262048653 |
| DeepONet 102400 bank | 0.124281198 | 0.124281198 |
| DeepONet 102400 new | 0.1261476137 | 0.1261476137 |
| DeepONet 102400 validation | 0.1286561255 | 0.1286561255 |
| square deployment median | 0.07573626739 | 0.07573626739 |
| basis row count | 768 | 768 |
| basis matched best scores | 768 | 768 |
| basis matched best7 scores | 768 | 768 |
| basis matched total scores | 768 | 768 |
| basis matched gap scores | 768 | 768 |
| basis matched outside scores | 768 | 768 |

### Timing check

Elapsed seconds for the time-limited 32-request heat workloads, including setup and execution. All of these reruns finish within the applicable scientific budget.

| Method | Tier | Stored (s) | Rerun (s) | Allowed (s) |
|---|---|---:|---:|---:|
| adaptive | medium | 52.668 | 49.422 | 192 |
| deeponet | medium | 2.098 | 2.391 | 192 |
| fd | medium | 0.176 | 0.176 | 192 |
| fem | medium | 0.163 | 0.174 | 192 |
| gpinn | medium | 100.481 | 95.596 | 192 |
| pinn | medium | 48.486 | 46.113 | 192 |
| adaptive | high | 203.270 | 196.502 | 576 |
| gpinn | high | 398.318 | 388.701 | 576 |
| pinn | high | 192.837 | 185.980 | 576 |
