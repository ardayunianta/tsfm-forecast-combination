# Running the forecasts on Kaggle

Kaggle's free "GPU T4 x2" sessions run the foundation-model forecasts that are too slow or too large for the
16 GB Mac. LightGBM stays on the Mac CPU.

The Kaggle client lives in its own venv (`kaggle/.venv`, kaggle CLI 2.2.5 plus `six`) so the pilot venv is untouched.
Sign in once with `kaggle/.venv/bin/kaggle auth login` and approve the page in the browser.

## Build and push

```bash
.venv/bin/python kaggle/make_bundle.py --user <kaggle-user> --jobs full18
```

```bash
kaggle/.venv/bin/kaggle datasets version -p kaggle/build/dataset -m "code update"
```

```bash
kaggle/.venv/bin/kaggle kernels push -p kaggle/build/kernel --accelerator NvidiaTeslaT4
```

- **Uploads:** the code goes up as the private dataset `tsfm-pilot-code`; the job is the private script notebook
  `tsfm-pilot-forecasts`.
- **Code changes:** run `datasets version` after any change under `src/` or `scripts/`. A change to the job list
  alone needs only `kernels push`.
- **Job lists:** `smoke` runs the four models on `epf_de`; `full18` runs them on the 12 energy/weather tasks
  not cached on the Mac.

## Status and results

```bash
kaggle/.venv/bin/kaggle kernels status <kaggle-user>/tsfm-pilot-forecasts
```

```bash
kaggle/.venv/bin/kaggle kernels output <kaggle-user>/tsfm-pilot-forecasts -p kaggle/runs/full18
```

Each GPU worker leaves `out_gpu0.zip` / `out_gpu1.zip` (its `cache/` and `results/`) and a log, `gpu0.log` /
`gpu1.log`.

## Smoke test, 16 Dec 2026

All four models on `epf_de` reproduced the published SQL to 4 decimals on Tesla T4 (torch 2.11.0+cu130,
transformers 5.20.2).

| Model | T4 inference (s) | Mac MPS (s) | Mac / T4 | Largest forecast difference from Mac |
|---|---|---|---|---|
| Chronos-2 | 3.7 | 4.9 | 1.3× | 0.0001 |
| Chronos-3 Small | 10.6 | 48.4 | 4.6× | 0.126 (mean forecast 34) |
| Chronos-3 Base | 29.3 | 146.0 | 5.0× | 0.055 |
| Timestral-209M | 44.8 | 49.3 | 1.1× | 0.0003 |

Chronos-3 forecasts differ from the Mac's by up to 0.4% of the forecast level. Chronos-3 stores its weights in
float16, and GPU and MPS take different numerical paths. The SQL is unchanged, but each task's ensemble members
should come from one device. In the `full18` job, Kaggle produces all four foundation models for each of the 12
tasks. The one exception is Chronos-2 on `kdd_cup_2022_30T`, which was already cached on the Mac.

## Full run

- **Queues:** GPU 0 runs Chronos-3 Base, Chronos-2 and Chronos-3 Small on the ten light tasks, then the wind tasks.
  GPU 1 runs Timestral-209M.
- **Estimated time:** about 3.1 h of inference on GPU 0 and 4.1 h on GPU 1, plus about 5 min of setup.
- **Failure isolation:** each heavy wind task (`kdd_cup_2022_30T`, `kdd_cup_2022_10T`) is its own step, so an
  out-of-memory error skips only that model and task.
