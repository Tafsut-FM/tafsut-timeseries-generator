# Tafsut online synthetic generator

Generate univariate synthetic time series on demand for forecasting research.
The [default preset](src/tafsut_generator/default.json)
contains the 24-component mixture described in the [Tafsut technical report](https://arxiv.org/pdf/2611.38847),
including the five canonical processes at a combined weight of 5%.

[![Tafsut samples from a weighted preset of 24 components. The generator highlights the models used for each sample and draws eight numbered output series as they are generated.](docs/generator-flow-light.svg#gh-light-mode-only)](docs/generator-flow-light.svg#gh-light-mode-only)
[![Tafsut samples from a weighted preset of 24 components. The generator highlights the models used for each sample and draws eight numbered output series as they are generated.](docs/generator-flow-dark.svg#gh-dark-mode-only)](docs/generator-flow-dark.svg#gh-dark-mode-only)

## Install

Use Git and a 64-bit Python 3.11–3.14 environment with NumPy and SciPy wheels
available for your platform. The generator runs on CPU. Installation pulls
NumPy 2.3.5 and SciPy 1.16.3 and uses setuptools 80.9.0 in an isolated
build environment.

```sh
git clone https://github.com/Tafsut-FM/tafsut-timeseries-generator.git
cd tafsut-timeseries-generator
python -m venv .venv
```

### Linux or macOS

```sh
source .venv/bin/activate
python -m pip install .
python -m pip check
tafsut-generate
```

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\tafsut-generate.exe
```

`python -m tafsut_generator` is equivalent to the installed command when
run with the environment's Python executable.

## Default output

The command produces one batch of **256 × 1,216** values in `float32`. Each row
is a synthetic trajectory with a 1,024-step context, a 128-step horizon, and
space for a second window shifted by 64 steps. Each of the 24 components
contributes rows to the batch.

| File under `tafsut-buffer/` | Contents |
| --- | --- |
| `data/batch_000000.npy` | Two-dimensional NumPy array of trajectories |
| `ready/batch_000000.json` | Array path, shape, dtype, size, generation ID, seed, and component weights and row counts |
| `buffer_state.json` | Resolved preset, runtime versions, buffer configuration signature, and final status `complete` |

Load the array and extract the first context and its forecast target.

```python
import numpy as np

series = np.load("tafsut-buffer/data/batch_000000.npy", allow_pickle=False)
context = series[:, :1024]
target = series[:, 1024:1152]
observed = np.isfinite(series)
```

Positive infinity marks missing observations. Zero is a valid observation.
For window index `i`, the context begins at `i * stride` and the target begins
`C` steps later. The row width is `C + H + (windows - 1) * stride`.

## Configure a run

Run `tafsut-generate --help` for all options. Choose an empty output directory
when changing the mixture, geometry, row count, seed, dtype, or runtime.

| Options | Meaning and defaults |
| --- | --- |
| `--context`, `--horizon`, `--windows`, `--stride` | Context 1024, horizon 128, two windows, stride equal to half the horizon rounded down |
| `--rows`, `--dtype`, `--seed` | 256 trajectories per batch, `float32`, seed 42 |
| `--config`, `--export-preset` | Load a versioned mixture JSON file or copy the bundled preset to a new file for editing |
| `--workers`, `--chunk-size`, `--timeout` | One CPU worker, up to 64 rows per task, 1,800-second parallel chunk timeout |
| `--output-dir`, `--batches`, `--buffer-depth`, `--poll-seconds` | Output in `tafsut-buffer`, one total batch, two ready-batch slots, one-second polling when full |

To change component weights or settings, export the preset and edit the JSON.

```sh
tafsut-generate --export-preset mixture.json
tafsut-generate --config mixture.json --output-dir custom-buffer --context 2048 --horizon 256 --rows 1000 --workers 4
```

A version 1 preset has a `name`, a shared `base` object, and an ordered
`components` array. Each entry has a unique `name`, a nonnegative `weight`, and
an optional `config` object. Component values override the corresponding
shared values, including entire nested mappings. Other settings use the
dataclass defaults in [`GeneratorConfig`](src/tafsut_generator/settings.py).
Weights are relative. A zero weight disables that entry. The producer allocates
rows by largest remainder, breaking ties in preset order. Small batches can
allocate zero rows to low-weight components.

Add components by combining generator settings in a new entry, or set
`"sampler": "my_package.samplers:sample"` to use a function from a package you
install in the same environment. The producer imports the function from the
preset, so use presets and sampler packages from sources you trust.

```python
import numpy as np
from tafsut_generator.settings import GeneratorConfig

def sample(config: GeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    steps = np.arange(config.total_length)
    phase = rng.uniform(0, 2 * np.pi)
    return np.sin(2 * np.pi * steps / 24 + phase) + rng.normal(0, 0.1, steps.size)
```

The sampler accepts a `GeneratorConfig` and a per-row NumPy RNG and returns a
one-dimensional real array of length `config.total_length`. Use `np.nan` for
missing values. Make the function importable at module level for
multiprocessing and use the supplied RNG for reproducibility.

## Generator architecture

The preset selects a component configuration for each row. The
[`SyntheticTimeSeriesGenerator`](src/tafsut_generator/generator.py) builds the
row by passing a signal, its metadata, and the row's random number generator
through the enabled models. Each model has its own implementation and can be
called directly from Python.

| Stage | White-box models |
| --- | --- |
| Carrier | [Multiscale seasonality](src/tafsut_generator/models/seasonality.py) starts from periodic shapes. [Canonical processes](src/tafsut_generator/models/canonical.py) provide an alternative starting signal, including pulses, counters, and renewal events. |
| Calendar and delayed response | [Latent calendars](src/tafsut_generator/models/calendar.py) mix recurring [templates](src/tafsut_generator/models/calendar_templates.py). The [lagged driver](src/tafsut_generator/models/lagged.py) adds delayed responses. |
| Modulation and trend | [Amplitude modulation](src/tafsut_generator/models/modulation.py) scales the signal before the [trend](src/tafsut_generator/models/trend.py) is added. Frequency modulation can warp the time axis after the carrier, before the trend, or before changepoints. |
| Events and residual dynamics | [Impulses and changepoints](src/tafsut_generator/models/events.py) introduce shocks and structural changes. [Residual models](src/tafsut_generator/models/residuals.py) add autoregression, volatility, and long memory. |
| Activity and observations | [Intermittency](src/tafsut_generator/models/intermittency.py) introduces sparse activity and counts. [Scaling and observation](src/tafsut_generator/models/observation.py) apply affine transforms, measurement noise, and recording effects. |

The [atomic shape generator](src/tafsut_generator/models/atomic.py) supplies
reusable curves for seasonality, calendars, and impulses.

## Stream batches

Use one producer and one consumer per buffer directory on a local filesystem.

[![The consumer replays batch 0 and then loads batch 1. One of the two scored passes uses a new generation, giving 50% freshness in the example window.](docs/streaming-flow-light.svg#gh-light-mode-only)](docs/streaming-flow-light.svg#gh-light-mode-only)
[![The consumer replays batch 0 and then loads batch 1. One of the two scored passes uses a new generation, giving 50% freshness in the example window.](docs/streaming-flow-dark.svg#gh-dark-mode-only)](docs/streaming-flow-dark.svg#gh-dark-mode-only)

During Tafsut-Synth training, **842 of 3,150 epochs (26.7%)** loaded a new
generation of one million series. The [technical report](https://arxiv.org/pdf/2611.38847#page=32)
counts the first load after a resume as neither fresh nor replayed. The upper
graph shows the fraction of fresh epochs in each window, with the full-stage
percentages in green. The lower graph shows the last 50 epochs of the
highlighted stage.

[![Tafsut-Synth buffer freshness by training stage. Fresh epochs accounted for 20.7% of base training, peaked at 50.0% at 32K and fell to 32.0% at 64K.](docs/training-freshness-light.svg#gh-light-mode-only)](docs/training-freshness-light.svg#gh-light-mode-only)
[![Tafsut-Synth buffer freshness by training stage. Fresh epochs accounted for 20.7% of base training, peaked at 50.0% at 32K and fell to 32.0% at 64K.](docs/training-freshness-dark.svg#gh-dark-mode-only)](docs/training-freshness-dark.svg#gh-dark-mode-only)

```sh
tafsut-generate --output-dir training-buffer --batches 0 --rows 4096 --workers 4
```

The producer atomically publishes each ready manifest after writing its data
file. Import `ready_batches(directory)` from `tafsut_generator.buffer` to get ready
manifests in generation order. Resolve each manifest's `path` relative to the
buffer directory. After a pass, call `ready_batches(directory)` again. If no
newer generation is ready, start another pass over the active array. The
producer retains that generation until you acknowledge a newer one.
To measure freshness over a window, score each pass after the initial load
as `1` when it uses a newer generation or `0` when it replays the active one.
Divide the number of fresh passes by the number of scored passes in that
window. The two-pass example has one replay and one switch, giving 50%.

When switching to a new batch, close any open handles and
memory maps of older files and call `acknowledge(directory, generation_id)` from the
same module. The producer can then reclaim all batches older than the
acknowledged generation. It waits when all ready slots are occupied.

Create a file named `STOP` in the buffer directory to stop between batches.
Remove that file before resuming. Reuse the same configuration to resume at the
next generation. A positive `--batches` value is the cumulative generation
limit, so increase it to append on restart. Without a consumer, keep this limit
within the available ready slots.

## Reproduce the default

Use the versions pinned above in a fresh environment. The default seed is
`42` and the first generation ID is `0`. NumPy's `SeedSequence` derives
separate streams for shuffling and for each component in preset order. Each
row uses its component-local index. Worker count and task size can change
without changing the array in the same environment. JSON timestamps and timing
measurements vary by run. Numerical results may differ across platforms.

Run `python -m unittest discover -s tests -v` in the installed environment to
check the output contract, worker-count reproducibility, and online buffer lifecycle.

## Synthetic-only forecasting results

The Tafsut technical report compares Tafsut-Synth, a forecaster trained on
series from this generator, with other synthetically trained models on
GIFT-Eval and FEV-Bench. At a shared 8K history cap, Tafsut-Synth reduces
normalized MASE relative to Chronos-2 Synth by 2.65% on GIFT-Eval and 1.53%
on FEV-Bench.

[![Synthetic-only forecasting results on GIFT-Eval and FEV-Bench. The four panels compare Tafsut-Synth at 8K and 32K with Chronos-2 Synth, TabPFN-TS, and TempoPFN.](docs/synthetic-benchmark-light.svg#gh-light-mode-only)](docs/synthetic-benchmark-light.svg#gh-light-mode-only)
[![Synthetic-only forecasting results on GIFT-Eval and FEV-Bench. The four panels compare Tafsut-Synth at 8K and 32K with Chronos-2 Synth, TabPFN-TS, and TempoPFN.](docs/synthetic-benchmark-dark.svg#gh-dark-mode-only)](docs/synthetic-benchmark-dark.svg#gh-dark-mode-only)

Scores are geometric means of task error ratios relative to Seasonal Naive.
Lower is better. The axes are cropped. Dashed TabPFN-TS bars on FEV-Bench
show its published run with known-future covariates.

## License

Released under the [MIT License](LICENSE).
