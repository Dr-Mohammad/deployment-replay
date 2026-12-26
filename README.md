# Deployment-replay certificates: code, protocols and aggregate results

Material for the paper *Deployment-replay certificates: distribution-free upper bounds on the error of a clinical prediction model at a new hospital*.

A certificate bounds the mean loss of a fixed prediction model over the next patients at a new hospital. Hospitals that already have outcomes are replayed as if they were the new one, and conformal calibration over these replays gives the bound.

## Use the method on your own data

Each hospital is a pair of arrays in order of admission: predicted risks `p`, and outcomes `y` (0, 1, or NaN if unknown).

```python
import numpy as np
from preflight.replay import BRIER, Look, forecast_look, replay_table, single_look_bound

look, horizon, alpha = Look(seen=50, labels=0), 100, 0.10
hospitals = network + [new_hospital]          # list of (p, y); the new one comes last
table = replay_table(hospitals, BRIER, look, horizon)
order = np.random.default_rng(1).permutation(len(network))
fit, calibrate = order[: len(order) // 2], order[len(order) // 2 :]
bound = single_look_bound(forecast_look(table, fit), table.target, calibrate, alpha)[-1]
```

The new hospital's own target may be missing; it is never read. Every network hospital needs `horizon` recorded outcomes after the look. For several looks use `path_bounds`. Before relying on a bound, leave out each region or type of hospital in turn and check its coverage.

## Contents

| Path | Contents |
|---|---|
| `src/preflight/replay.py` | The method |
| `src/preflight/replay_eval.py`, `replay_study.py` | Comparators and the registered analysis |
| `src/preflight/replay_posthoc.py` | Post hoc extensions (not registered) |
| `src/preflight/saeh.py` | Loader of the Mexican discharge records |
| `scripts/run_replay_*.py` | Simulation, development, registered and post hoc runs |
| `protocols/` | Link to the registered protocol of this study (OSF `rnszw`) and copies of the two earlier ones (`j254u`, `uj8gn`) |
| `results/replay/` | Aggregate results; every number in the paper comes from these files |
| `DEVIATIONS.md` | Deviation log |
| `tests/` | Tests on synthetic data |

Other modules in `src/preflight/` are from the earlier studies; some are used here.

## Set up and test

Python 3.11 or later.

```bash
python -m pip install -e ".[dev,analysis]"
python -m pytest -q
```

## Data

No patient records are included. The Mexican hospital discharges are open data of the Dirección General de Información en Salud (http://www.dgis.salud.gob.mx/contenidos/basesdedatos/da_egresoshosp_gobmx.html). Fuente: SS/DGIS. The ministry has not reviewed or endorsed this work. Put `ssa_egresos_2023.zip`, `ssa_egresos_2024.zip` and `ssa_egresos_2025.zip` in `data/raw/saeh/` and the code lists in `data/raw/saeh_docs/catalogos/`. The Brazilian SIVEP-Gripe records are open data of OpenDATASUS (https://opendatasus.saude.gov.br).

## Reproduce

- `scripts/run_replay_simulation.py` needs no data.
- `scripts/run_replay_posthoc.py` retrains the registered models, checks that they give the registered results, and then runs the post hoc analyses.
- `scripts/run_replay_confirmatory.py` is the registered runner. It checks a git tag that this archive does not carry, and it refuses to overwrite the registered output.
- `scripts/make_replay_numbers.py` and `scripts/make_replay_figures.py` make the numbers, tables and figures of the paper from `results/replay/`.

## Licence

MIT, see `LICENSE`. The licence covers this repository. The source records keep the terms of the ministries that publish them.
