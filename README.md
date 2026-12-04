# sim-toolbox

Reusable utility functions for my structured illumination microscopy (SIM) pipeline.
Acquisition and reconstruction live in a separate repository (`sim-pipeline`).

## Installation

```bash
git clone https://github.com/jobrDev/sim-toolbox.git
cd sim-toolbox
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Structure

| Module | Purpose |
|---|---|
| `sim_toolbox.io` | Reading and writing image stacks and metadata |
| `sim_toolbox.preprocessing` | Background, noise, normalization, flat-field |
| `sim_toolbox.sim` | OTF, pattern estimation, phase helpers |
| `sim_toolbox.quality` | Resolution and artifact metrics |
| `sim_toolbox.visualization` | Plotting helpers |
| `sim_toolbox.utils` | Shared small helpers |

## Usage

```python
from sim_toolbox.preprocessing import normalize_percentile

img_norm = normalize_percentile(img, low=1, high=99.8)
```

## Tests

```bash
pytest
```
