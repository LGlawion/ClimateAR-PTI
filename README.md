# Temporal consistency parameterization in diffusion modelling

Code for *Beyond Resolution: Inference-Time Parameterized Temporal Consistency in Generative
Regional Climate Downscaling* [preprint](https://arxiv.org/abs/2611.27641).

## Idea

Generative downscaling models usually generate each time step independently, so consecutive fields are
plausible on their own but lack temporal coherence.

We introduce a noise-conditioned teacher-forcing training scheme, conditioning the model on a noised previous high-resolution state.
At inference, the noise parameter $\tau$ controls the temporal coupling, enabling a continuous interpolation between 
autoregressive (AR) and per-timestep independent (PTI) sampling.


## Application

The framework is applied to generative emulation of the ICON regional climate simulation (EURO-CORDEX domain), downscaling coarse AWI-CM1 storyline simulations to higher-resolution fields of 2-meter temperature and precipitation.

The reference dataset is available on [Zenodo](https://doi.org/10.5281/zenodo.25095124).

## Installation

```bash
git clone https://github.com/LGlawion/ClimateAR-PTI.git
cd ClimateAR-PTI
uv sync            # creates .venv and installs the locked dependencies
```

## Usage
1. **Download data** https://doi.org/10.5281/zenodo.25095124
2. **Configure** Adjust paths and training parameters in `config.yaml`
3. **Train**: `uv run main`
4. **Configure inference** `config_inference.yaml`: set `paths.experiment` (the run folder), `paths.input_dir`,
   `paths.target_dir`, `paths.predictions_dir`, the `time_period`, `n_ensemble` and the noise level
   `temporal_condition_noise.step` (τ).
5. **Inference**: `uv run inference`. Results are stored as NetCDF file.

## Liscence and co

The content of this repository is licensed under the MIT License.

