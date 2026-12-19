# GeoForge-Diffusion

Code for *Geologically Constrained Subsurface Modeling for Constructing Conditional Diffusion Prior*.

GeoForge-Diffusion generates time-domain acoustic impedance models and trains a diffusion prior
with optional well-log and horizon constraints. Diffusion posterior sampling (DPS) adds
post-stack seismic observations.

![Acoustic impedance sections grouped by stratigraphic architecture](docs/figures/synthetic-models.jpg)

*Figure 7. Layered, clinoform and unconformity examples from the training dataset.*

## Quick start

Use Python 3.10+ and PyTorch 2.3+. From the repository root, train a small model for two
updates on the six bundled examples and draw a sample conditioned on wells and horizons.

```bash
python -m pip install -e .
python scripts/prepare_data.py --config configs/example.yaml
python scripts/train.py --config configs/example.yaml --run-dir runs/example
python scripts/sample.py --checkpoint runs/example/checkpoints/latest.pt --sample-dir examples/sample_000868 --condition-subset both --scale-factor 2
```

## Generate impedance models

```bash
python scripts/generate.py --count 10 --output-dir runs/synthetic
python scripts/prepare_data.py --raw-dir runs/synthetic --metadata-dir runs/metadata
```

Run `generate.py` with `--style layered`, `--style clinoform` or `--style unconformity`
to select one architecture. The default is `mixed`.
[configs/geology.yaml](configs/geology.yaml) controls stratigraphy, deformation, petrophysics
and rock physics. Each sample contains impedance and horizon picks in `data.npz` and its seed
in `metadata.json`.

## Train the full model

The [Zenodo archive](https://doi.org/10.5281/zenodo.23494028) contains the 4,000 models and
fixed splits used in the paper. Extract `metadata.zip` and all 20 `synthetic_part_*.zip`
files into the repository root to create `data/metadata/` and `data/synthetic/`.

```bash
python scripts/train.py --config configs/train.yaml --run-dir runs/full
```

The [full configuration](configs/train.yaml) runs 200,000 updates.
To train on your own generated models, add `--metadata-dir runs/metadata`.

## Invert the synthetic test section

```bash
python scripts/sample.py --checkpoint runs/full/checkpoints/latest.pt --sample-dir examples/paper_case --method dps --output-dir runs/dps
```

The [paper case](examples/paper_case/sampling.json) uses three conditioning wells, eight horizons
and 32 sampling steps per realization. To omit the low-frequency background, add
`--low-frequency-weight 0` and choose a new output directory.

![Synthetic seismic data, reference impedance, background, TV inversion, DPS mean and standard deviation](docs/figures/synthetic-inversion.jpg)

*Figure 8. The bottom row shows the mean and standard deviation of 32 DPS realizations.*
[Archived results](examples/paper_case/reference_results.npz) include the TV baseline and DPS
with and without the low-frequency background.
