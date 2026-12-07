# Knowledge distillation for cardiac MRI segmentation on edge devices

We distil [CineMA](https://github.com/mathpluscode/CineMA), a cardiac cine MRI foundation model, into small student models that can run on a Raspberry Pi. MSc in Computing practicum at Dublin City University, 2026, by Mugunth J Chandirasekaran and Niall Bermingham.

## Results reported in the paper

- The teacher (126M parameters) ran out of memory on the Raspberry Pi.
- The Small Conv-UNetR student reaches a macro Dice of 0.873 against the teacher's 0.949, at 40x compression.
- The Tiny student reaches 165x compression with a larger accuracy cost.
- Accuracy drops substantially for both students on MnMs and MnMs2.

Details are in the [final paper](docs/final%20paper/Knowledge_Distillation_for_Deploying_Cardiac_MRI_Segmentation_Models_on_Resource-Constrained_Devices.pdf) and the [literature review](docs/literature_review/Literature_Review_of_Knowledge_Distillation_on_Embedded_Devices.pdf).

## Layout

| Path | Contents |
| --- | --- |
| `build/knowledge-distillation/` | Training, evaluation, export and benchmarking pipeline |
| `build/new-knowledge-distillation/` | Variant with a pure CNN UNet student |
| `build/sax_standalone/` | Standalone short-axis segmentation inference, extracted from CineMA |
| `data/` | Script that pulls model data |
| `docs/` | Paper and literature review |

## Setup

Each project under `build/` has its own `pyproject.toml` and `uv.lock` and asks for Python 3.14.

```bash
cd build/knowledge-distillation
uv sync
uv run main.py --help
```

No datasets or trained weights are included. `CINEMA_DATA_DIR` sets where datasets are stored (default `~/.cache/cinema_datasets/`).

## Third-party code

`build/sax_standalone/sax_segmentation/` is extracted from CineMA, which is MIT licensed. See [its license](build/sax_standalone/LICENSE-CineMA). Source files note further upstream references.
