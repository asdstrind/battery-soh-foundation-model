# Battery SOH Foundation Model

English · [简体中文](README_zh.md)

Research code accompanying [*Generalized foundation model for lithium-ion battery state-of-health prediction with distribution metric learning*](https://doi.org/10.1016/j.est.2026.120566).

The study uses data from multiple source domains to learn transferable features for lithium-ion battery state-of-health (SOH) estimation when labeled target-domain data are scarce. It uses maximum mean discrepancy (MMD) for feature-distribution alignment. This repository provides the implementation and dataset documentation for academic inspection.

## Repository layout

| Path | Contents |
| --- | --- |
| [`test_version/functions/`](test_version/functions/) | Model, loss, data loading, and training implementations |
| [`test_version/`](test_version/) | Historical experiment and plotting notebooks |
| [`test_version/data_process/`](test_version/data_process/) | Source-dataset preprocessing notebooks |
| [`scripts/`](scripts/) | Dataset conversion, download, verification, and release utilities |
| [`docs/`](docs/) | Dataset documentation and cell-level train/test assignments |

## Environment and data access

Create an isolated Python environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Select a PyTorch build compatible with your CPU or CUDA environment.

Processed data and model checkpoints are stored separately in **private Hugging Face repositories**. Access to this GitHub repository does not grant access to those files.

| Artifact | Repository | Revision |
| --- | --- | --- |
| Processed benchmark dataset | `coinlearner/battery-soh-benchmark` | `data-v1.0.0` |
| Model checkpoints | `coinlearner/battery-soh-foundation-model` | `model-v1.0.0` |

See the [release manifest](metadata/release-manifest.yaml) for artifact revisions. If you already have permission to access the dataset, authenticate with Hugging Face, download the pinned revision, and verify it:

```bash
hf auth login
python scripts/download_data.py --revision data-v1.0.0
python scripts/verify_data.py data/battery-soh-benchmark
```

For non-interactive use, provide `HF_TOKEN` through the environment. Do not commit tokens.

## Reproduction notes

Notebook outputs were cleared from this research snapshot. Some notebooks refer to historical directory layouts or require additional local setup and authorized access to data and checkpoints. Use the released dataset manifest and the [dataset guide](docs/Battery_SOH_Data_README.md) to check file formats, preprocessing, cell-level assignments, and original data sources.

This source snapshot does not distribute raw third-party datasets or paper figures. For the study’s experimental results and figures, consult the [published article](https://doi.org/10.1016/j.est.2026.120566).

## Citation

Zihan Gong, Xiang Li, Wei Zhang, and Shaojie Yang. “Generalized foundation model for lithium-ion battery state-of-health prediction with distribution metric learning.” *Journal of Energy Storage*, 150 (2026), 120566. [DOI: 10.1016/j.est.2026.120566](https://doi.org/10.1016/j.est.2026.120566).

Machine-readable citation: [`CITATION.cff`](CITATION.cff). If you use the benchmark, also cite the original datasets used in your analysis; see the [dataset guide](docs/Battery_SOH_Data_README.md).

## License

The source code is available for academic inspection and research reference under an all-rights-reserved notice. The data, checkpoints, and published material remain subject to their own access and rights terms. See [`LICENSE`](LICENSE).
