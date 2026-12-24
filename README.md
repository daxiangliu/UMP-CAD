<h1 align="center">[AAAI 2027] UMP-CAD</h1>

<h3 align="center">Uncertainty-Aware Multimodal Probabilistic Modeling<br>for Text-to-CAD Retrieval</h3>

<p align="center">
  Xiaoling Luo<sup>1,2</sup> &nbsp;·&nbsp;
  <a href="https://daxiangliu.github.io/">Daxiang Liu</a><sup>1,2</sup> &nbsp;·&nbsp;
  Chengliang Liu<sup>3</sup> &nbsp;·&nbsp;
  Honghu Pan<sup>4,*</sup>
</p>

<p align="center">
  <sup>1</sup> College of Computer Science and Software Engineering, Shenzhen University, Shenzhen, China<br>
  <sup>2</sup> Intelligent Computing Center, Shenzhen University<br>
  <sup>3</sup> Faculty of Science and Technology, University of Macau, Macau, China<br>
  <sup>4</sup> School of Artificial Intelligence and Robotics, Hunan University, Changsha, China
</p>

<p align="center"><sup>*</sup> Corresponding author: Honghu Pan</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-Accepted-245edb" alt="Accepted at AAAI">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white" alt="Python 3.9">
  <img src="https://img.shields.io/badge/PyTorch-2.2.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.2.1">
</p>

<p align="center"><b>Paper</b> · To be released &nbsp;&nbsp; | &nbsp;&nbsp; <b>Project page</b> · Coming soon</p>



This repository provides the official PyTorch implementation of **UMP-CAD**, accepted at **AAAI**. Given a natural-language description, UMP-CAD retrieves CAD models by combining their **construction sequences** and **geometric point clouds** with explicit uncertainty modeling.

<p align="center">
  <img src="assets/retrieval.webp" alt="Top-5 retrieval comparison between RMARN and UMP-CAD" width="100%">
</p>

> A recorded example from the paper. RMARN is shown above UMP-CAD; green, orange, and red boxes mark correct, partially matched, and incorrect retrievals.

[Method](#method) · [Results](#results) · [Installation](#installation) · [Data preparation](#data-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

## Method

UMP-CAD connects three components:

- **MGUM — Modality-Specific Gaussian Uncertainty Modeling.** Represent text, CAD sequences, and point clouds as Gaussian embeddings with learned means and variances.
- **RGMF — Reliability-Guided Multimodal Fusion.** Combine CAD representations through reliability-weighted moment matching, accounting for within-modality uncertainty and cross-modality disagreement.
- **UDAL — Uncertainty-Driven Adaptive Alignment Learning.** Adapt cross-modal alignment to sample reliability and calibrate uncertainty with retrieval errors.

<p align="center">
  <img src="assets/framework.webp" alt="UMP-CAD framework with MGUM, RGMF, and UDAL" width="100%">
</p>

The model and fusion are implemented in [`models/text2cad.py`](models/text2cad.py); the objectives and Gaussian retrieval similarity are in [`models/loss.py`](models/loss.py).

## Results

Paper results for text-to-CAD retrieval:

| Dataset | Method | R@1 ↑ | R@5 ↑ | R@10 ↑ | MedR ↓ | Rsum ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Text2CAD | IMMA | 9.18 | 26.01 | 35.74 | 26 | 70.93 |
| Text2CAD | **UMP-CAD** | **9.95** | **26.03** | **35.86** | **26** | **71.84** |
| CADTranslator | IMMA | 7.40 | 20.92 | 30.11 | 35 | 58.43 |
| CADTranslator | **UMP-CAD** | **8.09** | **21.65** | **30.63** | **33** | **60.37** |

Recall values are percentages. MedR is median rank. **Paper Rsum = R@1 + R@5 + R@10**. The current evaluation script additionally reports R@2 and R@20; its logged Rsum sums all five reported recall levels.

## Installation

Training and evaluation require an NVIDIA GPU with CUDA support. The supplied environment specifies Python 3.9, PyTorch 2.2.1, and pythonOCC 7.7.2.

```bash
git clone https://github.com/daxiangliu/UMP-CAD.git
cd UMP-CAD
conda env create -f environment.yml
conda activate ump-cad
```

The repository does not include datasets, pretrained CLIP files, or UMP-CAD checkpoints.

## Data preparation

Prepare paired CAD sequences, point clouds, text annotations, and split files before training. CAD sequence processing utilities are provided in [`CadSeqProc/`](CadSeqProc/README.md); the [Text2CAD dataset and preparation instructions](https://github.com/SadilKhan/Text2CAD) are a starting point.

The loader expects the following local layout, where each sample UID is `<group>/<sample>`:

```text
data/
├── cad_seq/
│   └── <group>/<sample>/seq/
│       ├── <sample>.pth        # Contains vec and mask_cad_dict
│       └── <sample>_pc.pth     # Point cloud with XYZ coordinates
└── dataprep/
    ├── text2cad_v1.1.csv       # Columns: uid, abstract
    ├── train_test_val.json     # Keys: train, validation, test
    └── openai/clip-vit-large-patch/
```

Set these fields in both [`config/trainer.yaml`](config/trainer.yaml) and [`config/inference.yaml`](config/inference.yaml):

| Field | Purpose |
| --- | --- |
| `text_encoder.text_embedder.cache_dir` | Local CLIP tokenizer and text-model directory, or a compatible Hugging Face model ID |
| `train_data.cad_seq_dir` / `test_data.cad_seq_dir` | Root of the paired CAD sequence and point-cloud files |
| `train_data.prompt_path` / `test_data.prompt_path` | Text annotation file |
| `train_data.split_filepath` / `test_data.split_filepath` | JSON containing sample UIDs for each split |

The text encoder expects **768-dimensional** CLIP token embeddings; `openai/clip-vit-large-patch14` is a compatible model ID. To use it from Hugging Face, set `cache_dir` to this ID and allow the initial model download, or save the tokenizer and text model locally at the configured path.

For **CADTranslator**, select `--dataset cadtranslator` and update the annotation and split paths. Its prompt file uses one `<group>/<sample>/<description>` entry per line. Changing the command-line dataset flag does not change the paths automatically.

## Training

Run the supplied single-GPU configuration:

```bash
bash train.sh
```

Edit `train.sh` to select the dataset, GPU, experiment name, and loss weights. Adjust batch size, epochs, data paths, and validation/checkpoint intervals in `config/trainer.yaml`.

The supplied defaults use a batch size of 64, 140 epochs, validation every 5 epochs (also at the starting epoch), and periodic checkpoints every 10 epochs. Reduce the batch size to fit available GPU memory.

Checkpoints are written under `checkpoints/<dataset>/<exp_name>/models/`:

| File | Saved when |
| --- | --- |
| `Best_R1.pth` | Validation text-to-CAD R@1 improves |
| `Epoch_<epoch>.pth` | The configured checkpoint interval is reached |

Rsum remains a reported metric and does not select checkpoints. To resume training, set `train.checkpoint_path` to a saved checkpoint. The loader restores the model, optimizer when compatible, starting epoch, and best R@1 recorded in its metadata.

## Evaluation

Set `test.checkpoint` in `config/inference.yaml` to a filename under the same experiment's `models/` directory. The default is **`Best_R1.pth`**.

```bash
bash test.sh
```

The evaluator reports text-to-CAD and CAD-to-text retrieval for sequence-only, point-only, and fused CAD representations, including recall, median rank, and summed recall. Logs are stored in `checkpoints/<dataset>/<exp_name>/`.

`bash vis.sh` currently invokes the same retrieval evaluator; it does not export CAD renderings or an interactive gallery.

<details>
<summary>Repository structure</summary>

```text
UMP-CAD/
├── assets/                 # Paper figures used in this README
├── CadSeqProc/             # CAD preprocessing and geometry utilities
├── config/                 # Training and inference configurations
├── dataset/                # Paired text / sequence / point-cloud loader
├── models/                 # Encoders, Gaussian fusion, and UDAL objectives
├── environment.yml         # Conda environment
├── train.py / train.sh     # Training entry points
├── test.py / test.sh       # Retrieval evaluation
└── vis.py / vis.sh         # Retrieval inspection entry points
```

</details>

## Citation

The paper link and final citation will be added when the proceedings information is available. The following entry is preliminary and omits the unconfirmed year, volume, and pages:

```bibtex
@inproceedings{luo_umpcad,
  title     = {Uncertainty-Aware Multimodal Probabilistic
               Modeling for Text-to-CAD Retrieval},
  author    = {Xiaoling Luo and Daxiang Liu
               and Chengliang Liu and Honghu Pan},
  booktitle = {Proceedings of the AAAI Conference
               on Artificial Intelligence}
}
```

## Acknowledgements and license

We thank [Text2CAD](https://github.com/SadilKhan/Text2CAD), [SkexGen](https://github.com/samxuxiang/SkexGen), and [pythonocc-utils](https://github.com/tpaviot/pythonocc-utils) for the CAD processing utilities and components used in this repository.

UMP-CAD’s original contributions and Text2CAD adaptations use **CC BY-NC-SA 4.0** (noncommercial, attribution, share-alike). Separately licensed components retain their own terms. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [licenses/](licenses/).
