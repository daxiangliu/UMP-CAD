# [AAAI 2027] UMP-CAD

## Uncertainty-Aware Multimodal Probabilistic Modeling for Text-to-CAD Retrieval

**Xiaoling Luo¹˒² · [Daxiang Liu¹˒²](https://daxiangliu.github.io/) · Chengliang Liu³ · Honghu Pan⁴***

¹ College of Computer Science and Software Engineering, Shenzhen University, Shenzhen, China  
² Intelligent Computing Center, Shenzhen University  
³ Faculty of Science and Technology, University of Macau, Macau, China  
⁴ School of Artificial Intelligence and Robotics, Hunan University, Changsha, China

\* Corresponding author: Honghu Pan

**Accepted at AAAI 2027.**

[Project page](https://daxiangliu.github.io/ump-cad/)

## Release status

This repository currently contains project documentation only. The implementation, training and evaluation scripts, and model checkpoints are not publicly available. No code release date has been announced.

## Overview

UMP-CAD retrieves CAD models from natural-language descriptions using complementary construction sequences and geometric point clouds. It models input-dependent uncertainty and differences in reliability between CAD representations through three components:

- **MGUM — Modality-Specific Gaussian Uncertainty Modeling:** represents text, CAD sequences, and point clouds as Gaussian embeddings with learned means and variances.
- **RGMF — Reliability-Guided Multimodal Fusion:** uses normalized inverse mean variances to weight CAD representations and moment matching to preserve both within-branch uncertainty and cross-representation disagreement.
- **UDAL — Uncertainty-Driven Adaptive Alignment Learning:** uses sample-level reliability to adapt the fused and auxiliary retrieval objectives and calibrates uncertainty against cross-modal matching difficulty.

Figures and additional analyses are available on the [project page](https://daxiangliu.github.io/ump-cad/).

## Results

| Dataset | Method | R@1 ↑ | R@5 ↑ | R@10 ↑ | MedR ↓ | Rsum ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Text2CAD | IMMA | 9.18 | 26.01 | 35.74 | 26 | 70.93 |
| Text2CAD | **UMP-CAD** | **9.95** | **26.03** | **35.86** | **26** | **71.84** |
| CADTranslator | IMMA | 7.40 | 20.92 | 30.11 | 35 | 58.43 |
| CADTranslator | **UMP-CAD** | **8.09** | **21.65** | **30.63** | **33** | **60.37** |

Recall values are percentages. MedR is median rank; lower is better. Rsum = R@1 + R@5 + R@10. These are the results reported in the paper.

## Citation

```bibtex
@inproceedings{luo2027umpcad,
  title     = {Uncertainty-Aware Multimodal Probabilistic
               Modeling for Text-to-CAD Retrieval},
  author    = {Xiaoling Luo and Daxiang Liu
               and Chengliang Liu and Honghu Pan},
  year      = {2027},
  booktitle = {Proceedings of the AAAI Conference
               on Artificial Intelligence}
}
```

The citation is preliminary; volume, page numbers, and the official paper link will be added when confirmed.
