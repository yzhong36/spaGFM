# spaGFM

```{div} landing-tagline
A scalable graph foundation model for spatial transcriptomics analyses.
```

```{div} landing-badges
[![Python](https://img.shields.io/badge/Python_3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch_2.10+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub](https://img.shields.io/github/stars/yzhong36/spaGFM?style=flat&logo=github&label=GitHub)](https://github.com/yzhong36/spaGFM)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-model_zoo-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/tinywind123/spaGFM)
```

spaGFM is a graph foundation model for image-based spatial transcriptomics.
It serializes cellular neighborhoods through random walks, which turns tissue
organization into sequences a transformer can read, and it replaces classical
graph message passing with augmented self-supervised neighborhood
reconstruction. Pretrained on 43.9 million cells from 132 image-based spatial
transcriptomics datasets, spaGFM produces representations at both the **cell**
and the **neighborhood** level that transfer across tissues, disease contexts
and spatial technologies.

```{image} _static/img/model.png
:alt: Overview of the spaGFM model
:class: model-figure
:width: 100%
```

::::{grid} 1 2 3 3
:gutter: 3
:margin: 4 4 0 0

:::{grid-item-card} {octicon}`download;1.2em;sd-mr-1` Installation
:link: installation
:link-type: doc

Set up the conda environment and install spaGFM from source.
:::

:::{grid-item-card} {octicon}`rocket;1.2em;sd-mr-1` Quickstart
:link: quickstart
:link-type: doc

From an `AnnData` object to cell and neighborhood embeddings in a few lines.
:::

:::{grid-item-card} {octicon}`mortar-board;1.2em;sd-mr-1` Tutorials
:link: tutorials/index
:link-type: doc

Worked notebooks: zero-shot label transfer and fine-tuning on CosMx lung data.
:::

:::{grid-item-card} {octicon}`light-bulb;1.2em;sd-mr-1` How it works
:link: concepts
:link-type: doc

Cellular graphs, random walks, the two encoders and the data spaGFM expects.
:::

:::{grid-item-card} {octicon}`code-square;1.2em;sd-mr-1` API reference
:link: api/index
:link-type: doc

Python functions and classes for graph building, inference and fine-tuning.
:::

:::{grid-item-card} {octicon}`terminal;1.2em;sd-mr-1` Command line
:link: cli
:link-type: doc

The `spagfm-*` tools for batch inference, fine-tuning and evaluation.
:::

:::{grid-item-card} {octicon}`package;1.2em;sd-mr-1` Model zoo
:link: model-zoo
:link-type: doc

Pretrained human and mouse checkpoints, with 36M or 317M parameters.
:::

:::{grid-item-card} {octicon}`mark-github;1.2em;sd-mr-1` GitHub
:link: https://github.com/yzhong36/spaGFM

Found a bug or want to contribute? The source and issue tracker are on GitHub.
:::

:::{grid-item-card} {octicon}`quote;1.2em;sd-mr-1` Citation
:link: citation
:link-type: doc

How to cite spaGFM if it is useful for your research.
:::
::::

## What spaGFM is used for

The preprint applies the pretrained model to three settings:

- identifying tertiary lymphoid structures across cancer cohorts and spatial platforms;
- capturing cell-level transcriptomic perturbation responses associated with T cell
  vicinity in spatial CRISPR experiments;
- characterizing glomerular organization associated with pathological grade in
  diabetic kidney disease biopsies.

See {doc}`citation` for the reference.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: Guides

tutorials/index
concepts
```

```{toctree}
:hidden:
:caption: Reference

api/index
cli
model-zoo
```

```{toctree}
:hidden:
:caption: Project

release-notes
citation
acknowledgements
GitHub <https://github.com/yzhong36/spaGFM>
Hugging Face <https://huggingface.co/tinywind123/spaGFM>
```
