# Installation

spaGFM is installed from source into a dedicated conda environment. The whole
process takes about 10–15 minutes.

## Requirements

- **Operating system:** the code is tested on Linux (RHEL 8/9 and SLES 15 SP6).
- **GPU:** a machine with a GPU is highly recommended for model evaluation.
- **Tools:** `git` and `conda` must be installed before you start.

## 1. Clone the repository

Clone with submodules so that the external dependencies under `scFM/`
(adapted versions of scGPT and scConcept) are checked out:

```bash
git clone --recurse-submodules https://github.com/yzhong36/spaGFM.git
cd spaGFM
```

:::{tip}
If you already cloned without `--recurse-submodules`, fetch the submodules with
`git submodule update --init --recursive`.
:::

## 2. Create the conda environment

```bash
conda env create -f environment.yaml
conda activate spaGFM
```

This installs `python=3.10`, `torch==2.10.0` for CUDA 12.6 and the runtime
dependencies for all modules, including PyTorch Geometric, scanpy and the two
single-cell foundation models in `scFM/`.

## 3. Install spaGFM

From the repository root:

```bash
pip install -e .
```

## Check the installation

```bash
python -c "import spaGFM, torch; print(torch.__version__, torch.cuda.is_available())"
spagfm-inference --help
```

The second command confirms that the {doc}`command-line tools <cli>` are on
your `PATH`.

## Next steps

- Download a pretrained checkpoint from the {doc}`model-zoo`.
- Run the {doc}`quickstart` on your own data.
