# PathMarker

**A Unified Foundation Model for Quantitative Tumor Profiling and Interpretable Biomarker Discovery**

[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/Casperhhh/PathMarker)

[Installation](#installation) · [Notebook demo](#notebook-demo) · [Segmentation](#segmentation) · [Tumor profiling](#tumor-profiling) · [Clinical prediction and biomarker discovery](#clinical-prediction-and-biomarker-discovery)

## Abstract

Histopathology images capture tissue architecture and cellular organization that reflect tumor biology and clinical outcomes, yet quantifying these patterns at scale remains challenging. Here we present PathMarker, a promptable pathology foundation model pretrained on 3.86 million image–concept pairs by aligning image regions with hierarchical pathology concepts in hyperbolic space. Across 46 datasets, PathMarker outperformed the strongest foundation model baselines by 7.5 and 13.2 percentage points (pp) in mean Dice for tissue and cellular structures, respectively. These gains were particularly pronounced for challenging targets, reaching 20.5 pp for highly irregular tissues, 15.0 pp for small cells and 13.2 pp for densely packed cells. Building on PathMarker, we developed a scalable framework that transforms segmentation results into quantitative tumor profiles for clinical prediction and biomarker discovery. Across 17 clinical cohorts comprising 8,863 patients with breast, colorectal, thyroid and gastric cancers, the framework identified a total of 167 task-specific biomarkers for predicting ER, PR and HER2 status, molecular subtype, pathological stage, mismatch repair status, BRAF mutation status and survival. The resulting biomarker panels predicted overall and disease-free survival in independent external cohorts (C-indices up to 0.76), with individual spatial immune biomarkers also demonstrating high prognostic value. Notably, among patients with stage III colorectal cancer, the association between adjuvant chemotherapy and survival varied with tumor–lymphocyte proximity (interaction *P* < 0.01), with longer survival observed in treated patients with low proximity. These findings establish PathMarker as a foundation for quantitative tumor profiling and systematic biomarker discovery from routine histology.

![PathMarker and ground-truth masks for nine tissue and nine cellular segmentation examples](docs/assets/pathmarker-segmentation.webp)

## Installation

Use Linux with CUDA-enabled PyTorch and matching torchvision. Install both from the [PyTorch installation selector](https://pytorch.org/get-started/locally/) in the activated environment before running the pip command.

```bash
git clone https://github.com/Casperqian/PathMarker.git
cd PathMarker
conda create -n sam3 python=3.12 -y
conda activate sam3
```

```bash
python -m pip install -e './sam3[train,dev]' einops pillow wandb pytorch-lightning
```

This installs the local package in editable mode, its training and development dependencies, and the additional libraries in the same environment. Whole-slide processing also requires [OpenSlide](https://openslide.org/download/) and its Python bindings. KFB slides require the vendor's `Aslide` reader.

## Notebook demo

Open the [PathMarker demo notebook](notebooks/pathmarker_demo.ipynb) to compare ground truth with text, box, and point prompt predictions on five tissue and five cellular examples. The final section lets you place positive and negative points interactively in a browser.

After installing PathMarker and requesting access to the [model weights on Hugging Face](https://huggingface.co/Casperhhh/PathMarker), run the following from the repository root:

```bash
python -m pip install jupyterlab matplotlib ipympl ipywidgets
hf auth login
jupyter lab notebooks/pathmarker_demo.ipynb
```

The example images and binary masks are resized patches from [SICAPv2](https://data.mendeley.com/datasets/9xxm58dvs3/2), [Lung-Seg](https://zenodo.org/records/12818382), [Digital Pathology Dataset for Prostate Cancer Diagnosis](https://zenodo.org/records/5971764), [HuBMAP](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature), [DigestPath](https://digestpath2019.grand-challenge.org/Home/), [CoNIC](https://conic-challenge.grand-challenge.org/), and [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/). The examples retain their source dataset terms, including [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for CoNIC and PanNuke and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for Lung-Seg.

## Segmentation

Set local data paths in [`dataset_paths.py`](sam3/sam3/train/data/dataset_paths.py) and obtain the initialization checkpoint from [SAM 3](https://github.com/facebookresearch/sam3). Review the specific paths and GPU settings in the [launch scripts](sam3/scripts) before running them. From the repository root:

```bash
cd sam3
bash scripts/pretrain.sh       # Image–concept pretraining
bash scripts/finetune.sh       # Tissue semantic segmentation
bash scripts/finetune_inst.sh  # Cell instance segmentation
bash scripts/inference.sh      # Semantic segmentation evaluation
```

## Tumor profiling

Place whole-slide images under `TCGA_ROOT/<COHORT>/`. From the repository root, run tissue and cell segmentation with trained checkpoints, then extract pathomic features.

```bash
export TCGA_ROOT=/path/to/slides COHORT=your_cohort OUTPUT_ROOT=/path/to/features
export TISSUE_CHECKPOINT=/path/to/tissue.pt CELL_CHECKPOINT=/path/to/cell.pt
export CUDA_IDS=0 LIMIT_SLIDES=1

bash biomarker/tme/run_tme_tissue_segment.sh
bash biomarker/tme/run_tme_cell_segment.sh
bash biomarker/tme/run_tme_readout_cpu.sh
```

Set `LIMIT_SLIDES=0` for the full cohort. The pipeline writes per-slide feature tables and a cohort matrix at `OUTPUT_ROOT/<COHORT>/TME_Readout_Matrix.csv`. The [feature schema](biomarker/tme/TME_Readout_Format.csv) lists the measurements.

## Clinical prediction and biomarker discovery

The framework aggregates slide features by case, selects a feature panel on development data, and evaluates the fitted model on a fixed external cohort. Choose a task from the [task configuration](biomarker/downstream/lasso/settings.py). From the repository root:

```bash
export LABEL_ROOT=/path/to/prepared_labels READOUT_ROOT=/path/to/features
export RESULTS_ROOT=/path/to/results PATHMARKER_TASK='task-name'
python -m biomarker.downstream.lasso.run_lasso --tasks "$PATHMARKER_TASK" --workers 1
```

Each task has a predefined external cohort. To select a configuration explicitly, pass `--settings task/external-cohort`. 
## Acknowledgments

We thank the [SAM 3](https://github.com/facebookresearch/sam3) authors for releasing their implementation. [SAM 3 license](sam3/LICENSE)
