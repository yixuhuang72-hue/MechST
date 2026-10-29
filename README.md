# MechST: Mechanics-Informed Cell Segmentation for Spatial Transcriptomics

MechST is a mechanics-inspired approach for cell segmentation in subcellular spatial transcriptomics data. It builds upon the original BIDCell implementation and incorporates additional components for cell-boundary regularization.

## 0. Differences from the Original BIDCell

MechST is developed based on the original BIDCell implementation, with additional methodological components designed to improve cell-boundary regularity in subcellular spatial transcriptomics segmentation. While retaining the core segmentation framework of BIDCell, MechST introduces **mechanics-inspired geometric regularization** to complement the original data-driven objectives.

The main differences are summarized below:

- **Additional boundary regularization:** MechST incorporates mechanics-inspired geometric regularization terms that characterize local boundary geometry using spatial derivatives of the predicted cell-boundary representation. These terms penalize undesirable geometric patterns and encourage more regular cell boundaries.

- **Boundary-aware weighting:** MechST introduces an adaptive weighting mechanism that modulates the contribution of geometric regularization across spatial locations, allowing the regularization strength to vary with local boundary context.

- **Virtual nuclear anchors:** MechST incorporates a virtual nuclear anchoring strategy based on transcript spatial distributions to provide additional positional guidance for cell segmentation, complementing the information provided by nuclear images.

- **Preserved core framework:** MechST builds upon the original BIDCell codebase and retains its core data-processing and segmentation workflow, while extending the optimization objectives and associated components.

Importantly, the mechanics-inspired terms are used as **geometric regularizers**, rather than as direct measurements or quantitative estimates of cellular forces, stresses, or strains. Their purpose is to introduce mechanically motivated geometric priors into cell-boundary prediction.

MechST therefore represents an extension of BIDCell rather than an independent reimplementation. Please refer to the Methods section and the original BIDCell publication for further details on the underlying framework.


## 1. Installation

This project uses `uv` for Python environment and dependency management. Python 3.10 is recommended.

```bash
# Install uv if it is not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Navigate to the project directory
cd MechST

# Create the environment and install project dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate
```

Alternatively, install MechST into an existing Python environment:

```bash
uv pip install .
```

To verify the installation:

```bash
python -c "import mechst; print(mechst.__file__)"
```

**Note:** A GPU with at least 12 GB of VRAM is recommended for deep learning, and sufficient system memory is required for processing large spatial transcriptomics datasets. Actual hardware requirements depend on the dataset size, image resolution, and configuration.

## 2. Data Preparation

MechST supports spatial transcriptomics data from platforms including Xenium, CosMx, MERSCOPE, and Stereo-seq. It may also be applied to other technologies, such as MERFISH, provided that the input data and configuration are prepared appropriately.

### Configuration

Example YAML configuration files are provided in `mechst/example_params/`. To obtain example configurations:

```python
from mechst import MechstModel

MechstModel.get_example_config("xenium")
MechstModel.get_example_config("cosmx")
MechstModel.get_example_config("merscope")
MechstModel.get_example_config("stereoseq")
```

These commands copy the corresponding configuration files into the current working directory.

### Input Data

For Xenium data, the input files typically include transcript coordinates and DAPI morphology images. A sample dataset is available from the [10x Genomics Xenium Human Breast Cancer dataset](https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast).

Please update the paths under the `files` section of the corresponding YAML configuration file, particularly the transcript file (for example, `transcripts.csv.gz`) and the morphology image (for example, `morphology_mip.ome.tif`).

MechST also uses single-cell reference expression data and positive/negative marker genes. Example reference and marker files are provided with the project and can serve as templates for preparing datasets from other tissues.

A small example dataset can be retrieved using:

```python
from mechst import MechstModel

MechstModel.get_example_data()
```

## 3. Usage

### Run the complete pipeline

After preparing the configuration file, run the complete pipeline:

```python
from mechst import MechstModel

model = MechstModel("xenium_example_config.yaml")
model.run_pipeline()
```

The pipeline includes data preprocessing, model training, cell prediction, and cell–gene matrix generation.

### Run individual stages

The pipeline can also be executed in separate stages:

```python
from mechst import MechstModel

model = MechstModel("xenium_example_config.yaml")

model.preprocess()
model.train()
model.predict()
```

For more detailed control over preprocessing, individual functions can be called separately:

```python
from mechst import MechstModel

model = MechstModel("xenium_example_config.yaml")

# model.stitch_nuclei()  # For nuclei images separated into FOVs, e.g., CosMx
model.segment_nuclei()
model.generate_expression_maps()
model.generate_patches()
model.make_cell_gene_mat(is_cell=False)
model.preannotate()
model.train()
model.predict()
```

To select a specific GPU, for example GPU 3:

```bash
CUDA_VISIBLE_DEVICES=3 python example_small.py
```

Please adjust the `cpus` parameter in the YAML configuration according to your hardware resources. Using too many CPUs may increase memory consumption or interfere with other processes.

## 4. Outputs

The main outputs include:

- **Cell segmentation masks:** TIFF images in which pixel values represent cell IDs. The connected segmentation output typically ends with `_connected.tif`.
- **Cell–gene expression matrix:** A CSV file, typically named `expr_mat.csv`, containing gene expression counts assigned to segmented cells.

Output locations depend on the YAML configuration and the selected run.

For downstream analysis, the segmentation masks and expression matrices can be used for cell-type characterization, spatial expression analysis, and cell–cell interaction studies.

### Xenium Ranger and Xenium Explorer

Segmentation masks can be used with Xenium Ranger and visualized in Xenium Explorer. Before importing a segmentation mask, ensure that its dimensions match the corresponding DAPI morphology image. When resizing label masks, use nearest-neighbor interpolation to preserve integer cell IDs.

## 5. Acknowledgment and Citation

MechST is built upon and substantially incorporates code from **BIDCell: Biologically-informed self-supervised learning for segmentation of subcellular spatial transcriptomics data**. We sincerely thank the BIDCell authors for their valuable work and for making their implementation publicly available.

If you use MechST or components derived from BIDCell in your research, please acknowledge the original work and cite the following paper:

Fu, X., Lin, Y., Lin, D., Mechtersheimer, D., Wang, C., Ameen, F., Ghazanfar, S., Patrick, E., Kim, J., & Yang, J. Y. H. *BIDCell: Biologically-informed self-supervised learning for segmentation of subcellular spatial transcriptomics data.* Nature Communications, 15, 509 (2024).

[https://doi.org/10.1038/s41467-023-44560-w](https://doi.org/10.1038/s41467-023-44560-w)

```bibtex
@article{Fu2024BIDCell,
  author  = {Fu, X. and Lin, Y. and Lin, D. and Mechtersheimer, D. and Wang, C. and Ameen, F. and Ghazanfar, S. and Patrick, E. and Kim, J. and Yang, J. Y. H.},
  title   = {BIDCell: Biologically-informed self-supervised learning for segmentation of subcellular spatial transcriptomics data},
  journal = {Nature Communications},
  volume  = {15},
  pages   = {509},
  year    = {2024},
  doi     = {10.1038/s41467-023-44560-w}
}
```

Please retain the applicable copyright notices and license terms from the original BIDCell project when redistributing or modifying its code.

## 6. Contact

For questions about the original BIDCell implementation, please refer to the [BIDCell paper](https://doi.org/10.1038/s41467-023-44560-w) and its original repository. For MechST-specific questions, please use the Issues section of this repository.
