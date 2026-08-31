**# MRI Reconstruction, Segmentation and XAI Reliability**

An evaluation pipeline for assessing the reliability of an end-to-end MRI reconstruction, cardiac segmentation, and explainable AI (XAI) workflow.

**## Pipeline Overview**

\`\`\`text

MRI Ground Truth

       |

       v

K-space Undersampling

       |

       v

Zero-Filled Reconstruction

       |

       v

Reconstruction Network

       |

       v

Data Consistency

       |

       v

Reconstructed MRI

       |

       v

Segmentation Network

       |

       v

Predicted Cardiac Structures

       |

       +----------------------+

       \|                      |

       v                      v

 Segmentation             Grad-CAM

    Dice                     |

                             v

                    XAI Spatial Metrics

                             |

                             v

                    XAI Faithfulness

                             |

                             v

                    XAI Reliability

       \|                      |

       +----------+-----------+

                  v

          Full Pipeline

           Reliability

\`\`\`

**## Main Evaluation Components**

**### 1. MRI Reconstruction**

The reconstruction stage evaluates recovery of MRI images from undersampled k-space data.

Metrics:

\- L1 error

\- PSNR

\- L1 improvement over zero-filled reconstruction

\- PSNR improvement over zero-filled reconstruction

Current validation configuration:

\- Acceleration factor: \`2\`

\- Center fraction: \`0.08\`

\- Sampling seed: \`42\`

\> Note: the training sampling configuration remains at acceleration \`4\`. The current validation configuration is intentionally \`2\` as specified in \`configs/config.yaml\`.

**### 2. Cardiac Segmentation**

The reconstructed image is passed to the trained segmentation model.

The current setup uses four classes:

\`\`\`text

0 = Background

1 = Foreground class 1

2 = Foreground class 2

3 = Foreground class 3

\`\`\`

Foreground classes: \`[1, 2, 3]\`

The mean foreground Dice score is used as the segmentation reliability component.

**### 3. Explainable AI**

Grad-CAM evaluates whether the segmentation model's explanations correspond to the target cardiac structure.

Current target class: \`3\`

The top \`80th percentile\` of Grad-CAM activations is treated as the important explanation region.

**#### XAI Spatial Metrics**

- CAM Precision
- CAM Coverage / Recall
- CAM IoU

The three metrics are reported separately. For the composite XAI spatial
reliability, CAM Coverage / Recall is used because it directly measures
the proportion of the ground-truth target region covered by the important
Grad-CAM region.

```text
XAI Spatial Reliability = CAM Coverage / Recall
```

**#### XAI Faithfulness**

Faithfulness is evaluated by removing the most important Grad-CAM regions and measuring the resulting change in model behaviour.

Metrics:

\- Confidence Drop

\- Dice Drop

\`\`\`text

XAI Faithfulness =

(Confidence Drop + Dice Drop) / 2

\`\`\`

\`\`\`text

Overall XAI Reliability =

(XAI Spatial Reliability + XAI Faithfulness) / 2

\`\`\`

**## Full Pipeline Reliability**

The three major components contribute equally to the final pipeline score:

```text
Reconstruction : 33.33%
Segmentation   : 33.33%
XAI            : 33.33%
```

The final pipeline reliability is calculated using an equal-weight
geometric mean:

```text
Full Pipeline Reliability =

(Reconstruction Reliability
 x Segmentation Reliability
 x Overall XAI Reliability)^(1/3)
```

The geometric mean prevents a high score in one component from fully
compensating for substantially lower performance in another component.

The final value is reported both as a score in `[0, 1]` and as a percentage.


Note: AI used for making the code reproducable from the notebook, and for plotting plots.

**## Repository Structure**

\`\`\`text

mri-reconstruction-segmentation-xai/

|

+-- checkpoints/

\|   +-- recon\_model.pth

\|   +-- seg\_model.pth

|

+-- configs/

\|   +-- config.yaml

|

+-- data/

\|   +-- README.md

|

+-- outputs/

\|   +-- figures/

\|   +-- metrics/

\|   +-- xai/

|

+-- scripts/

\|   +-- evaluate.py

\|   +-- evaluate\_all.py

\|   +-- visualize.py

\|   +-- xai\_evaluate.py

|

+-- src/

\|   +-- config.py

\|   +-- data/

\|   |   +-- dataset.py

\|   |   +-- sampling.py

\|   +-- evaluation/

\|   |   +-- reconstruction\_metrics.py

\|   |   +-- segmentation\_metrics.py

\|   |   +-- reliability.py

\|   +-- models/

\|   |   +-- reconstruction.py

\|   |   +-- segmentation.py

\|   |   +-- loaders.py

\|   +-- reconstruction/

\|   |   +-- data\_consistency.py

\|   +-- xai/

\|       +-- gradcam.py

\|       +-- faithfulness.py

|

+-- .gitignore

+-- README.md

+-- requirements.txt

\`\`\`

**# Installation**

**## 1. Clone the Repository**

\`\`\`bash

git clone \<YOUR\_GITHUB\_REPOSITORY\_URL>

cd mri-reconstruction-segmentation-xai

\`\`\`

Replace \`\<YOUR\_GITHUB\_REPOSITORY\_URL>\` with this repository's GitHub URL.

**## 2. Create a Python Virtual Environment**

The current development environment uses Python \`3.10\`.

\`\`\`bash

python3.10 -m venv .venv

\`\`\`

Activate on macOS/Linux:

\`\`\`bash

source .venv/bin/activate

\`\`\`

On Windows:

\`\`\`powershell

.venv\Scripts\activate

\`\`\`

After activation, the terminal should show \`(.venv)\`.

**## 3. Install Requirements**

All Python dependencies are listed in \`requirements.txt\`.

Install them with:

\`\`\`bash

pip install -r requirements.txt

\`\`\`

The requirements include packages needed for:

\- PyTorch

\- MONAI

\- NumPy

\- NiBabel

\- scikit-image

\- scikit-learn

\- matplotlib

\- PyYAML

\- tqdm

\- Hugging Face dataset access

\- Grad-CAM

**### Verify the Environment**

\`\`\`bash

python3 -c "import torch; print(torch.\_\_version\_\_)"

\`\`\`

\`\`\`bash

python3 -c "import monai; print(monai.\_\_version\_\_)"

\`\`\`

\`\`\`bash

python3 -c "import pytorch\_grad\_cam; print('Grad-CAM available')"

\`\`\`

The project should be run from the repository root with the virtual environment activated.

**# Dataset**

The project uses the ACDC (Automated Cardiac Diagnosis Challenge) dataset.

Expected local structure:

\`\`\`text

data/

+-- acdc/

    +-- train/

    \|   +-- patient001/

    \|   +-- patient002/

    \|   +-- ...

    |

    +-- test/

    \|   +-- patient101/

    \|   +-- ...

    |

    +-- train.csv

    +-- test.csv

\`\`\`

The evaluation code expects the dataset at:

\`\`\`text

data/acdc

\`\`\`

This path can be changed in:

\`\`\`text

configs/config.yaml

\`\`\`

The ACDC dataset is **\*\*not included in this repository\*\***.

**# Model Checkpoints**

The evaluation pipeline uses pre-trained model checkpoints and does not train the models during evaluation.

Expected checkpoints:

\`\`\`text

checkpoints/

+-- recon\_model.pth

+-- seg\_model.pth

\`\`\`

The reconstruction checkpoint is loaded into \`ResidualReconNet\`.

The segmentation checkpoint is loaded into \`SegmentationModel\`.

Checkpoint paths are configured in:

\`\`\`yaml

checkpoints:

  reconstruction: "./checkpoints/recon\_model.pth"

  segmentation: "./checkpoints/seg\_model.pth"

\`\`\`

Training is not required to run the evaluation pipeline, provided the required trained checkpoints are available locally.

\> Model checkpoint files are excluded from the Git repository through \`.gitignore\`. Obtain the corresponding trained checkpoints separately before running evaluation.

**# Configuration**

Major evaluation settings are controlled through:

\`\`\`text

configs/config.yaml

\`\`\`

Current configuration:

\`\`\`yaml

dataset:

  path: "./data/acdc"

  train\_fraction: 0.8

  split\_seed: 42

dataloader:

  batch\_size: 8

  num\_workers: 2

sampling:

  train:

    acceleration: 4

    center\_fraction: 0.08

  validation:

    acceleration: 2

    center\_fraction: 0.08

    seed: 42

reconstruction:

  data\_range: 1.0

segmentation:

  num\_classes: 4

  foreground\_classes: [1, 2, 3]

xai:

  target\_class: 3

  cam\_percentile: 80

reliability:

  reconstruction\_weight: 0.30

  segmentation\_weight: 0.40

  xai\_weight: 0.30

\`\`\`

The patient split is performed at the patient level so slices from the same patient cannot appear in both training and validation sets.

The validation sampling mask is deterministic because it uses a fixed seed.

**# Running the Evaluation**

**## Reconstruction + Segmentation**

\`\`\`bash

python3 -m scripts.evaluate

\`\`\`

Reports:

\- Zero-filled L1

\- Final reconstruction L1

\- Zero-filled PSNR

\- Final reconstruction PSNR

\- L1 improvement

\- PSNR improvement

\- Mean segmentation Dice

The script also returns the calculated metrics programmatically for the full evaluation pipeline.

**## XAI Evaluation**

\`\`\`bash

python3 -m scripts.xai\_evaluate

\`\`\`

Evaluates:

**### Spatial XAI**

\- CAM Precision

\- CAM Coverage / Recall

\- CAM IoU

**### Faithfulness**

\- Confidence Drop

\- Dice Drop

The XAI evaluation uses validation slices for which the target structure is present and a corresponding prediction is available.

**## Full Evaluation**

\`\`\`bash

python3 -m scripts.evaluate\_all

\`\`\`

This executes:

\`\`\`text

Reconstruction

      |

      v

Segmentation

      |

      v

XAI Spatial Evaluation

      |

      v

XAI Faithfulness

      |

      v

Reliability Calculation

      |

      v

Final Pipeline Reliability

\`\`\`

The final report contains all component metrics and the full pipeline reliability score.

**# Current Validation Setup**

\`\`\`text

Dataset:

    ACDC

Patient split:

    80% training

    20% validation

Split seed:

    42

Validation patients:

    20

Validation slices:

    173

Validation slices with target LV:

    170

\`\`\`

The models automatically use CUDA when available and otherwise fall back to CPU:

\`\`\`python

torch.device(

    "cuda" if torch.cuda.is\_available() else "cpu"

)

\`\`\`

GPU training is not required for evaluation.

**# Current Evaluation Result**

The current reported evaluation uses the following reliability formulation:

```text
Reconstruction Reliability : final reconstruction SSIM

Segmentation Reliability   : mean foreground Dice

XAI Spatial Reliability    : CAM Coverage / Recall

XAI Faithfulness           : mean(Confidence Drop, Dice Drop)

Overall XAI Reliability    : mean(Spatial Reliability, Faithfulness)

Full Pipeline Reliability  : geometric mean of
                              Reconstruction, Segmentation, and XAI
```

The final value is reported as both a score in `[0, 1]` and a percentage.

**# Reproducibility**

The following settings are explicitly controlled:

\- Patient split seed: \`42\`

\- Fixed validation sampling seed: \`42\`

\- Fixed validation k-space mask

\- Dataset path in \`configs/config.yaml\`

\- Model checkpoint paths in \`configs/config.yaml\`

\- Reliability weights in \`configs/config.yaml\`

For reproducibility, use the same:

1\. Dataset version

2\. Model checkpoints

3\. Configuration

4\. Python/dependency environment

**# Outputs**

Generated evaluation artifacts can be stored under:

\`\`\`text

outputs/

+-- figures/

+-- metrics/

+-- xai/

\`\`\`

The \`outputs/\` directory is excluded from Git by default because it contains generated evaluation artifacts.

**# Development Notes**

This repository is primarily an **\*\*evaluation pipeline\*\***, rather than a model-training repository.

The central objective is to evaluate the reliability of an already-trained:

\`\`\`text

MRI Reconstruction

        |

        v

Cardiac Segmentation

        |

        v

Explainable AI

\`\`\`

workflow.

Reliability calculations are implemented in:

\`\`\`text

src/evaluation/reliability.py

\`\`\`

The complete evaluation entry point is:

\`\`\`text

scripts/evaluate\_all.py

\`\`\`

**# License**

Add the appropriate license for this project before public release.

The ACDC dataset is subject to its own terms and conditions. The dataset is not redistributed with this repository.