# ARCADIAMP: Generative AI Workflow for Screening Highly Active Antimicrobial Peptides (AMPs)

![Figure 1. Overview of ARCADIAMP](https://github.com/IBPA/ARCADIAMP/blob/main/images/Main1.png)

Welcome to ARCADIAMP! This repository provides all the code, notebooks, and trained models needed to:

1. **Generate** novel antimicrobial peptide (AMP) candidates with a discrete denoising diffusion probabilistic model (D3PM).
2. **Predict** AMP activity with coarse-grained and fine-grained ESM-2 classifier ensembles for screening AMPs and strong AMPs, respectively.
3. **Filter** the generated AMP candidates with low sequence novelty (by comparing to the well-known AMPs).

The workflow is fully notebook-driven and runs in **JupyterLab**. While CPU-only execution is supported, a **GPU is strongly recommended** for optimal training and inference speed.

---

## ✨ Features

- **Self-Learning EvoDiff-D3PM AMP Generator** – Iteratively retrain models using selected generated sequences with low predicted MIC values.
- **Two-Stage ESM-2 Classifiers** – Combine coarse-grained and fine-grained activity classifiers that screens AMPs first, then screens strong AMPs (low MIC threshold, e.g., 8 μg/ml).
- **Sequence Novelty Filter** – Align generated candidates to well-known AMPs and filter for high novelty.
- **Ensemble Averaging** – Stable activity predictions via averaging across five 5-fold CV models.

---

## 🛠 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/IBPA/ARCADIAMP.git
cd ARCADIAMP
```

### 2. Set Up the Conda Environment & Install Requirements

```bash
conda create -n arcadiamp python=3.11.9
conda activate arcadiamp
pip install -r requirements.txt
```

---

## 🗂 Project Structure 

```text
arcadiamp-new/
├── README.md              
├── FullPipeline.ipynb     # Main notebook: Full pipeline workflow
|
├── ReferenceAMP.csv       # Reference AMPs for novelty evaluation
│   
├── GenerativeModel/ 
│   ├── data/ 
│   │    └── ampdata_second_phase/          # Data for training the model                 
│   │        ├── DatasetPreparation/        # The directory for preparing a new training dataset
│   │        │
│   │        │ (Four files for training the generative model)
│   │        │
│   │        ├── consensus.fasta            # AMP sequences for training the generative model 
│   │        ├── sample_weights.json        # The sample weights of the AMP sequences
│   │        ├── lengths_and_offsets.npz    # The indices for processing the AMP sequence (fasta) file.
│   │        └── splits.json                # The file that records the indices of the samples for training/validation/testing
│   │
│   ├── notebooks/                          
│   │   ├── Train_GenerativeModel.ipynb     # The notebook for training the model
│   │   └── GenerateCandidates.ipynb        # The notebook for generating AMP candidates
│   │
│   └── models/          # The default path for storing the trained models                     
│        └── trained_generative_model.tar   # The trained generative model
│   
├── InitialScreeningPipeline/               # (Archived) Components in the Initial Screening Pipeline
│   └── README.md
│
└── AMPClassifier/                          # Classifier training & inference
    ├── notebooks/
    │   ├── Train_Coarse_Grained.ipynb      # The notebook for training the coarse-grained classifier
    │   ├── Train_Fine_Grained.ipynb        # The notebook for training the fine-grained classifier
    │   ├── Predict_Coarse_Grained.ipynb    # The notebook for making prediction using the coarse-grained classifier
    │   └── Predict_Fine_Grained.ipynb      # The notebook for making prediction using the fine-grained classifier
    │
    └── models/                             # Trained AMP Classifiers
         │
         ├── 90K_WEIGHTED_CLASS_AND_INSTANCES/  # The Trained (Sample-Weighted) Coarse-Grained Classifier
         │   ├── fold_1.pth
         │   ├── fold_2.pth
         │   ├── fold_3.pth
         │   ├── fold_4.pth
         │   └── fold_5.pth
         │   
         ├── 90K_WEIGHTED_CLASS/  # The Trained (Non-Sample-Weighted) Coarse-Grained Classifier
         └── FINE_GRAINED_8/      # The Trained Fine-Grained Classifier    

```      

---

## ⚡ Training & Generation Workflows

### A. Full Pipeline Execution

Run all cells in **`FullPipeline.ipynb`** to generate AMP candidates.

**Key arguments:**
- `N_FINAL_PEPTIDES`: Number of AMP candidates to generate.
- `SIM_THRESHOLD`: (Default: 0.45, between 0 to 1) Similarity threshold for novelty (lower = stricter).
- `IDENTITY_THRESHOLD`: (Default: 0.65, between 0 to 1) Identity threshold for novelty (lower = stricter).
- `COARSE_THRESHOLD`: (Default: 0.99998) Coarse-grained classifier probability cutoff.
- `FINE_AMP_PROB`: (Default: 0.8) Fine-grained classifier probability cutoff.
- `MIN_LENGTH`/`MAX_LENGTH`: Candidate length range.
- File/directories for models, references, and output.
  - `TRAINED_GENERATIVE_MODEL_PATH`: The file path of the trained generative model (e.g., `GenerativeModel/models/trained_generative_model.tar`).
  - `COARSE_GRAINED_MODEL_DIR`: The **directory** path of the trained coarse-grained AMP classifier (e.g., `AMPClassifier/models/90K_WEIGHTED_CLASS_AND_INSTANCES/`).
  - `FINE_GRAINED_MODEL_DIR`: The **directory** path of the trained fine-grained AMP classifier (e.g., `AMPClassifier/models/FINE_GRAINED_8/`).
  - `OUTPUT_FILE`: The path of the output file (e.g., `results/final_novel_peptides.csv`).


**Note:** The pipeline generates candidates until enough meet criteria. Loosen thresholds if too few candidates are found.

### B. Module-by-Module Execution

#### 1. Generative Model (D3PM) – Training
Use **`GenerativeModel/notebooks/Train_GenerativeModel.ipynb`**. Specify:

 - `TRAINING_DATA_DIR`: The directory path of the training data, it should contains these four files in the directory (e.g.`../data/ampdata_second_phase/`):
	 - `consensus.fasta` (The AMP sequences for training)
	 - `sample_weights.json` (The sample weights of the AMP sequences)
	 - `lengths_and_offsets.npz` (The index file for processing the fasta file)
	 - `splits.json` (The file that records the indices of the training/validation/testing samples)
	 - **Note:** You can prepare the training dataset based on the AMP sequences and the tables (in csv format) of their MIC/toxicity values. Please refer the notebook `GenerativeModel/data/ampdata_second_phase/DatasetPreparation/create_peptide_dataset_complete_with_toxicity.ipynb` for the further details for preparing the training dataset.
 - `OUTPUT_FILE`: The path for storing the trained generative model (e.g., `../models/model_epoch5.tar`)

**Optional Arguments:**
 - `LAMBDA_LOSS_CROSS_ENTROPY` (Default: 0.0002) (Contribution of cross entropy loss)
 - `LAMBDA_LOSS_CROSS_ENTROPY` (Default: 1) (Contribution of LVB loss)
 - `DIFFUSION_TIMESTEPS` (Default: 500) (Diffusion time steps)
 - `N_EPOCHS` (Default: 500) (The number of training epoch)

#### 2. Generative Model (D3PM) – Prediction
Use **`GenerativeModel/notebooks/GenerateCandidates.ipynb`**. Specify:

 - `MODAL_PATH`: The path for storing the trained generative model (e.g., `../models/model_epoch5.tar`)
 - `OUTPUT_AMP_CANDIDATE_FILE`: The path for storing the output AMP candidates (e.g., `../results/AMP_Candidates.csv`)

**Arguments:**
 - `N_CANDIDATES`: The number of the AMP candidates to be generated.
 - `LENGTH_CANDIDATE`: The length of the AMP candidates to be generated.

#### 3. Coarse-Grained AMP Classifier – Training
Use **`AMPClassifier/notebooks/Train_Coarse_Grained.ipynb`**. Specify:

 - `NON_AMP_FILE`: The fasta files of the non-AMP sequences (e.g., `../data/negative_AMP_90K.fa`)
 - `AMP_FILE`: The fasta files of the AMP sequences (e.g., `../data/positive_AMP_ecoli.fa`)
 - `TRAIN_MIC_VALUES_FILE`: The MICs of the AMP and non-AMP sequences. (e.g., `../data/main_ecoli_plus_90K.csv`)
	 - You can assign a huge value for the non-AMP sequences 
 - `OUT_DIR`: The directory for storing the trained coarse-grained model (e.g.,`'../trained_coarse_grained_predictors/`)
 
**Optional Arguments:**
 - `NON_AMP_CLASS_WEIGHT` (Default: 12) (The sample weights of the non-AMPs)
 - `USE_INSTANCE_WEIGHTING` (Default: True) (Apply sample weighting during the training process)
 - `BATCH_SIZE` (Default: 64) (The batch size)
 - `NUM_EPOCHS` (Default: 100) (The number of training epoch)

#### 4. Coarse-Grained AMP Classifier – Prediction
Use **`AMPClassifier/notebooks/Predict_Coarse_Grained.ipynb`**. Specify:

 - `COARSE_MODEL_DIRECTORY`: The directory of the coarse-grained model (e.g.,`'../trained_coarse_grained_predictors'`)
 - `TEST_FILE`: The input csv file of the sequences for prediction (e.g., `../data/Testset.csv`)
 - `OUTPUT_FILE`: The output csv file of prediction results (e.g., `../prediction_results/Coarse_Prediction_Results.csv`)

#### 5. Fine-Grained AMP Classifier – Training
Use **`AMPClassifier/notebooks/Train_Fine_Grained.ipynb`**. Specify:

 - `TRAIN_MIC_VALUES_FILE`: The MICs of the AMP sequences. (e.g., `../data/main_ecoli.csv`)
	 - This is the fine-grained model so non-AMP should **NOT** be in the training set. 
 - `OUT_DIR`: The directory for storing the trained fine-grained model (e.g.,`'../trained_fine_grained_predictors/`)
 
**Optional Arguments:**
 -`THRESHOLD` (Default: 8) (The MIC threshold for determining the positive and negative samples)
 - `USE_INSTANCE_WEIGHTING` (Default: True) (Apply sample weighting during the training process)
 - `BATCH_SIZE` (Default: 64) (The batch size)
 - `NUM_EPOCHS` (Default: 100) (The number of training epoch)

#### 6. Fine-Grained AMP Classifier – Prediction
Use **`AMPClassifier/notebooks/Predict_Fine_Grained.ipynb`**. Specify model directory, input CSV, output CSV.

 - `FINE_MODEL_DIRECTORY`: The directory of the coarse-grained model (e.g.,`'../trained_fine_grained_predictors/'`)
 - `TEST_FILE`: The input csv file of the sequences for prediction (e.g., `../data/Testset.csv`)
 - `OUTPUT_FILE`: The output csv file of prediction results (e.g., `../prediction_results/Fine_Prediction_Results.csv`)
 
---

## ⚙️ Configuration Tips

- **CPU-only:** set all `device = 'cpu'`. Training will be slow; inference on a small batch is still feasible.
- **GPU memory:** reduce `batch_size` if you hit OOM errors, or enable mixed precision (`torch.cuda.amp`).
- **Threshold tuning:** examine ROC/PR curves from the test notebooks to pick operating points that balance precision vs. recall.

---

## Authors
 - **Konstantinos Markakis**  @https://github.com/cmarkak
 - **ChengEn Tan**  @https://github.com/bigghost2054

---

## 📫 Contact

Open an [issue](https://github.com/IBPA/ARCADIAMP/issues) or email us at [tagkopouloslab@ucdavis.edu](mailto:tagkopouloslab@ucdavis.edu).

---

## Reference
Main components and inspirations for ARCADIAMP: 

- **[D3PM generative model](https://arxiv.org/abs/2107.03006)**
- **[EvoDiff-D3PM generative model for generating peptide sequences](https://www.biorxiv.org/content/10.1101/2023.09.11.556673v2.full)** [(Github Repository)](https://github.com/microsoft/evodiff)
- **[ESM-2 Model for predicting AMP activity](https://www.science.org/doi/10.1126/science.ade2574)** [(Github Repository)](https://github.com/facebookresearch/esm)

The paper of this pipeline will be available later once it is published.
---

## 🪪 License

Licensed under the [Apache 2.0 License](https://github.com/IBPA/ARCADIAMP/blob/main/LICENSE).

---

**Happy peptide designing!** 🧬✨
> Written with [StackEdit](https://stackedit.io/).
