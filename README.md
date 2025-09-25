# ARCADIAMP: A Generative AI flow for screening highly active antimicrobial peptides (AMPs)

![Figure 1. The overview of the AMP screening pipeline.](https://github.com/IBPA/ARCADIAMP/blob/main/images/Main1.png)

This repository contains **all** the code, notebooks, and trained models required to:

1. **Generate** novel antimicrobial peptide (AMP) candidates with a discrete denoising diffusion probabilistic model (D3PM).
2. **Filter** them for novelty based on the defined similarity and identity.
3. **Predict** AMP activity with coarse and fine-grained ESM-2 classifier ensembles.

The entire workflow is notebook-driven and runs in **JupyterLab**. CPU-only execution is possible, but a **GPU is strongly recommended** for training and inference speed.

---

## ✨ Features

- **Self-Learning EvoDiff-D3PM-based AMP generator** – A EvoDiff-D3PM-based AMP generator which can be iteratively trained by selected generated sequences with low predicted MIC.
- **Two-Stage ESM-2 classifiers** – Combining a coarse-grained classifier for screening AMPs, and a fine-grained classifier for screening strong AMPs with low MIC threshold (e.g., 8 μg/ml).
- **Sequence Novelty filter** – Evaluate the novelty by aligning the generated AMP candidates to the well-known AMPs, and filter the candidates with low novelty.
- **Ensemble Averaging Predicted Probabilities** – To achieve more stable estimates, the prediction outcome is based on the five 5-CV models by averaging their predicted probabilities.

---

## 🛠 Getting Started

### 1 · Clone the repo

```bash
git clone https://github.com/IBPA/ARCADIAMP.git
cd ARCADIAMP
```

### 2 · Create a Conda virtual environment and install require packages

```bash
conda create -n arcadiamp python=3.11.9
conda activate arcadiamp
pip install -r requirements.txt
```

---

## 🗂 Project Structure 

```text
arcadiamp-new/
├── README.md              # You are here 🚀
├── FullPipeline.ipynb     # The notebook for running the full 
Pipeline with trained generative model and AMP classifiers
|
├── ReferenceAMP.csv       # The well-known AMPs (the references used for sequence novelty evaluation)
│   
├── GenerativeModel/              # Generative diffusion model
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

Run all cells in the notebook  **`FullPipeline.ipynb`**  to generate the AMP candidates.

The following arguments should be specified:

 - `N_FINAL_PEPTIDES`: The number of the AMP candidates to be generated.
 - `SIM_THRESHOLD`:  (Default: 0.45) The similarity threshold (between 0 to 1). The lower threshold means the higher sequence novelty criterion.
 - `IDENTITY_THRESHOLD`: (Default: 0.65) The similarity threshold. (between 0 to 1). The lower threshold means the higher sequence novelty criterion.
 - `COARSE_THRESHOLD`: (Default: 0.99998) The probability threshold of the coarse-grained AMP classifier.
 - `FINE_AMP_PROB`: (Default: 0.8) The probability threshold of the fine-grained AMP classifier.
 - `MIN_LENGTH`: The minimum length of the generated AMP candidates.
 - `MAX_LENGTH`: The maximum length of the generated AMP candidates.
 - `N_FINAL_PEPTIDES`: The number of the AMP candidates to be generated.

In addition to the arguments, the following file or directory paths should be specified:

 - `TRAINED_GENERATIVE_MODEL_PATH`: The file path of the trained generative model (e.g., `GenerativeModel/models/trained_generative_model.tar`).
 - `COARSE_GRAINED_MODEL_DIR`: The **directory** path of the trained coarse-grained AMP classifier (e.g., `AMPClassifier/models/90K_WEIGHTED_CLASS_AND_INSTANCES/`).
 - `FINE_GRAINED_MODEL_DIR`: The **directory** path of the trained fine-grained AMP classifier (e.g., `AMPClassifier/models/FINE_GRAINED_8/`).
 - `OUTPUT_FILE`: The path of the output file (e.g., `results/final_novel_peptides.csv`).

**Warning**: The pipeline runs until it generates enough candidates that satisfied the criteria. Try to loose the criteria by setting higher similarity/identity threshold or lower probability thresholds of AMP classifiers if it takes too long time.

### B. Separate Module Execution
You can train the generative model and AMP classifiers and replace them in the pipeline.

#### Generative Model (D3PM) -- Training
Use the notebook **`GenerativeModel/notebooks/Train_GenerativeModel.ipynb`**  to train the generative model. You need to specify the following paths:

 - `TRAINING_DATA_DIR`: The directory path of the training data, it should contains these four files in the directory (e.g.`../data/ampdata_second_phase/`):
	 - `consensus.fasta` (The AMP sequences for training)
	 - `sample_weights.json` (The sample weights of the AMP sequences)
	 - `lengths_and_offsets.npz` (The index file for processing the fasta file)
	 - `splits.json` (The file that records the indices of the training/validation/testing samples)
	 - **Note:** You can prepare the training dataset based on the AMP sequences and the tables (in csv format) of their MIC/toxicity values. Please refer the notebook `GenerativeModel/data/ampdata_second_phase/DatasetPreparation/create_peptide_dataset_complete_with_toxicity.ipynb` for the further details for preparing the training dataset.
 - `OUTPUT_FILE`: The path for storing the trained generative model (e.g., `../models/model_epoch5.tar`)

In addition, you need to specify the following arguments:
 - `LAMBDA_LOSS_CROSS_ENTROPY` (Default: 0.0002) (Contribution of cross entropy loss)
 - `LAMBDA_LOSS_CROSS_ENTROPY` (Default: 1) (Contribution of LVB loss)
 - `DIFFUSION_TIMESTEPS` (Default: 500) (Diffusion time steps)
 - `N_EPOCHS` (Default: 500) (The number of training epoch)

#### Generative Model (D3PM) -- Prediction
Use the notebook **`GenerativeModel/notebooks/GenerateCandidates.ipynb`**  to generate the AMP candidates. You need to specify the following paths:

 - `MODAL_PATH`: The path for storing the trained generative model (e.g., `../models/model_epoch5.tar`)
 - `OUTPUT_AMP_CANDIDATE_FILE`: The path for storing the output AMP candidates (e.g., `../results/AMP_Candidates.csv`)

In addition, you need to specify the following arguments:

 - `N_CANDIDATES`: The number of the AMP candidates to be generated.
 - `LENGTH_CANDIDATE`: The length of the AMP candidates to be generated.

#### Coarse-Grained AMP Classifier -- Training
Use the notebook **`AMPClassifier/notebooks/Train_Coarse_Grained.ipynb`**  to train the coarse-grained AMP classifier. You need to specify the following paths:

 - `NON_AMP_FILE`: The fasta files of the non-AMP sequences (e.g., `../data/negative_AMP_90K.fa`)
 - `AMP_FILE`: The fasta files of the AMP sequences (e.g., `../data/positive_AMP_ecoli.fa`)
 - `TRAIN_MIC_VALUES_FILE`: The MICs of the AMP and non-AMP sequences. (e.g., `../data/main_ecoli_plus_90K.csv`)
	 - You can assign a huge value for the non-AMP sequences 
 - `OUT_DIR`: The directory for storing the trained coarse-grained model (e.g.,`'../trained_coarse_grained_predictors/`)
 
In addition, you need to specify the following arguments:
 - `NON_AMP_CLASS_WEIGHT` (Default: 12) (The sample weights of the non-AMPs)
 - `USE_INSTANCE_WEIGHTING` (Default: True) (Apply sample weighting during the training process)
 - `BATCH_SIZE` (Default: 64) (The batch size)
 - `NUM_EPOCHS` (Default: 100) (The number of training epoch)

#### Coarse-Grained AMP Classifier -- Prediction
Use the notebook **`GenerativeModel/notebooks/Predict_Coarse_Grained.ipynb`**  to make prediction based on the coarse-grained AMP classifier. You need to specify the following paths:

 - `COARSE_MODEL_DIRECTORY`: The directory of the coarse-grained model (e.g.,`'../trained_coarse_grained_predictors'`)
 - `TEST_FILE`: The input csv file of the sequences for prediction (e.g., `../data/Testset.csv`)
 - `OUTPUT_FILE`: The output csv file of prediction results (e.g., `../prediction_results/Coarse_Prediction_Results.csv`)

#### Fine-Grained AMP Classifier -- Training
Use the notebook **`AMPClassifier/notebooks/Train_Fine_Grained.ipynb`**  to train the fine-grained AMP classifier. You need to specify the following paths:

 - `TRAIN_MIC_VALUES_FILE`: The MICs of the AMP sequences. (e.g., `../data/main_ecoli.csv`)
	 - This is the fine-grained model so non-AMP should **NOT** be in the training set. 
 - `OUT_DIR`: The directory for storing the trained fine-grained model (e.g.,`'../trained_fine_grained_predictors/`)
 
In addition, you need to specify the following arguments:
 -`THRESHOLD` (Default: 8) (The MIC threshold for determining the positive and negative samples)
 - `USE_INSTANCE_WEIGHTING` (Default: True) (Apply sample weighting during the training process)
 - `BATCH_SIZE` (Default: 64) (The batch size)
 - `NUM_EPOCHS` (Default: 100) (The number of training epoch)

#### Fine-Grained AMP Classifier -- Prediction
Use the notebook **`GenerativeModel/notebooks/Predict_Fine_Grained.ipynb`**  to make prediction based on the fine-grained AMP classifier. You need to specify the following paths:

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

Open an [issue](https://github.com/IBPA/ARCADIAMP/issues) or contact us at [tagkopouloslab@ucdavis.edu](mailto:tagkopouloslab@ucdavis.edu).

---

## Reference
The original sources of the main components in ARCADIAMP are listed as follows. The paper of this pipeline will be available later once it is published:

- **[D3PM generative model](https://arxiv.org/abs/2107.03006)**
- **[EvoDiff-D3PM generative model for generating peptide sequences](https://www.biorxiv.org/content/10.1101/2023.09.11.556673v2.full)** [(Github Repository)](https://github.com/microsoft/evodiff)
- **[ESM-2 Model for predicting AMP activity](https://www.science.org/doi/10.1126/science.ade2574)** [(Github Repository)](https://github.com/facebookresearch/esm)

---

## 🪪 License

The entire project is licensed under the Apache 2.0 License. Please see the  [LICENSE](https://github.com/IBPA/ARCADIAMP/blob/main/LICENSE)  file for details.

---

**Happy peptide designing!** 🧬✨



> Written with [StackEdit](https://stackedit.io/).
