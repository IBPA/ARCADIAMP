
(The source code are based on the MIC predictors by [Huang et al. (2023)](https://doi.org/10.1038/s41551-022-00991-2))
# The MIC Predictor by Huang et al.
This model is a part of the ensemble MIC predictor (by [Huang et al. (2023)](https://doi.org/10.1038/s41551-022-00991-2)). Only the LSTM part is kept for predicting the MIC of the AMPs.
![Figure 1. The overview of the MIC Predictor Structure by Huang et al.](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/Huang_et_al/Huang.png)

## 1. Directories
The dataset and the source code file are stored in the `data` and `src` directories, respectively, and the main training and testing scripts are stored in the root folder.

### `data` Directory
The data directory contains four subdirectories. Currently, each subdirectory contains only one file:
 - `TrainingDataset`: 
	 - `Training_Dataset.csv`: The training data that contains 8,496 AMPs and 93,408 Non-AMPs.
 - `TestingDataset`:
	 - `Testing_Dataset.csv`: The testing data that contains 195 AMPs and 19,143 Non-AMPs.
 - `TrainedModels`:
	 - `Trained_Model.pth`: The model trained with the training dataset.
 - `ScreeningDataset`:
	 - `1st_stage.csv`: The AMP candidates (112,995) from the generative model.
	
#### Data Format
The datasets are stored in CSV format and contain three necessary columns (case-sensitive):
 - sequence
	 - The amino acid sequence
 - MIC
	 - The MIC (minimum inhibitory concentration) of the sequence (in μg/ml)
	 - Can be arbitrary values for the test dataset.
 - type
	 - It is deprecated in this version (can put arbitrary values, but cannot be dropped)
	 
### `src` Directory
The data contains all the necessary source codes for training and testing the model. All files are modified are based on the MIC predictors by [Huang et al. (2023)](https://doi.org/10.1038/s41551-022-00991-2).

## 2. Getting Started
The Python package must be installed before training the model and predicting the MICs using this model.

### 2a. Python Package Installation:
Go to the root directory of this model, and then install the required packages.
```python
pip install -r requirements.txt
```
The [Conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html) is suggested so that you can set up an environment specifically for this model.
```python
conda create --name test_huang python=3.8
conda activate test_huang
pip install -r requirements.txt
```
### 2b. Training:
To train the model, execute the training shell script `train_script.sh`:
```python
bash train_script.sh
```
The shell script will train the model using the training dataset `Training_Dataset.csv`, and generate four files stored in the `result` folder (you can also change the path as you want):

 - Train_Results.csv
	 - The training results contain the sequence, the ground truth of the **Log10 MIC**, and the predicted **Log10 MIC** values.
 - Test_Results.csv
	 - The testing results contain the sequence, the ground truth of the **Log10 MIC** (*if available*), and the predicted **Log10 MIC** values.
 - Trained_model.pth
	 - The trained model which can be used for testing and MIC prediction.
 - Performance.csv
	 - The MSE of the training and testing error for each epoch.

### 2c. Predict MICs for Testing and Screening:
To predict MICs based on the trained model, execute the MIC prediction shell script `predict_script.sh`:
```python
bash predict_script.sh
```
The shell script will fetch the trained model (`data/TrainedModels/Trained_Model.pth` by default) and predict the MICs of the test dataset (`data/TestingDataset/Testing_Dataset.csv` by default), and then store to the output file ( `result/Predict_Results.csv`  by default)

## 3. Authors
(The source code are based on the MIC predictors by [Huang et al. (2023)](https://doi.org/10.1038/s41551-022-00991-2))

 - **ChengEn Tan** (for modifying the code to the part of the ensemble model) @https://github.com/bigghost2054

## 4. Contact

For any questions, please contact us at  [tagkopouloslab@ucdavis.edu](mailto:tagkopouloslab@ucdavis.edu).

## 5. Citation

 - Huang, J. _et al._ Identification of potent antimicrobial peptides via a machine-learning pipeline that mines the entire space of peptide sequences. _Nat. Biomed. Eng_ **7**, 797–810 (2023).

## 6. License

The entire project is licensed under the Apache 2.0 License. Please see the  [LICENSE](https://github.com/IBPA/ARCDIAMP/blob/main/LICENSE)  file for details.

> Written with [StackEdit](https://stackedit.io/).