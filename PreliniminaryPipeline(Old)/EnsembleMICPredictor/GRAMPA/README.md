(The source code are based on the MIC predictors by the model of the [GRAMPA](https://www.biorxiv.org/content/10.1101/692681v1.full) repository)
# The MIC Predictor by GRAMPA.
This model is a part of the ensemble MIC predictor (by the model of the [GRAMPA](https://www.biorxiv.org/content/10.1101/692681v1.full) repository).  
![Figure 1. The overview of the MIC Predictor Structure by GRAMPA.](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/GRAMPA/GRAMPA.png)

## 1. Directories
The dataset and the source code file are stored in the `data` and `src` directories, respectively, and the main training and testing scripts are stored in the root folder.

There is a directory `result_trained_model` for storing the trained model.

### `data` Directory
The data directory contains four subdirectories. Currently, each subdirectory contains only one file:
 - `TrainingDataset`: 
	 - `Training_Dataset.csv`: The training data that contains 8,496 AMPs and 93,408 Non-AMPs.
 - `TestingDataset`:
	 - `Testing_Dataset.csv`: The testing data that contains 195 AMPs and 19,143 Non-AMPs.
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
The data contains all the necessary source codes for training and testing the model. All files are modified are based on the MIC predictors by the model of the [GRAMPA](https://www.biorxiv.org/content/10.1101/692681v1.full) repository.

### `result_trained_model` Directory
This directory contains the trained model so that you can predict the MICs without training. You can uncomment the line in `predict_script.sh` for using this trained model:

```
#Input Files
model_dir_path="result_test_GRAMPA"
#Use the trained model instead (NOTE: the output file will also be stored into the directory of the trained model)
#model_dir_path="result_trained_model"
```

## 2. Getting Started
The Python package must be installed before training the model and predicting the MICs using this model.

### 2a. Python Package Installation:
Go to the root directory of this model, and then install the required packages.
```python
#Python 3.9
pip install -r requirements.txt
```
The [Conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html) is suggested so that you can set up an environment specifically for this model.
```python
conda create --name GRAMPA_test python=3.9
conda activate GRAMPA_test
pip install -r requirements.txt
```
**Note:** You may need to set the correct `LD_LIBRARY_PATH` variable for utilizing the GPU:

    #An example for setting the correct path for utilizing the GPU
    export LD_LIBRARY_PATH=~/anaconda3/envs/GRAMPA_Test/lib/python3.9/site-packages/nvidia/cuda_runtime/lib:~/anaconda3/envs/GRAMPA_Test/lib/python3.9/site-packages/nvidia/cudnn/lib:~/anaconda3/envs/GRAMPA_Test/lib/python3.9/site-packages/nvidia/cublas/lib

### 2b. Training:
To train the model, execute the training shell script `train_script.sh`:
```python
bash train_script.sh
```
The shell script will train the model using the training dataset `Training_Dataset.csv`, and generate four files stored in the `result_test_GRAMPA` folder (you can also change the path in the script as you want):

 - train_results.csv
	 - The training results contain the sequence, the ground truth of the **Log10 MIC**, and the predicted **Log10 MIC** values.
 - test_results.csv
	 - The testing results contain the sequence, the ground truth of the **Log10 MIC** (*if available*), and the predicted **Log10 MIC** values.
 - Model.h5
	 - The trained model which can be used for testing and MIC prediction.
 - loss_record.csv
	 - The MSE of the training and testing error for each epoch.

### 2c. Predict MICs for Testing and Screening:
To predict MICs based on the trained model, execute the MIC prediction shell script `predict_script.sh`:
```python
bash predict_script.sh
```
The shell script will fetch the trained model (`data/result_trained_model/Model.h5` by default) and predict the MICs of the test dataset (`data/TestingDataset/Testing_Dataset.csv` by default), and then store to the output file ( `result_test_GRAMPA/Predict_Results.csv`  by default)

## 3. Authors
(The source code are based on the MIC predictors by the model of the [GRAMPA](https://www.biorxiv.org/content/10.1101/692681v1.full) repository)

 - **ChengEn Tan** (for modifying the code to the part of the ensemble model) @https://github.com/bigghost2054

## 4. Contact

For any questions, please contact us at  [tagkopouloslab@ucdavis.edu](mailto:tagkopouloslab@ucdavis.edu).

## 5. Citation

 -  Witten, J. & Witten, Z. Deep learning regression model for antimicrobial peptide design. 692681 Preprint at https://doi.org/10.1101/692681 (2019).

## 6. License

The entire project is licensed under the Apache 2.0 License. Please see the  [LICENSE](https://github.com/IBPA/ARCADIAMP/blob/main/LICENSE)  file for details.

> Written with [StackEdit](https://stackedit.io/).