#Input Files
model_dir_path="result_test_APIN"
#Use the trained model instead (NOTE: the output file will also be stored into the directory of the trained model)
#model_dir_path="result_trained_model"
testing_set_path="data/TestingDataset/Testing_Dataset.csv"


#Output Files
output_file="Predict_Results.csv"

#Add Slurm command before the command if you want to run on the SLURM cluster (e.g.,srun --partition gpu --gres gpu:1 -c 20 --time 1:00:00)
python src/proposed_model_regression_prediction.py -predict_file $testing_set_path -model_dir $model_dir_path -predict_output_file $output_file   
