#Input Files
training_set_path="data/TrainingDataset/Training_Dataset.csv"
testing_set_path="data/TestingDataset/Testing_Dataset.csv"

#Output Files
output_dir_path="result_test_amplify"

#Number of Epochs
n_epochs=1

#Add Slurm command before the command if you want to run on the SLURM cluster (e.g.,srun --partition gpu --gres gpu:1 -c 20 --time 1:00:00)
python src/train_amplify_regression.py  -train $training_set_path -test $testing_set_path -out_dir $output_dir_path -epochs $n_epochs


