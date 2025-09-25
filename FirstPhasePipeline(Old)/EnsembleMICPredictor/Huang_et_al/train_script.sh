#Input Files
training_set_path="data/TrainingDataset/Training_Dataset.csv"
testing_set_path="data/TestingDataset/Testing_Dataset.csv"

#Output Files
trained_model_path="result/Trained_Model.pth"
train_results_path="result/Train_Results.csv"
test_results_path="result/Test_Results.csv"
performance_path="result/Performance.csv"

#Number of Epochs
n_epochs=150

#Add Slurm command before the command if you want to run on the SLURM cluster (e.g.,srun --partition gpu --gres gpu:1 -c 20 --time 1:00:00)
srun --partition gpu --gres gpu:1 -c 20 --time 1:00:00 python src/train.py --epoch_num=${n_epochs} --train_lstm_file=$training_set_path --test_lstm_file=$testing_set_path --trained_model_path=$trained_model_path --train_results_path=$train_results_path --test_results_path=$test_results_path --performance_path=$performance_path





