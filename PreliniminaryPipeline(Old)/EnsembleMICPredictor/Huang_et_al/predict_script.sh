#Input Files
testing_set_path="data/TestingDataset/Testing_Dataset.csv"
#Use the Trained_Model.pth if you want to make a prediction based on the model you trained instead of the given trained model.
#trained_model_path="result/Trained_Model.pth"
trained_model_path="data/TrainedModels/Trained_Model.pth"

#Output Files
predict_results_path="result/Predict_Results.csv"

#Add Slurm command before the command if you want to run on the SLURM cluster (e.g.,srun --partition gpu --gres gpu:1 -c 20 --time 1:00:00)
srun --partition=gpu --time 1:00:00 -c 20 --mem 128G python src/predict.py --test_lstm_path=${testing_set_path} --lstm_param_path=$trained_model_path --lstm_result_save_path=$predict_results_path
