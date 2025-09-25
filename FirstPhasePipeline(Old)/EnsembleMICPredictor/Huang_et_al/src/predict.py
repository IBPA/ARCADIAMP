from dataset import PredictDataset, PeptideDataset
from torch.utils.data import DataLoader
from models import LstmNet, XgbClassify, XgbRank
import torch
import argparse
import pandas as pd
from utils import get_dict, get_reverse_dict, get_train_xgb_classifier_data, get_train_xgb_rank_featured_data, df2list
from sklearn import metrics
import os


class Predict():
    def __init__(self, test_lstm_path, lstm_param_path, lstm_result_save_path):
        self.test_lstm_path = test_lstm_path
        self.lstm_result_save_path = lstm_result_save_path
        self.param_path = lstm_param_path

    def __call__(self, *args, **kwargs):
        self.lstm_preidct()


    def lstm_preidct(self):
        net = LstmNet(embedding_dim, hidden_num, num_layer, bidirectional, dropout, get_dict())
        if torch.cuda.is_available():
            net.load_state_dict(torch.load(self.param_path, map_location=lambda storage, loc: storage.cuda(device_num)))
        else:
            net.load_state_dict(torch.load(self.param_path, map_location=torch.device('cpu')))
        net.to(device)
        net.eval()

        df_dataset = pd.read_csv(self.test_lstm_path, encoding="utf-8").reset_index(drop=True)
        converted_dataset = df2list(df_dataset, "sequence", "MIC", "MIC", ngram_num, log_num)
        dataset = PredictDataset(converted_dataset)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        sequence = []
        predict = []
        for i, (text, length) in enumerate(dataloader):
            text = text.to(device)
            out = net(text, length).reshape(-1)
            predict.extend(out.cpu().detach().numpy())
            for i in text:
                temp = ''.join([get_reverse_dict()[n] for n in i.tolist() if n > 0])
                sequence.append(temp)
        df = pd.DataFrame({"sequence": sequence, "predict": predict})
        df.sort_values("predict", inplace=True)
        # print(df)
        df.to_csv(self.lstm_result_save_path, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-dn", "--device_num", type=str, default=0)
    parser.add_argument("-ed", "--embedding_dim", type=int, default=50)
    parser.add_argument("-hn", "--hidden_num", type=int, default=128)
    parser.add_argument("-nl", "--num_layer", type=int, default=2)
    parser.add_argument("-dp", "--dropout", type=float, default=0.7)
    parser.add_argument("-bd", "--bidirectional", type=str, default="False")
    parser.add_argument("-scr", "--save_xgb_classify_result", type=str, default="False")
    parser.add_argument("-n", "--ngram_num", type=int, default=1)
    parser.add_argument("-lg", "--log_num", type=int, default=10)
    parser.add_argument("-bs", "--batch_size", type=int, default=16)
    parser.add_argument("-lr", "--learning_rate", type=float, default=2 * 1e-3)
    parser.add_argument("-en", "--epoch_num", type=int, default=100)
    parser.add_argument("-f", "--fmin", type=int, default=1)
    parser.add_argument("-tef", "--test_lstm_path", type=str, default="test_file")
    parser.add_argument("-lpp", "--lstm_param_path", type=str, default="path_to_params")
    parser.add_argument("-sfp", "--lstm_result_save_path", type=str, default="path_to_save_finetune_params")

    args = parser.parse_args()
    print(vars(args))
    device_num = args.device_num
    device = torch.device(f"cuda:{device_num}" if torch.cuda.is_available() else "cpu")
    embedding_dim = args.embedding_dim
    hidden_num = args.hidden_num
    num_layer = args.num_layer
    dropout = args.dropout
    ngram_num = args.ngram_num
    log_num = args.log_num
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    epoch_num = args.epoch_num
    fmin = args.fmin
    if args.bidirectional == "True":
        bidirectional = True
    else:
        bidirectional = False


    predict = Predict(args.test_lstm_path, args.lstm_param_path, args.lstm_result_save_path)
    predict()
