from dataset import PeptideDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from models import LstmNet
import torch
import argparse
import pandas as pd
from utils import df2list, get_dict, get_reverse_dict, evaluate_customized, get_train_xgb_classifier_data, \
    get_train_xgb_rank_featured_data
from torch import nn
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os
from torch.backends import cudnn
import random
import xgboost
from sklearn import metrics

"""
Lstm regerssor train
"""

class LstmTrain():
    def __init__(self, train_file, test_file, 
                 trained_model_path, train_results_path, 
                 test_results_path, performance_path):
        self.net = LstmNet(embedding_dim, hidden_num, num_layer, bidirectional, dropout, get_dict())
        self.net.to(device)

        train_data = pd.read_csv(train_file, encoding="utf-8").reset_index(drop=True)
        train_data = df2list(train_data, "sequence", "MIC", "type", ngram_num, log_num)
        train_dataset = PeptideDataset(train_data)
        self.train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

        test_data = pd.read_csv(test_file, encoding="utf-8").reset_index(drop=True)
        test_data = df2list(test_data, "sequence", "MIC", "type", ngram_num, log_num)
        test_dataset = PeptideDataset(test_data)
        self.test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        self.trained_model_path = trained_model_path
        self.train_results_path = train_results_path
        self.test_results_path = test_results_path
        self.performance_path = performance_path

    def __call__(self, *args, **kwargs):

        train_loss_all = []
        test_loss_all = []
        for epoch in range(epoch_num):
            if epoch > 0 and epoch % de_epo == 0:
                for param_group in self.opt.param_groups:
                    param_group['lr'] *= de_r
            loss_all = 0
            count = 0
            self.net.train()
            predict = list([])
            label_o = list([])
            sequence = []
            for idx, batch in enumerate(tqdm(self.train_dataloader)):
                text = batch[0]
                label = batch[1]
                length = batch[3]
                text = text.to(device)
                label = label.to(device)
                out = self.net(text, length)
                
                predict.extend(out.cpu().detach().numpy().reshape(1, -1)[0])
                label_o.extend(label.cpu().detach().numpy())
                for i in text.cpu().numpy():
                    temp = []
                    for j in i[i > 0]:
                        temp.append(get_reverse_dict()[j])
                    sequence.append("".join(temp))
 
                loss = self.loss_fn(out[:,0], label)
                self.opt.zero_grad()
                loss.backward(retain_graph=True)
                self.opt.step()
                loss_all += loss
                count += 1
                if count % 100 == 0:
                    print("\r Epoch:%d,Loss:%f" % (epoch, loss_all / count))
            
            if (epoch+1) == epoch_num:
                df = pd.DataFrame({"sequence": sequence, "label": label_o, "predict": predict})
                df.to_csv(self.train_results_path, index=False)
                
            print("\r (FINAL) Epoch:%d,Loss:%f" % (epoch, loss_all / count))
            tmp = loss_all / count
            
            train_loss_all.append(tmp.cpu().detach().numpy())
            
            self.net.eval()
            predict = list([])
            label_o = list([])
            sequence = []
            for idx, batch in enumerate(self.test_dataloader):
                text = torch.LongTensor(batch[0])
                label = batch[1]
                length = batch[3]
                text = text.to(device)
                label = label.to(device)
                out = self.net(text, length)

                predict.extend(out.cpu().detach().numpy().reshape(1, -1)[0])
                label_o.extend(label.cpu().detach().numpy())
                for i in text.cpu().numpy():
                    temp = []
                    for j in i[i > 0]:
                        temp.append(get_reverse_dict()[j])
                    sequence.append("".join(temp))
            df = pd.DataFrame({"sequence": sequence, "label": label_o, "predict": predict})
           
            mse_result_all = mean_squared_error(label_o, predict)
            test_loss_all.append(mse_result_all)
            
            if (epoch+1) == epoch_num:
                torch.save(self.net.state_dict(), self.trained_model_path)
                df.to_csv(self.test_results_path, index=False)
            print("MSE_loss_all (Train) = %f" % (train_loss_all[-1]))
            print("MSE_loss_all (Test)= %f" % (mse_result_all))

        df_performance = pd.DataFrame({"train_loss_all": train_loss_all, "test_loss_all": test_loss_all})
        df_performance.to_csv(self.performance_path)


def main():
    train = LstmTrain(args.train_lstm_file, args.test_lstm_file,
                      args.trained_model_path, args.train_results_path, 
                      args.test_results_path, args.performance_path)
    train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-dn", "--device_num", type=str, default="cuda")
    parser.add_argument("-ed", "--embedding_dim", type=int, default=50)
    parser.add_argument("-hn", "--hidden_num", type=int, default=128)
    parser.add_argument("-nl", "--num_layer", type=int, default=2)
    parser.add_argument("-dp", "--dropout", type=float, default=0.7)
    parser.add_argument("-bd", "--bidirectional", type=str, default="False")
    parser.add_argument("-n", "--ngram_num", type=int, default=1)
    parser.add_argument("-lg", "--log_num", type=int, default=10)
    parser.add_argument("-bs", "--batch_size", type=int, default=16)
    parser.add_argument("-lr", "--learning_rate", type=float, default=2 * 1e-3)
    parser.add_argument("-e", "--epoch_num", type=int, default=100)
    parser.add_argument("-de", "--decline_epoch", type=int, default=16)
    parser.add_argument("-dr", "--decline_rate", type=float, default=0.5)
    parser.add_argument("-sd", "--seed", type=int, default=500)
    
    parser.add_argument("-tmp","--trained_model_path", type=str, default="../result/Trained_Model.pth")
    parser.add_argument("-trrp","--train_results_path", type=str, default="../result/Train_Results.csv")
    parser.add_argument("-terp","--test_results_path", type=str, default="../result/Test_Results.csv")
    parser.add_argument("-pp","--performance_path", type=str, default="../result/Performance.csv")

    # 训练和测试lstm模型的数据
    parser.add_argument("-trf", "--train_lstm_file", type=str, default="path_to_sequence_training_set")
    parser.add_argument("-tef", "--test_lstm_file", type=str, default="path_to_sequence_training_set")

    args = parser.parse_args()
    print(vars(args))
    
    device = torch.device(args.device_num if torch.cuda.is_available() else "cpu")
    embedding_dim = args.embedding_dim
    hidden_num = args.hidden_num
    num_layer = args.num_layer
    dropout = args.dropout
    ngram_num = args.ngram_num
    log_num = args.log_num
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    epoch_num = args.epoch_num
    de_epo = args.decline_epoch
    de_r = args.decline_rate
    seed = args.seed
    """
       fix random seed
    """
    cudnn.benchmark = False
    cudnn.deterministic = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if args.bidirectional == "True":
        bidirectional = True
    else:
        bidirectional = False
    main()
