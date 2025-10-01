#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep  9 15:13:51 2019

@author: joy1314bubian
"""


import numpy as np
import argparse
import os
from keras.layers import *
from keras.models import Model
from keras import backend as K
from keras.optimizers import *

import pandas as pd



def training(epochs,attention_num,attention_range,X_train,Y_train,X_test,Y_test):
    inputs_normal = Input(shape = (max_length,))
    embedding_layer = Embedding(output_dim=embed_length, input_dim=21, input_length=max_length)(inputs_normal)
    attention_layers = []
    for i in range(attention_range):
        attention_layer = Conv1D(attention_num, (i+1)*2, strides=1,padding="same", activation='relu')(embedding_layer)
        attention_layer = MaxPooling1D(pool_size = max_length)(attention_layer)       
        attention_layers.append(attention_layer)
    cov_layer = Concatenate(axis = 1)(attention_layers)
    cov_layer = MaxPooling1D(pool_size = attention_range)(cov_layer)
    cov_layer = Reshape((attention_num,))(cov_layer)
    cov_layer =Dropout(0.2)(cov_layer)
    output = Dense(1, activation='linear')(cov_layer)
    model = Model(inputs = [inputs_normal], outputs=output)
    rms = RMSprop(lr=0.0002)
    model.compile(optimizer=rms,loss='mse',metrics=['mse'])
    fit = model.fit(X_train, Y_train , epochs= epochs, batch_size = 32, validation_data=(X_test,Y_test))
    res = model.predict(X_test, batch_size = 32)
    res_train = model.predict(X_train, batch_size = 32)
    return res, res_train, model, fit.history





def seq_to_num(line,seq_length):
    seq = np.zeros(seq_length)
    for j in range(min(len(line),seq_length)):
        seq[seq_length - 1 - j] = protein_dict[line[min(len(line),seq_length)-j-1]]
    return seq





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='proposed model')

    parser.add_argument('-epochs', default=50, type=int)
    parser.add_argument('-attention_num', default=64, type=int)
    parser.add_argument('-attention_range', default=14, type=int)
    parser.add_argument('-embed_length', default=128, type=int)
    parser.add_argument('-max_length', default=200, type=int)
    parser.add_argument('-seq_length', default=200, type=int)
    parser.add_argument('-out_dir',default='result',type=str)
    parser.add_argument('-train_file', type=str, required=True)
    parser.add_argument('-test_file', type=str, required=True)   
    args = parser.parse_args()
    attention_num = args.attention_num
    attention_range=args.attention_range
    embed_length=args.embed_length
    max_length = args.max_length
    seq_length = args.max_length
    epochs=args.epochs
    test_file=args.test_file
    train_file=args.train_file
    
    protein_dict = {'Z':0, 
                'A':1, 
                'C':2, 
                'D':3, 
                'E':4, 
                'F':5, 
                'G':6, 
                'H':7, 
                'I':8,
                'K':9, 
                'L':10, 
                'M':11, 
                'N':12, 
                'P':13, 
                'Q':14, 
                'R':15, 
                'S':16, 
                'T':17, 
                'V':18, 
                'W':19, 
                'Y':20}
                
    df_train = pd.read_csv(train_file)
    df_test = pd.read_csv(test_file)
    
    #Shuffle
    df_train = df_train.sample(frac=1)
    df_test = df_test.sample(frac=1)
    
    X_train = [seq_to_num(x, seq_length) for x in df_train.loc[:,'sequence']]
    X_test = [seq_to_num(x, seq_length) for x in df_test.loc[:,'sequence']]
                
    y_train = np.log10(df_train.loc[:,'MIC'])
    y_test = np.log10(df_test.loc[:,'MIC'])
                
    
    X_train=np.array(X_train)
    X_test=np.array(X_test)
    y_train=np.array(y_train)
    y_test=np.array(y_test)
    
    pred_label, pred_label_train, model, history=training(epochs,attention_num,attention_range,X_train,y_train,X_test,y_test)
      

    df_result_train = pd.DataFrame({'sequence':df_train.loc[:,'sequence'], 'label':y_train, 'predicted':pred_label_train.flatten()})
    df_result_test = pd.DataFrame({'sequence':df_test.loc[:,'sequence'], 'label':y_test, 'predicted':pred_label.flatten()})
 
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)   
    df_result_train.to_csv(args.out_dir + '/train_results.csv')
    df_result_test.to_csv(args.out_dir + '/test_results.csv')
    model.save(args.out_dir + '/Model.h5')
    #model.save_weights(args.out_dir + '/Model_weights.h5')

    df_loss = pd.DataFrame({'train_loss': history['loss'], 'val_loss': history['val_loss']})
    df_loss.to_csv(args.out_dir + '/loss_record.csv')
