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
import tensorflow as tf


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

def predicting(X_predict, model):
    res = model.predict(X_predict, batch_size = 32)
    return res



def seq_to_num(line,seq_length):
    seq = np.zeros(seq_length)
    for j in range(min(len(line),seq_length)):
        seq[seq_length - 1 - j] = protein_dict[line[min(len(line),seq_length)-j-1]]
    return seq





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='proposed model')
    parser.add_argument('-model_dir',type=str, required=True)
    parser.add_argument('-predict_file', type=str, required=True)   
    parser.add_argument('-predict_output_file', type=str, required=True)
    args = parser.parse_args()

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
                
    df_predict = pd.read_csv(args.predict_file)
    
    #Shuffle
    df_predict = df_predict.sample(frac=1)
    X_predict = [seq_to_num(x, 200) for x in df_predict.loc[:,'sequence']]
    #X_predict = [seq_to_num(x, 50) for x in df_predict.loc[:,'sequence']]
    y_predict = np.log10(df_predict.loc[:,'MIC'])
                
    X_predict=np.array(X_predict)
    y_predict=np.array(y_predict)
    
    model = tf.keras.models.load_model(args.model_dir + '/Model.h5')
    pred_label = predicting(X_predict,model)
    df_result_predict = pd.DataFrame({'sequence':df_predict.loc[:,'sequence'], 'label':y_predict, 'predicted':pred_label.flatten()})
    df_result_predict.to_csv(args.model_dir + '/' + args.predict_output_file)
    


