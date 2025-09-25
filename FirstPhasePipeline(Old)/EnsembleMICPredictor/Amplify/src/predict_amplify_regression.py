#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 17 15:28:26 2019

This script is for model training, and testing the performance if a test set is specified

@author: Chenkai Li
"""

import argparse
from textwrap import dedent
from Bio import SeqIO
import numpy as np
import random
from layers import Attention, ScaledDotProductAttention, MultiHeadAttention
from keras.models import load_model, Model
from keras.layers import Masking, Dense, LSTM, Bidirectional, Input, Dropout
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

import pandas as pd
import tensorflow as tf


MAX_LEN = 200 # max length for input sequences


def one_hot_padding(seq_list,padding):
    """
    Generate features for aa sequences [one-hot encoding with zero padding].
    Input: seq_list: list of sequences, 
           padding: padding length, >= max sequence length.
    Output: one-hot encoding of sequences.
    """
    feat_list = []
    one_hot = {}
    aa = ['A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y']
    for i in range(len(aa)):
        one_hot[aa[i]] = [0]*20
        one_hot[aa[i]][i] = 1 
    for i in range(len(seq_list)):
        feat = []
        for j in range(min(len(seq_list[i]),MAX_LEN)):
            feat.append(one_hot[seq_list[i][j]])
        feat = feat + [[0]*20]*(padding-min(len(seq_list[i]),MAX_LEN))
        feat_list.append(feat)   
    return(np.array(feat_list))


def build_model():
    """
    Build and compile the model.
    """
    inputs = Input(shape=(MAX_LEN, 20), name='Input')
    masking = Masking(mask_value=0.0, input_shape=(MAX_LEN, 20), name='Masking')(inputs)
    hidden = Bidirectional(LSTM(512, use_bias=True, dropout=0.5, return_sequences=True), name='Bidirectional-LSTM')(masking)
    hidden = MultiHeadAttention(head_num=32, activation='relu', use_bias=True, 
                                return_multi_attention=False, name='Multi-Head-Attention')(hidden)
    hidden = Dropout(0.2, name = 'Dropout_1')(hidden)
    hidden = Attention(name='Attention')(hidden)
    prediction = Dense(1, activation='linear', name='Output')(hidden)
    model = Model(inputs=inputs, outputs=prediction)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False) #best
    model.compile(loss='mse', optimizer=adam, metrics=['mse'])
    return model


def predict_by_class(scores):
    """
    Turn prediction scores into classes.
    If score > 0.5, label the sample as 1; else 0.
    Input: scores - scores predicted by the model, 1-d array.
    Output: an array of 0s and 1s.
    """
    classes = []
    for i in range(len(scores)):
        if scores[i]>0.5:
            classes.append(1)
        else:
            classes.append(0)
    return np.array(classes)


def main():
    parser = argparse.ArgumentParser(description=dedent('''
        AMPlify v2.0.0 training
        ------------------------------------------------------
        Given training sets with two labels: AMP and non-AMP,
        train the AMP prediction model.    
        '''),
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-predict_file', help="Predict File, csv file", default=None, required=False)
    parser.add_argument('-model_dir', help="Model directory", required=True)
    parser.add_argument('-predict_output_file', help="output for the predicted results", required=True)
    
    args = parser.parse_args()
    df_predict_data = pd.read_csv(args.predict_file)
    
    #Shuffle
    df_predict_data = df_predict_data.sample(frac=1)
    X_predict = one_hot_padding(df_predict_data.loc[:,'sequence'].tolist(), MAX_LEN)
    y_predict = np.log10(df_predict_data.loc[:,'MIC'])
    
    model = build_model() 
    model.load_weights(args.model_dir + '/Model_weights.h5')
    temp_pred_predict = model.predict(X_predict).flatten() # predicted scores on the predict set from the current model
    df_result_predict = pd.DataFrame({'sequence':df_predict_data.loc[:,'sequence'], 'label':y_predict, 'predicted':temp_pred_predict})
    df_result_predict.to_csv(args.model_dir + '/' + args.predict_output_file)
        
if __name__ == "__main__":
    main()
    

