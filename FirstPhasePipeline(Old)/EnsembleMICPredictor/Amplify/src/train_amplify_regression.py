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
import os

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

    parser.add_argument('-train', help="Training set, csv file", required=True)
    parser.add_argument('-test', help="Test set, csv file", default=None, required=False)
    parser.add_argument('-out_dir', help="Output directory", required=True)
    parser.add_argument('-epochs', type=int, help="Number of epochs", required=True)
    
    args = parser.parse_args()
    
    df_train_data = pd.read_csv(args.train)
    df_test_data = pd.read_csv(args.test)
    
    #Shuffle
    df_train_data = df_train_data.sample(frac=1)
    df_test_data = df_test_data.sample(frac=1)
    
    X_train = one_hot_padding(df_train_data.loc[:,'sequence'].tolist(), MAX_LEN)
    X_test = one_hot_padding(df_test_data.loc[:,'sequence'].tolist(), MAX_LEN)
    
    y_train = np.log10(df_train_data.loc[:,'MIC'])
    y_test = np.log10(df_test_data.loc[:,'MIC'])
    
    
    model = build_model()
    early_stopping = EarlyStopping(monitor='mse',  min_delta=0.001, patience=50, restore_best_weights=True)
    fit = model.fit(X_train, np.array(y_train), epochs=args.epochs, batch_size=32, 
              validation_data=(X_test, y_test), initial_epoch=0, callbacks=[early_stopping])
                  
                  
    temp_pred_train = model.predict(X_train).flatten() # predicted scores on the [whole] training set from the current model
    
    if not os.path.exists(args.out_dir):
        os.mkdir(args.out_dir)

    #save_dir = args.out_dir + '/Model.h5'
    save_dir_wt = args.out_dir + '/Model_weights.h5'
    #model.save(save_dir) #save
    model.save_weights(save_dir_wt) #save

    # training and validation accuracy for the current model
    #temp_pred_class_train_curr = predict_by_class(model.predict(X_train).flatten())
    #temp_pred_class_val = predict_by_class(model.predict(X_train).flatten())

    #print('*************************** current model ***************************')
    #print('current train acc: ', accuracy_score(y_train, temp_pred_class_train_curr))
    #print('current val acc: ', accuracy_score(y_train, temp_pred_class_val)) 
    
    # if test sets specified, output the test performance for the current model
    temp_pred_test = model.predict(X_test).flatten() # predicted scores on the test set from the current model
    
    df_result_train = pd.DataFrame({'sequence':df_train_data.loc[:,'sequence'], 'label':y_train, 'predicted':temp_pred_train})
    df_result_test = pd.DataFrame({'sequence':df_test_data.loc[:,'sequence'], 'label':y_test, 'predicted':temp_pred_test})
    
    df_result_train.to_csv(args.out_dir + '/train_result.csv')
    df_result_test.to_csv(args.out_dir + '/test_result.csv')
    
    df_loss = pd.DataFrame({'train_loss':fit.history['loss'], 'val_loss': fit.history['val_loss']})
    df_loss.to_csv(args.out_dir + '/loss_record.csv')

    print('*********************************************************************')
        
if __name__ == "__main__":
    main()
    
