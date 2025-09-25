from load_data import load_df_from_dbs
from nn import conv_model, evaluate, evaluate_as_classifier
from settings import MAX_SEQUENCE_LENGTH, character_to_index, CHARACTER_DICT, max_mic_buffer, MAX_MIC

from sklearn.model_selection import train_test_split
import numpy as np
import random
from Bio import SeqIO
import argparse

import pandas as pd
import tensorflow as tf

from random import sample
import os.path

def sequence_to_vector(sequence):
    vector = np.zeros([MAX_SEQUENCE_LENGTH, len(character_to_index) + 1])
    #vector = np.zeros(MAX_SEQUENCE_LENGTH)
    
    for i, character in enumerate(sequence[:MAX_SEQUENCE_LENGTH]):
        vector[i][character_to_index[character]] = 1
        #vector[i] = character_to_index[character]


    return vector
   
    
def train_model_regression(train_file='',test_file='', epochs=100):
    """
    Bacterium can be E. coli, P. aeruginosa, etc.
    When with_negatives is False, classification error will be 0
    and error on correctly classified/active only/all will be equal
    because all peptides in the dataset are active
    """
    df_train = pd.read_csv(train_file)
    df_test = pd.read_csv(test_file)
     
    X_train = [sequence_to_vector(x) for x in df_train.loc[:,'sequence'].tolist()]
    X_test = [sequence_to_vector(x) for x in df_test.loc[:,'sequence'].tolist()]
   
    y_train = np.log10(df_train.loc[:,'MIC'])
    y_test = np.log10(df_test.loc[:,'MIC'])

    X_train = np.array(X_train)
    X_test = np.array(X_test)

    y_train = np.array(y_train)
    y_test = np.array(y_test)

    model = conv_model()
    fit = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_test,y_test))
    train_predict = model.predict(X_train).flatten()
    test_predict = model.predict(X_test).flatten()
    
    df_result_train = pd.DataFrame({'sequence':df_train.loc[:,'sequence'], 'label':y_train, 'predicted':train_predict})
    df_result_test = pd.DataFrame({'sequence':df_test.loc[:,'sequence'], 'label':y_test, 'predicted':test_predict})


    return model, fit, df_result_train, df_result_test

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_file', type=str, help='Train File (in csv)', required=True)
    parser.add_argument('--test_file', type=str, help='Test File (in csv)', required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--out_dir', type=str, default='output')
    args = parser.parse_args()
    model, fit, df_result_train, df_result_test = train_model_regression(train_file=args.train_file, test_file=args.test_file, epochs=args.epochs)
    print(model.get_weights())
    print(model.summary())

    model.save(args.out_dir + '/Model.h5') #save
    #model.save_weights(args.out_dir + '/Model_weights.h5') #save

    df_result_train.to_csv(args.out_dir + '/train_results.csv')
    df_result_test.to_csv(args.out_dir + '/test_results.csv')

    df_loss = pd.DataFrame({'train_loss':fit.history['loss'], 'val_loss': fit.history['val_loss']})
    df_loss.to_csv(args.out_dir + '/loss_record.csv')
 
