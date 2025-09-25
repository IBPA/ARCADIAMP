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


def sequence_to_vector(sequence):
    vector = np.zeros([MAX_SEQUENCE_LENGTH, len(character_to_index) + 1])
    for i, character in enumerate(sequence[:MAX_SEQUENCE_LENGTH]):
        vector[i][character_to_index[character]] = 1
    #print(vector)
    #raise('!')
    return vector
   
    
def predict_model_regression(predict_file='',model=None):
    """
    Bacterium can be E. coli, P. aeruginosa, etc.
    When with_negatives is False, classification error will be 0
    and error on correctly classified/active only/all will be equal
    because all peptides in the dataset are active
    """
    df_predict = pd.read_csv(predict_file)
    df_predict = df_predict.sample(frac=1)
    X_predict = [sequence_to_vector(x) for x in df_predict.loc[:,'sequence'].tolist()]
    y_predict = np.log10(df_predict.loc[:,'MIC'])
   
    X_predict = np.array(X_predict)
    y_predict = np.array(y_predict)

    #model = conv_model()
    result_predict = model.predict(X_predict).flatten()
    
    df_result_predict = pd.DataFrame({'sequence':df_predict.loc[:,'sequence'], 'label':y_predict, 'predicted':result_predict})


    return df_result_predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict_file', type=str, help='Predict File (in csv)', required=True)
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--predict_output_file', type=str, required=True)
    args = parser.parse_args() 
    
    #model = conv_model()
    model = tf.keras.models.load_model(args.model_dir + '/Model.h5')
    model.summary()
    #model.load_weights(args.model_dir + '/model_weights.h5')
    #
    #df_result_predict = predict_model_regression(predict_file=args.predict_file, model=model)
    df_predict = pd.read_csv(args.predict_file)
    #df_predict = df_predict.sample(frac=1)
 
    X_predict = [sequence_to_vector(x) for x in df_predict.loc[:,'sequence'].tolist()]
    y_predict = np.log10(df_predict.loc[:,'MIC'])
   
    X_predict = np.array(X_predict)
    y_predict = np.array(y_predict)

    #model = conv_model()
    result_predict = model.predict(X_predict).flatten()
    
    df_result_predict = pd.DataFrame({'sequence':df_predict.loc[:,'sequence'], 'label':y_predict, 'predicted':result_predict})
    df_result_predict.to_csv(args.model_dir + '/' + args.predict_output_file)


