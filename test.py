import torch
import numpy as np
import pandas as pd
import pickle
import re, os, string,json
from collections import Counter
from unidecode import unidecode
import random
import nltk
from nltk.tokenize import word_tokenize
import io
from tqdm import tqdm
from custom_data_preprocessing import *
from model import *
import logging
import math
import sys
import torch.optim as optim
from torch.autograd import Variable
import gensim
from gensim.models import KeyedVectors
import torch.nn as nn
import torch.nn.functional as F

nltk.download('punkt')
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)
torch.backends.cudnn.benchmark = False
path_to_test_data = sys.argv[2]
pred_path = sys.argv[3]
test_data = load_json(path_to_test_data)
qa_list_val,qid_col_idx_val,qid_idx_col_val = parse_test_data(test_data)

if torch.cuda.is_available():
    device = "cuda:0" 
else:
    device = 'cpu'


with open('saved_model.pkl', 'rb') as f:
    saved_model = pickle.load(f)

word2idx = saved_model.word2idx
idx2word = saved_model.idx2word
char_vocab = saved_model.char_vocab
char2idx = saved_model.char2idx
model_col = saved_model.model_col
model_row = saved_model.model_row
model_col = model_col.to(device)
model_row = model_row.to(device)

qa_context_ids_val = test_text_to_ids(qa_list_val,word2idx,qid_idx_col_val)
qa_col_ids_val = create_test_col_dataset_list(qa_context_ids_val)
pos_row_ques_list_val,max_for_batchsize_val = test_row_text_to_ids(qa_list_val,word2idx)
col_val_dataset = Col_Test_Dataset(qa_col_ids_val,1,char2idx,idx2word)
batch_size_row = min(len(pos_row_ques_list_val),8)
row_val_dataset = Row_Test_Dataset(pos_row_ques_list_val,batch_size_row,char2idx,idx2word)

predictions_row = {}
val_qid = []
pred = []
for row_batch in row_val_dataset:
    with torch.no_grad():
        pos_row,pos_ques,char_pos_row,char_pos_ques,row_qid = row_batch
        pos_row,pos_ques,char_pos_row,char_pos_ques = pos_row.to(device),pos_ques.to(device),char_pos_row.to(device),char_pos_ques.to(device)
        pred_row = model_row(pos_row,pos_ques,char_pos_row,char_pos_ques)
        for i in range(len(row_qid)):
            row_id = row_qid[i]
            if row_id not in predictions_row:
                predictions_row[row_id] = {}
                val_qid.append(row_id)

            if 'label_row' in predictions_row[row_id]:
                idx = len(predictions_row[row_id]['label_row'])
                predictions_row[row_id]['label_row'].append((pred_row[i].item(),idx))
            else:
                predictions_row[row_id]['label_row'] = []
                idx = len(predictions_row[row_id]['label_row'])
                predictions_row[row_id]['label_row'].append((pred_row[i].item(),idx))
for i in range(len(val_qid)):
    pred.append(predictions_row[val_qid[i]]['label_row'])

threshold = 0.001
row_predictions = []
for j in range(len(pred)):
    final_row_predictions = []
    row = pred[j]
    pred[j].sort(reverse=True)
    tot_prob = sum([pair[0] for pair in pred[j]])
    cum_prob = 0
    for i in range(len(pred[j])):
        if (pred[j][0][0] - pred[j][i][0])/pred[j][0][0] < threshold:
            cum_prob += pred[j][i][0]
            final_row_predictions.append(pred[j][i][1])
    row_predictions.append(final_row_predictions)

predictions_col = []
for batch in col_val_dataset:
    col, ques, char_col, char_ques,qid = batch
    col, ques, char_col, char_ques = col.to(device), ques.to(device),char_col.to(device), char_ques.to(device)
    with torch.no_grad():
        pred_col = model_col(col, ques, char_col, char_ques)
        softmaxed_tensor = F.softmax(pred_col,dim=0)
        max_indices = torch.argmax(softmaxed_tensor,dim=0)
        batch_size = pred_col.size(0)
        for i in range(1):
            ques_id = qid[i]
            pred_dict = {}
            pred_dict['qid'] = ques_id
            pred_dict['label_col'] = []
            pred_dict['label_col'].append(qid_idx_col_val[ques_id].get(max_indices.item(),None))
            predictions_col.append(pred_dict)
test_predictions = []
for i in range(len(predictions_col)):
    test_predictions_dict = {}
    test_predictions_dict['qid'] = predictions_col[i]['qid']
    test_predictions_dict['label_col'] = predictions_col[i]['label_col']
    test_predictions_dict['label_row'] = row_predictions[i]
    test_predictions_dict['label_cell'] = [(row,predictions_col[i]['label_col'][0]) for row in row_predictions[i]]
    test_predictions.append(test_predictions_dict)

with open(pred_path, 'w') as file:
    for i in range(len(test_predictions)):
        json.dump(test_predictions[i], file)
        if i < len(test_predictions)-1:
            file.write('\n')
