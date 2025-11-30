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
import gensim.downloader as api

def col_train(model,qa_col_ids_train,batch_size,char2idx,idx2word,optimizer,device,NUM_EPOCHS):
    for epoch in tqdm(range(NUM_EPOCHS)):
        train_loss = 0
        train_acc = 0
        batch_count = 0
        num_iter = 0
        total_samples = 0
        correct_predictions = 0
        model.train()
        train_dataset = Col_Train_Dataset(qa_col_ids_train,batch_size,char2idx,idx2word)
        for batch in train_dataset:
            model.zero_grad()
            optimizer.zero_grad()
            batch_count += 1
            col, ques, char_col, char_ques, col_label,qid = batch
            col_label = torch.tensor(col_label)
            col, ques, char_col, char_ques,col_label = col.to(device), ques.to(device),char_col.to(device), char_ques.to(device),col_label.to(device)
            pred = model(col, ques, char_col, char_ques)
            softmaxed_tensor = F.softmax(pred, dim=1)
            max_indices = torch.argmax(softmaxed_tensor, dim=1)
            max_indices = max_indices.view(-1, 1)
            max_indices = max_indices.squeeze()
            correct_predictions += (max_indices == col_label).sum().item()
            total_samples += col_label.size(0)
            loss = F.cross_entropy(pred, col_label)
            loss.backward()
            optimizer.step()
            num_iter+=1
            train_loss += loss.item()
        if(epoch%5 == 0):
            train_avg_loss = train_loss/len(train_dataset)
            train_acc = train_acc/len(train_dataset)
            print("Epoch : {} Train Avg Loss: {:.4} Correct preditions: {}  Total samples: {} \n".format(epoch, train_avg_loss,correct_predictions,total_samples))
    return 

def row_train(model,pos_row_ques_list,qid_neg_row_dict,batch_size,char2idx,idx2word,k,optimizer,device,NUM_EPOCHS):
    for epoch in tqdm(range(NUM_EPOCHS)):
        train_loss = 0
        batch_count = 0
        num_iter = 0
        model.train()
        train_dataset = Row_Train_Dataset(pos_row_ques_list,qid_neg_row_dict,batch_size,char2idx,idx2word,k)
        for batch in train_dataset:
            model.zero_grad()
            optimizer.zero_grad()

            if batch_count % 500 == 0:
                print(f"Starting batch: {batch_count}")
            batch_count += 1

            pos_row,pos_ques,char_pos_row,char_pos_ques,neg_row,neg_ques,char_neg_row,char_neg_ques = batch
            pos_row,pos_ques,char_pos_row,char_pos_ques,neg_row,neg_ques,char_neg_row,char_neg_ques = pos_row.to(device),pos_ques.to(device),char_pos_row.to(device),char_pos_ques.to(device),neg_row.to(device),neg_ques.to(device),char_neg_row.to(device),char_neg_ques.to(device)
            
            prob_pos = model(pos_row,pos_ques,char_pos_row,char_pos_ques)
            prob_neg = model(neg_row,neg_ques,char_neg_row,char_neg_ques)
            if(batch_count%500 == 0):
                print(f"Batch:{batch_count}")
                print('Pos')
                print(prob_pos)
                print('NEG')
                print(prob_neg)
            
            loss = -3*torch.log(prob_pos).sum()-torch.log(1-prob_neg).sum()
            loss.backward()
            optimizer.step()
            num_iter+=1

            train_loss += loss.item()
        if(epoch%5 == 0):
            train_avg_loss = train_loss/len(train_dataset)
            print("Epoch : {} Train Avg Loss: {:.4}  \n".format(epoch, train_avg_loss))
    return 



np.random.seed(42)
torch.manual_seed(42)
random.seed(42)
torch.backends.cudnn.benchmark = False
nltk.download('punkt')
glove_model = api.load("glove-wiki-gigaword-100")
path_to_train_data = sys.argv[1]
path_to_val_data = sys.argv[2]
train_data = load_json(path_to_train_data)
val_data = load_json(path_to_val_data)
data = train_data+val_data
qa_list_train,qid_col_idx_train,qid_idx_col_train = parse_train_data(data)
word2idx, idx2word, word_vocab = build_word_vocab(qa_list_train)
char2idx, char_vocab = build_char_vocab(qa_list_train)
qa_context_ids_train = train_text_to_ids(qa_list_train,word2idx,qid_idx_col_train)
qa_col_ids_train = create_train_col_dataset_list(qa_context_ids_train)
pos_row_ques_list_train,qid_neg_row_dict_train,max_for_batchsize_train = train_row_text_to_ids(qa_list_train,word2idx)

if torch.cuda.is_available():
    device = "cuda:0" 
else:
    device = "cpu"
PRETRAINED_EMB_FILE = 'glove.6B.100d.txt'
NUM_EPOCHS = 30
CHAR_VOCAB_DIM = len(char2idx)
EMB_DIM = 100
CHAR_EMB_DIM = 8
NUM_OUTPUT_CHANNELS = 100
KERNEL_SIZE = (8,5)
HIDDEN_DIM = 100
word_embd_dim = 100
LR_COL = 0.5
model_col = ColBiDAF(CHAR_VOCAB_DIM, EMB_DIM, CHAR_EMB_DIM, NUM_OUTPUT_CHANNELS, KERNEL_SIZE, HIDDEN_DIM,glove_model,word_embd_dim,word2idx,device).to(device)
optimizer_col = optim.Adadelta(model_col.parameters(),lr=LR_COL)
batch_size_col = 16
col_train(model_col,qa_col_ids_train,batch_size_col,char2idx,idx2word,optimizer_col,device,NUM_EPOCHS)

binary_emb_dim = 10*EMB_DIM
binary_hidden_dim = 64
LR_ROW = 0.1
model_row = RowBiDAF(CHAR_VOCAB_DIM, EMB_DIM, CHAR_EMB_DIM, NUM_OUTPUT_CHANNELS, KERNEL_SIZE, HIDDEN_DIM, glove_model,word_embd_dim,word2idx,binary_emb_dim,binary_hidden_dim,device).to(device)
optimizer_row = optim.Adadelta(model_row.parameters(),lr=LR_ROW)

batch_size_row = 10
k = 3
row_train(model_row,pos_row_ques_list_train,qid_neg_row_dict_train,batch_size_row,char2idx,idx2word,k,optimizer_row,device,20)

SAVED_MODEL = saved_model(word2idx,idx2word,char_vocab,char2idx,model_col,model_row)
with open("saved_model.pkl", "wb") as file:
    pickle.dump(SAVED_MODEL, file)

