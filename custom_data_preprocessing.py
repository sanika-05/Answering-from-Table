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


def load_json(path):
    with open(path,encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    return data

def preprocess_question(txt):
    return txt.lower()

def preprocess_col(txt):
    for j in range(len(txt)):
        if j != len(txt)-1:
            txt[j] = txt[j]+' | '
        txt[j] = txt[j].lower()
    return txt

def preprocess_row(rows,col):
    num_cols = len(col)
    num_rows = len(rows)
    for i in range(num_rows):
        for j in range(num_cols):
            rows[i][j] = rows[i][j]+' '+col[j]
            rows[i][j] = rows[i][j].lower()
    return rows

def parse_train_data(data):
    qa_list = []
    num_questions = len(data)
    qid_col_idx = {}
    qid_idx_col = {}
    for i in range(num_questions):
        col_idx = {}
        idx_col = {}
        idx = 0
        for col in data[i]['table']['cols']:
            col_idx[col] = idx
            idx_col[idx] = col
            idx = idx+1
        qa_dict = {}
        qa_dict['label_col'] = col_idx[data[i]['label_col'][0]]
        qa_dict['label_row'] = data[i]['label_row']
        qa_dict['question'] = preprocess_question(data[i]['question'])
        qa_dict['cols'] = preprocess_col(data[i]['table']['cols'])
        qa_dict['rows'] = preprocess_row(data[i]['table']['rows'],data[i]['table']['cols'])
        qa_dict['qid'] = data[i]['qid']
        qid_col_idx[data[i]['qid']] = col_idx
        qid_idx_col[data[i]['qid']] = idx_col
        qa_list.append(qa_dict)
    
    return qa_list,qid_col_idx,qid_idx_col




def parse_test_data(data):
    qa_list = []
    num_questions = len(data)
    qid_col_idx = {}
    qid_idx_col = {}
    for i in range(num_questions):
        col_idx = {}
        idx_col = {}
        idx = 0
        for col in data[i]['table']['cols']:
            col_idx[col] = idx
            idx_col[idx] = col
            idx = idx+1
        qa_dict = {}
        qa_dict['question'] = preprocess_question(data[i]['question'])
        qa_dict['cols'] = preprocess_col(data[i]['table']['cols'])
        qa_dict['rows'] = preprocess_row(data[i]['table']['rows'],data[i]['table']['cols'])
        qa_dict['qid'] = data[i]['qid']
        qid_col_idx[data[i]['qid']] = col_idx
        qid_idx_col[data[i]['qid']] = idx_col
        qa_list.append(qa_dict)
    
    return qa_list,qid_col_idx,qid_idx_col


def build_word_vocab(qa_list):
    nltk.download('punkt')
    words = []
    num_questions = len(qa_list)
    for i in range(num_questions):
        question = word_tokenize(qa_list[i]['question'])
        for word in question:
            words.append(word)
        for col_name in qa_list[i]['cols']:
            for word in word_tokenize(col_name):
                words.append(word)
        for row in qa_list[i]['rows']:
            for entry in row:
                for word in word_tokenize(entry):
                    words.append(word)
    
    word_counter = Counter(words)
    word_vocab = sorted(word_counter, key=word_counter.get, reverse=True)
    #print(f"raw-vocab: {len(word_vocab)}")
    word_vocab.insert(0, '<unk>')
    word_vocab.insert(1, '<pad>')
    #print(f"vocab-length: {len(word_vocab)}")
    word2idx = {word:idx for idx, word in enumerate(word_vocab)}
    #print(f"word2idx-length: {len(word2idx)}")
    idx2word = {v:k for k,v in word2idx.items()}
    
    
    return word2idx, idx2word, word_vocab

def build_char_vocab(qa_list):
    num_questions = len(qa_list)
    chars = []
    for i in range(num_questions):
        for ch in qa_list[i]['question']:
            chars.append(ch)
        for col_name in qa_list[i]['cols']:
            for ch in col_name:
                chars.append(ch)
        for row in qa_list[i]['rows']:
            for entry in row:
                for ch in entry:
                    chars.append(ch)

    char_counter = Counter(chars)
    char_vocab = sorted(char_counter, key=char_counter.get, reverse=True)
    #print(f"raw-char-vocab: {len(char_vocab)}")
    high_freq_char = [char for char, count in char_counter.items() if count>=20]
    #char_vocab = list(set(char_vocab).intersection(set(high_freq_char)))
    #print(f"char-vocab-intersect: {len(char_vocab)}")
    char_vocab.insert(0,'<unk>')
    char_vocab.insert(1,'<pad>')
    char2idx = {char:idx for idx, char in enumerate(char_vocab)}
    #print(f"char2idx-length: {len(char2idx)}")
    
    return char2idx, char_vocab


def train_row_text_to_ids(qa_list,word2idx):
    nltk.download('punkt')
    pos_row_ques_list = []
    qid_neg_row = {}
    max_for_batchsize = 0
    num_questions = len(qa_list)
    for i in range(num_questions):
        question = word_tokenize(qa_list[i]['question'])
        qid = qa_list[i]['qid']
        max_word_len_ques = 0
        max_row_len_dataset = 0
        question_ids = []
        for word in question:
            question_ids.append(word2idx.get(word,0))
            max_word_len_ques = max(max_word_len_ques,len(word))
        max_ques_len_dataset= len(question_ids)
        for row_idx in range(len(qa_list[i]['rows'])):
            max_word_len_row = 0
            row_entry_ids = []
            for entry in qa_list[i]['rows'][row_idx]:
                for word in word_tokenize(entry):
                    row_entry_ids.append(word2idx.get(word,0))
                    max_word_len_row = max(max_word_len_row,len(word))
                    max_row_len_dataset = max(max_row_len_dataset,len(row_entry_ids))
            if row_idx in qa_list[i]['label_row']:
                pos_row_ques_dict = {}
                pos_row_ques_dict['row'] = row_entry_ids
                pos_row_ques_dict['max_word_len_row'] = max_word_len_row
                pos_row_ques_dict['question'] = question_ids
                pos_row_ques_dict['max_word_len_ques'] = max_word_len_ques
                pos_row_ques_dict['qid'] = qid
                pos_row_ques_list.append(pos_row_ques_dict)
            else:
                if qid in qid_neg_row:
                    qid_neg_row[qid].append((row_entry_ids,max_word_len_row))
                else:
                    qid_neg_row[qid] = []
                    qid_neg_row[qid].append((row_entry_ids,max_word_len_row))
        max_for_batchsize = max(max_for_batchsize,max_ques_len_dataset+max_row_len_dataset)
    return pos_row_ques_list,qid_neg_row,max_for_batchsize


def test_row_text_to_ids(qa_list,word2idx):
    nltk.download('punkt')
    pos_row_ques_list = []
    max_for_batchsize = 0
    num_questions = len(qa_list)
    for i in range(num_questions):
        question = word_tokenize(qa_list[i]['question'])
        qid = qa_list[i]['qid']
        max_word_len_ques = 0
        max_row_len_dataset = 0
        question_ids = []
        for word in question:
            question_ids.append(word2idx.get(word,0))
            max_word_len_ques = max(max_word_len_ques,len(word))
        max_ques_len_dataset= len(question_ids)
        for row_idx in range(len(qa_list[i]['rows'])):
            max_word_len_row = 0
            row_entry_ids = []
            for entry in qa_list[i]['rows'][row_idx]:
                for word in word_tokenize(entry):
                    row_entry_ids.append(word2idx.get(word,0))
                    max_word_len_row = max(max_word_len_row,len(word))
                    max_row_len_dataset = max(max_row_len_dataset,len(row_entry_ids))
            pos_row_ques_dict = {}
            pos_row_ques_dict['row'] = row_entry_ids
            pos_row_ques_dict['max_word_len_row'] = max_word_len_row
            pos_row_ques_dict['question'] = question_ids
            pos_row_ques_dict['max_word_len_ques'] = max_word_len_ques
            pos_row_ques_dict['qid'] = qid+'$'+str(i)
            pos_row_ques_list.append(pos_row_ques_dict)
            
        max_for_batchsize = max(max_for_batchsize,max_ques_len_dataset+max_row_len_dataset)
    return pos_row_ques_list,max_for_batchsize



def train_text_to_ids(qa_list, word2idx,qid_idx_col):
    nltk.download('punkt')
    context_ids = []
    num_questions = len(qa_list)
    for i in range(num_questions):
        context_ids_dict = {}
        question = word_tokenize(qa_list[i]['question'])
        question_ids = []
        col_ids = []
        row_ids = []
        max_word_len_col = 0
        max_word_len_ques = 0
        max_word_len_row = 0
        max_row_len = 0
        for word in question:
            question_ids.append(word2idx.get(word,0))
            max_word_len_ques = max(max_word_len_ques,len(word))
        for col_name in qa_list[i]['cols']:
            for word in word_tokenize(col_name):
                max_word_len_col = max(max_word_len_col,len(word))
                col_ids.append(word2idx.get(word,0))
        for row_idx in range(len(qa_list[i]['rows'])): 
            row_entry_ids = []
            for entry in qa_list[i]['rows'][row_idx]:
                for word in word_tokenize(entry):
                    row_entry_ids.append(word2idx.get(word,0))
                    max_word_len_row = max(max_word_len_row,len(word))
                max_row_len = max(max_row_len,len(row_entry_ids))
            row_ids.append(row_entry_ids)
        context_ids_dict['question'] = question_ids
        context_ids_dict['cols'] = col_ids
        context_ids_dict['rows'] = row_ids
        context_ids_dict['max_word_len_col'] = max_word_len_col
        context_ids_dict['max_word_len_ques'] = max_word_len_ques
        context_ids_dict['label_col'] = qa_list[i]['label_col']
        context_ids_dict['label_row'] = qa_list[i]['label_row']
        context_ids_dict['qid'] = qa_list[i]['qid']
        context_ids_dict['indx_col'] = qid_idx_col[qa_list[i]['qid']]
        context_ids_dict['max_word_len_row'] = max_word_len_row
        context_ids_dict['max_row_len'] = max_row_len
        context_ids.append(context_ids_dict)
    
    return context_ids



def test_text_to_ids(qa_list, word2idx,qid_idx_col):
    nltk.download('punkt')
    context_ids = []
    num_questions = len(qa_list)
    for i in range(num_questions):
        context_ids_dict = {}
        question = word_tokenize(qa_list[i]['question'])
        question_ids = []
        col_ids = []
        row_ids = []
        max_word_len_col = 0
        max_word_len_ques = 0
        max_word_len_row = 0
        max_row_len = 0
        for word in question:
            question_ids.append(word2idx.get(word,0))
            max_word_len_ques = max(max_word_len_ques,len(word))
        for col_name in qa_list[i]['cols']:
            for word in word_tokenize(col_name):
                max_word_len_col = max(max_word_len_col,len(word))
                col_ids.append(word2idx.get(word,0))
        for row_idx in range(len(qa_list[i]['rows'])):
            row_entry_ids = []
            for entry in qa_list[i]['rows'][row_idx]:
                for word in word_tokenize(entry):
                    row_entry_ids.append(word2idx.get(word,0))
                    max_word_len_row = max(max_word_len_row,len(word))
                max_row_len = max(max_row_len,len(row_entry_ids))
            row_ids.append(row_entry_ids)
        context_ids_dict['question'] = question_ids
        context_ids_dict['cols'] = col_ids
        context_ids_dict['rows'] = row_ids
        context_ids_dict['max_word_len_col'] = max_word_len_col
        context_ids_dict['max_word_len_ques'] = max_word_len_ques
        context_ids_dict['qid'] = qa_list[i]['qid']
        context_ids_dict['indx_col'] = qid_idx_col[qa_list[i]['qid']]
        context_ids_dict['max_word_len_row'] = max_word_len_row
        context_ids_dict['max_row_len'] = max_row_len
        context_ids.append(context_ids_dict)
    
    return context_ids

def create_train_col_dataset_list(qa_context_ids):
    qa_col_ids_list = []
    for i in range(len(qa_context_ids)):
        qa_col_ids_dict = {}
        qa_col_ids_dict ['question'] = qa_context_ids[i]['question']
        qa_col_ids_dict ['cols'] = qa_context_ids[i]['cols']
        qa_col_ids_dict ['max_word_len_col'] = qa_context_ids[i]['max_word_len_col']
        qa_col_ids_dict ['max_word_len_ques'] = qa_context_ids[i]['max_word_len_ques']
        qa_col_ids_dict ['label_col'] = qa_context_ids[i]['label_col']
        qa_col_ids_dict ['qid'] = qa_context_ids[i]['qid']
        qa_col_ids_dict ['indx_col'] = qa_context_ids[i]['indx_col']
        
        qa_col_ids_list.append(qa_col_ids_dict)
        
    return qa_col_ids_list


def create_test_col_dataset_list(qa_context_ids):
    qa_col_ids_list = []
    for i in range(len(qa_context_ids)):
        qa_col_ids_dict = {}
        qa_col_ids_dict ['question'] = qa_context_ids[i]['question']
        qa_col_ids_dict ['cols'] = qa_context_ids[i]['cols']
        qa_col_ids_dict ['max_word_len_col'] = qa_context_ids[i]['max_word_len_col']
        qa_col_ids_dict ['max_word_len_ques'] = qa_context_ids[i]['max_word_len_ques']
        qa_col_ids_dict ['qid'] = qa_context_ids[i]['qid']
        qa_col_ids_dict ['indx_col'] = qa_context_ids[i]['indx_col']
        qa_col_ids_list.append(qa_col_ids_dict)
        
    return qa_col_ids_list

class Row_Train_Dataset:
    
    def __init__(self, data,qid_neg_row,batch_size,char2idx,idx2word,k):
        random.shuffle(data)
        self.batch_size = batch_size
        data = [data[i:i+self.batch_size] for i in range(0, len(data), self.batch_size)]
        self.data = data
        self.qid_neg_row = qid_neg_row
        self.idx2word = idx2word
        self.char2idx = char2idx
        self.num_neg_samples = k
        
        
    def __len__(self):
        return len(self.data)
    
    def make_char_vector(self, max_sent_len, max_word_len, sentence):
        
        char_vec = torch.ones(max_sent_len, max_word_len).type(torch.LongTensor)
        
        for i, wordidx in enumerate(sentence):
            for j, ch in enumerate(self.idx2word[wordidx]):
                char_vec[i][j] = self.char2idx.get(ch, 0)
        
        return char_vec 
    
    def negative_sampler(self,negative_rows,num_samples):
        if(len(negative_rows) == 0):
            return [[[1],1]]*num_samples
        elif len(negative_rows)<num_samples:
            return random.choices(negative_rows,k = num_samples)
        else:
            return random.sample(negative_rows,k = num_samples)
        
    

    def __iter__(self):
        for batch in self.data:
            max_row_len = 0
            max_ques_len = 0
            max_word_len_row = 5
            max_word_len_ques = 5
            max_neg_row_len = 1
            max_neg_word_len = 5
            neg_rows = []
            neg_question = []
            for pos_row_ques_dict in batch:
                max_row_len = max(max_row_len,len(pos_row_ques_dict['row']))
                max_ques_len = max(max_ques_len,len(pos_row_ques_dict['question']))
                max_word_len_row = max(max_word_len_row,pos_row_ques_dict['max_word_len_row'])
                max_word_len_ques = max(max_word_len_ques,pos_row_ques_dict['max_word_len_ques'])
                if pos_row_ques_dict['qid'] in self.qid_neg_row:
                    neg_sampled_rows = self.negative_sampler(self.qid_neg_row.get(pos_row_ques_dict['qid'],[]),self.num_neg_samples)
                else:
                    neg_sampled_rows = self.negative_sampler([],self.num_neg_samples)
                for i in range(len(neg_sampled_rows)):
                    neg_rows.append(neg_sampled_rows[i][0])
                    neg_question.append(pos_row_ques_dict['question'])
                    max_neg_row_len = max(max_neg_row_len,len(neg_sampled_rows[i][0]))
                    max_neg_word_len = max(max_neg_word_len,neg_sampled_rows[i][1])
            
            padded_pos_row = torch.LongTensor(len(batch), max_row_len).fill_(1)
            padded_pos_ques = torch.LongTensor(len(batch), max_ques_len).fill_(1) 
            char_pos_row = torch.ones(len(batch), max_row_len, max_word_len_row).type(torch.LongTensor)
            char_pos_ques = torch.ones(len(batch), max_ques_len, max_word_len_ques).type(torch.LongTensor)        
            padded_neg_row = torch.LongTensor(len(neg_rows), max_neg_row_len).fill_(1)
            padded_neg_ques = torch.LongTensor(len(neg_rows), max_ques_len).fill_(1) 
            char_neg_row = torch.ones(len(neg_rows), max_neg_row_len, max_neg_word_len).type(torch.LongTensor)
            char_neg_ques = torch.ones(len(neg_rows), max_ques_len, max_word_len_ques).type(torch.LongTensor)
            
            for i in range(len(batch)):
                padded_pos_row[i,:len(batch[i]['row'])] = torch.LongTensor(batch[i]['row'])
                padded_pos_ques[i,:len(batch[i]['question'])] = torch.LongTensor(batch[i]['question'])
                char_pos_row[i] = self.make_char_vector(max_row_len, max_word_len_row, batch[i]['row'])
                char_pos_ques[i] = self.make_char_vector(max_ques_len, max_word_len_ques, batch[i]['question'])
                
            for i in range(len(neg_rows)):
                padded_neg_row[i,:len(neg_rows[i])] = torch.LongTensor(neg_rows[i])
                padded_neg_ques[i,:len(neg_question[i])] = torch.LongTensor(neg_question[i])
                char_neg_row[i] = self.make_char_vector(max_neg_row_len, max_neg_word_len,neg_rows[i] )
                char_neg_ques[i] = self.make_char_vector(max_ques_len, max_word_len_ques, neg_question[i])
                
            yield (padded_pos_row,padded_pos_ques,char_pos_row,char_pos_ques,padded_neg_row,padded_neg_ques,char_neg_row,char_neg_ques)


class Row_Test_Dataset:
    
    def __init__(self, data,batch_size,char2idx,idx2word):
        self.batch_size = batch_size
        data = [data[i:i+self.batch_size] for i in range(0, len(data), self.batch_size)]
        self.data = data
        self.idx2word = idx2word
        self.char2idx = char2idx
        
        
        
    def __len__(self):
        return len(self.data)
    
    def make_char_vector(self, max_sent_len, max_word_len, sentence):
        
        char_vec = torch.ones(max_sent_len, max_word_len).type(torch.LongTensor)
        
        for i, wordidx in enumerate(sentence):
            for j, ch in enumerate(self.idx2word[wordidx]):
                char_vec[i][j] = self.char2idx.get(ch, 0)
        
        return char_vec 
        
    

    def __iter__(self):
        for batch in self.data:
            qid = []
            max_row_len = 0
            max_ques_len = 0
            max_word_len_row = 5
            max_word_len_ques = 5
            for pos_row_ques_dict in batch:
                max_row_len = max(max_row_len,len(pos_row_ques_dict['row']))
                max_ques_len = max(max_ques_len,len(pos_row_ques_dict['question']))
                max_word_len_row = max(max_word_len_row,pos_row_ques_dict['max_word_len_row'])
                max_word_len_ques = max(max_word_len_ques,pos_row_ques_dict['max_word_len_ques'])
                #print(pos_row_ques_dict['qid'])
                qid.append(pos_row_ques_dict['qid'])
    
            
            padded_pos_row = torch.LongTensor(len(batch), max_row_len).fill_(1)
            padded_pos_ques = torch.LongTensor(len(batch), max_ques_len).fill_(1) 
            char_pos_row = torch.ones(len(batch), max_row_len, max_word_len_row).type(torch.LongTensor)
            char_pos_ques = torch.ones(len(batch), max_ques_len, max_word_len_ques).type(torch.LongTensor)        

            for i in range(len(batch)):
                padded_pos_row[i,:len(batch[i]['row'])] = torch.LongTensor(batch[i]['row'])
                padded_pos_ques[i,:len(batch[i]['question'])] = torch.LongTensor(batch[i]['question'])
                char_pos_row[i] = self.make_char_vector(max_row_len, max_word_len_row, batch[i]['row'])
                char_pos_ques[i] = self.make_char_vector(max_ques_len, max_word_len_ques, batch[i]['question'])
                
            yield (padded_pos_row,padded_pos_ques,char_pos_row,char_pos_ques,qid)


class Col_Train_Dataset:
    
    def __init__(self, data, batch_size,char2idx,idx2word):
        random.shuffle(data)
        self.batch_size = batch_size
        data = [data[i:i+self.batch_size] for i in range(0, len(data), self.batch_size)]
        self.data = data
        self.idx2word = idx2word
        self.char2idx = char2idx
        
        
    def __len__(self):
        return len(self.data)
    
    def make_char_vector(self, max_sent_len, max_word_len, sentence):
        
        char_vec = torch.ones(max_sent_len, max_word_len).type(torch.LongTensor)
        
        for i, wordidx in enumerate(sentence):
            for j, ch in enumerate(self.idx2word[wordidx]):
                char_vec[i][j] = self.char2idx.get(ch, 0)
        
        return char_vec    
    

    def __iter__(self):
        for batch in self.data:
            max_col_len = 0
            max_ques_len = 0
            max_word_len_col = 5
            max_word_len_ques = 5
            col_label = []
            qid = []
            for context_ids_dict in batch:
                max_col_len = max(max_col_len,len(context_ids_dict['cols']))
                max_ques_len = max(max_ques_len,len(context_ids_dict['question']))
                max_word_len_col = max(max_word_len_col,context_ids_dict['max_word_len_col'])
                max_word_len_ques = max(max_word_len_ques,context_ids_dict['max_word_len_ques'])
                                   
            padded_col = torch.LongTensor(len(batch), max_col_len).fill_(1)
            padded_ques = torch.LongTensor(len(batch), max_ques_len).fill_(1) 
            char_col = torch.ones(len(batch), max_col_len, max_word_len_col).type(torch.LongTensor)
            char_ques = torch.ones(len(batch), max_ques_len, max_word_len_ques).type(torch.LongTensor)                 
        
            for i in range(len(batch)):
                padded_col[i, :len(batch[i]['cols'])] = torch.LongTensor(batch[i]['cols'])
                padded_ques[i, :len(batch[i]['question'])] = torch.LongTensor(batch[i]['question'])
                char_col[i] = self.make_char_vector(max_col_len, max_word_len_col, batch[i]['cols'])
                char_ques[i] = self.make_char_vector(max_ques_len, max_word_len_ques, batch[i]['question'])
                col_label.append(batch[i]['label_col'])
                qid.append(batch[i]['qid'])
            yield (padded_col, padded_ques, char_col, char_ques, col_label,qid)


class Col_Test_Dataset:
    
    def __init__(self, data, batch_size,char2idx,idx2word):
        
        self.batch_size = batch_size
        data = [data[i:i+self.batch_size] for i in range(0, len(data), self.batch_size)]
        self.data = data
        self.idx2word = idx2word
        self.char2idx = char2idx
        
        
    def __len__(self):
        return len(self.data)
    
    def make_char_vector(self, max_sent_len, max_word_len, sentence):
        
        char_vec = torch.ones(max_sent_len, max_word_len).type(torch.LongTensor)
        
        for i, wordidx in enumerate(sentence):
            for j, ch in enumerate(self.idx2word[wordidx]):
                char_vec[i][j] = self.char2idx.get(ch, 0)
        
        return char_vec    
    

    def __iter__(self):
        for batch in self.data:
            max_col_len = 0
            max_ques_len = 0
            max_word_len_col = 5
            max_word_len_ques = 5
            qid = []
            for context_ids_dict in batch:
                max_col_len = max(max_col_len,len(context_ids_dict['cols']))
                max_ques_len = max(max_ques_len,len(context_ids_dict['question']))
                max_word_len_col = max(max_word_len_col,context_ids_dict['max_word_len_col'])
                max_word_len_ques = max(max_word_len_ques,context_ids_dict['max_word_len_ques'])
                                   
            padded_col = torch.LongTensor(len(batch), max_col_len).fill_(1)
            padded_ques = torch.LongTensor(len(batch), max_ques_len).fill_(1) 
            char_col = torch.ones(len(batch), max_col_len, max_word_len_col).type(torch.LongTensor)
            char_ques = torch.ones(len(batch), max_ques_len, max_word_len_ques).type(torch.LongTensor)                 
        
            for i in range(len(batch)):
                padded_col[i, :len(batch[i]['cols'])] = torch.LongTensor(batch[i]['cols'])
                padded_ques[i, :len(batch[i]['question'])] = torch.LongTensor(batch[i]['question'])
                char_col[i] = self.make_char_vector(max_col_len, max_word_len_col, batch[i]['cols'])
                char_ques[i] = self.make_char_vector(max_ques_len, max_word_len_ques, batch[i]['question'])
                qid.append(batch[i]['qid'])
            yield (padded_col, padded_ques, char_col, char_ques,qid)



def get_pretrained_embed(gloveembeddings_index,embed_size,word2idx) : 
    glove_embeds = np.zeros((len(word2idx), embed_size))

    for word in word2idx:
        if(word in gloveembeddings_index):
            glove_embeds[word2idx[word]] = gloveembeddings_index[word]
        else:
            glove_embeds[word2idx[word]] = np.random.randn(embed_size) #OOV

    return torch.Tensor(glove_embeds)

class saved_model:
    def __init__(self,word2idx,idx2word,char_vocab,char2idx,model_col,model_row):
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.char_vocab = char_vocab
        self.char2idx = char2idx
        self.model_col = model_col
        self.model_row = model_row












