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
import torch.nn as nn
import torch.nn.functional as F
from custom_data_preprocessing import *


class CharacterEmbeddingLayer(nn.Module):
    
    def __init__(self, char_vocab_dim, char_emb_dim, num_output_channels, kernel_size):
        
        super().__init__()
        
        self.char_emb_dim = char_emb_dim
        
        self.char_embedding = nn.Embedding(char_vocab_dim, char_emb_dim, padding_idx=1)
        
        self.char_convolution = nn.Conv2d(in_channels=1, out_channels=num_output_channels, kernel_size=kernel_size)
        
        self.relu = nn.ReLU()
    
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        
        batch_size = x.shape[0]
        x = self.dropout(self.char_embedding(x))
        x = x.permute(0,1,3,2)
        x = x.view(-1, self.char_emb_dim, x.shape[3])
        x = x.unsqueeze(1)
        x = self.relu(self.char_convolution(x)) 
        x = x.squeeze(dim=2)        
        x = F.max_pool1d(x, x.shape[2]).squeeze(dim=2)
        x = x.view(batch_size, -1, x.shape[-1])
        return x        

class HighwayNetwork(nn.Module):
    
    def __init__(self, input_dim, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.flow_layer = nn.ModuleList([nn.Linear(input_dim, input_dim) for _ in range(num_layers)])
        self.gate_layer = nn.ModuleList([nn.Linear(input_dim, input_dim) for _ in range(num_layers)])
        
    def forward(self, x):
        for i in range(self.num_layers):
            flow_value = F.relu(self.flow_layer[i](x))
            gate_value = torch.sigmoid(self.gate_layer[i](x))
            x = gate_value * flow_value + (1-gate_value) * x
        return x

class ContextualEmbeddingLayer(nn.Module):
    
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.highway_net = HighwayNetwork(input_dim)
        
    def forward(self, x):
        highway_out = self.highway_net(x)
        outputs, _ = self.lstm(highway_out)
        return outputs


class ColBiDAF(nn.Module):
    
    def __init__(self, char_vocab_dim, emb_dim, char_emb_dim, num_output_channels, 
                 kernel_size, ctx_hidden_dim,PRETRAINED_EMB_FILE,word_embd_dim,word2idx,device):
        super().__init__()
        
        self.device = device
        self.word_embedding = self.get_glove_embedding(PRETRAINED_EMB_FILE,word_embd_dim,word2idx)
        self.character_embedding = CharacterEmbeddingLayer(char_vocab_dim, char_emb_dim,num_output_channels, kernel_size)
        self.contextual_embedding = ContextualEmbeddingLayer(2*emb_dim, ctx_hidden_dim)
        self.dropout = nn.Dropout()
        self.similarity_weight = nn.Linear(emb_dim*6, 1, bias=False)
        self.modeling_lstm = nn.LSTM(emb_dim*8, emb_dim, bidirectional=True, num_layers=2, batch_first=True, dropout=0.2)
        
        self.classifier = nn.Linear(10*emb_dim, 1, bias=False)
    
    def get_glove_embedding(self,PRETRAINED_EMB_FILE,word_embd_dim,word2idx):
        pretrained_embed = get_pretrained_embed(PRETRAINED_EMB_FILE,word_embd_dim,word2idx)
        embedding = nn.Embedding.from_pretrained(pretrained_embed.to(self.device),freeze=False)
        return embedding
        
    def forward(self, ctx, ques, char_ctx, char_ques):
        ctx_len = ctx.shape[1]
        ques_len = ques.shape[1]
        ctx_word_embed = self.word_embedding(ctx)
        ques_word_embed = self.word_embedding(ques)
        ctx_char_embed = self.character_embedding(char_ctx)
        ques_char_embed = self.character_embedding(char_ques)
        ctx_contextual_inp = torch.cat([ctx_word_embed, ctx_char_embed],dim=2)
        ques_contextual_inp = torch.cat([ques_word_embed, ques_char_embed],dim=2)
        ctx_contextual_emb = self.contextual_embedding(ctx_contextual_inp)
        ques_contextual_emb = self.contextual_embedding(ques_contextual_inp)
        ctx_ = ctx_contextual_emb.unsqueeze(2).repeat(1,1,ques_len,1)
        ques_ = ques_contextual_emb.unsqueeze(1).repeat(1,ctx_len,1,1)
        elementwise_prod = torch.mul(ctx_, ques_)
        alpha = torch.cat([ctx_, ques_, elementwise_prod], dim=3)
        similarity_matrix = self.similarity_weight(alpha).view(-1, ctx_len, ques_len)
        a = F.softmax(similarity_matrix, dim=-1)
        c2q = torch.bmm(a, ques_contextual_emb)
        b = F.softmax(torch.max(similarity_matrix,2)[0], dim=-1)
        b = b.unsqueeze(1)
        q2c = torch.bmm(b, ctx_contextual_emb)
        q2c = q2c.repeat(1, ctx_len, 1)
        G = torch.cat([ctx_contextual_emb, c2q, torch.mul(ctx_contextual_emb,c2q), torch.mul(ctx_contextual_emb, q2c)], dim=2)
        M, _ = self.modeling_lstm(G)
        output = self.classifier(torch.cat([G,M], dim=2))
        output = output.squeeze()
    
        return output

class BinaryClassifier(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super(BinaryClassifier, self).__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)  
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x,_ = torch.max(x, dim=1, keepdim=False)  
        x = torch.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        x = x.squeeze(dim=1)
        return x

class RowBiDAF(nn.Module):
    
    def __init__(self, char_vocab_dim, emb_dim, char_emb_dim, num_output_channels, 
                 kernel_size, ctx_hidden_dim,PRETRAINED_EMB_FILE,word_embd_dim,word2idx,binary_emb_dim,binary_hidden_dim,device):
        super().__init__()
        self.device = device
        self.word_embedding = self.get_glove_embedding(PRETRAINED_EMB_FILE,word_embd_dim,word2idx)
        self.character_embedding = CharacterEmbeddingLayer(char_vocab_dim, char_emb_dim, num_output_channels, kernel_size)
        self.contextual_embedding = ContextualEmbeddingLayer(2*emb_dim, ctx_hidden_dim)
        self.dropout = nn.Dropout()
        self.similarity_weight = nn.Linear(emb_dim*6, 1, bias=False)
        self.modeling_lstm = nn.LSTM(emb_dim*8, emb_dim, bidirectional=True, num_layers=2, batch_first=True, dropout=0.2)
        self.classifier = BinaryClassifier(binary_emb_dim,binary_hidden_dim)
    
    def get_glove_embedding(self,PRETRAINED_EMB_FILE,word_embd_dim,word2idx):
        pretrained_embed = get_pretrained_embed(PRETRAINED_EMB_FILE,word_embd_dim,word2idx)
        embedding = nn.Embedding.from_pretrained(pretrained_embed.to(self.device),freeze=False)
        return embedding
        
    def forward(self, ctx, ques, char_ctx, char_ques):
        ctx_len = ctx.shape[1]
        ques_len = ques.shape[1]
        ctx_word_embed = self.word_embedding(ctx)
        ques_word_embed = self.word_embedding(ques)
        ctx_char_embed = self.character_embedding(char_ctx)
        ques_char_embed = self.character_embedding(char_ques)
        ctx_contextual_inp = torch.cat([ctx_word_embed, ctx_char_embed],dim=2)
        ques_contextual_inp = torch.cat([ques_word_embed, ques_char_embed],dim=2)
        ctx_contextual_emb = self.contextual_embedding(ctx_contextual_inp)
        ques_contextual_emb = self.contextual_embedding(ques_contextual_inp)
        ctx_ = ctx_contextual_emb.unsqueeze(2).repeat(1,1,ques_len,1)
        ques_ = ques_contextual_emb.unsqueeze(1).repeat(1,ctx_len,1,1)
        elementwise_prod = torch.mul(ctx_, ques_)
        alpha = torch.cat([ctx_, ques_, elementwise_prod], dim=3)
        similarity_matrix = self.similarity_weight(alpha).view(-1, ctx_len, ques_len)
        a = F.softmax(similarity_matrix, dim=-1)
        c2q = torch.bmm(a, ques_contextual_emb)
        b = F.softmax(torch.max(similarity_matrix,2)[0], dim=-1)
        b = b.unsqueeze(1)
        q2c = torch.bmm(b, ctx_contextual_emb)
        q2c = q2c.repeat(1, ctx_len, 1)
        G = torch.cat([ctx_contextual_emb, c2q, torch.mul(ctx_contextual_emb,c2q), torch.mul(ctx_contextual_emb, q2c)], dim=2)
        M, _ = self.modeling_lstm(G)
        output = self.classifier(torch.cat([G,M], dim=2))
        return output


