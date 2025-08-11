import torch
import random
import json
import re
import nltk
import numpy as np
from chatbot import NeuralNet, bag_of_words, tokenize, stem

device = torch.device('cpu')

with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

data = torch.load('chatbot_data.pth')
input_size = data['input_size']
hidden_size = data['hidden_size']
output_size = data['output_size']
all_words = data["all_words"]
tags = data['tags']

model = NeuralNet(input_size, hidden_size, output_size)
model.load_state_dict(data['model_state'])
model.eval()

