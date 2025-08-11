import torch
import random
import json
import re
import numpy as np
from chatbot import NeuralNet, bag_of_words, tokenize
from peso_seco import NeuralNetwork

device = torch.device('cpu')

with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

data = torch.load('chatbot_data.pth')
input_size = data['input_size']
hidden_size = data['hidden_size']
output_size = data['output_size']
all_words = data["all_words"]
tags = data['tags']

model_chat = NeuralNet(input_size, hidden_size, output_size)
model_chat.load_state_dict(data['model_state'])
model_chat.eval()

model_umidity = NeuralNetwork()
umidity_data = torch.load('umidity_data.pth')
model_umidity.load_state_dict(umidity_data)
model_umidity.eval()

# Função para extrair números do texto
def extrair_umidade_peso(texto):
    # pega números (aceita inteiros ou decimais)
    numeros = re.findall(r"[-+]?\d*\.\d+|\d+", texto.replace(",", "."))
    if len(numeros) >= 2:
        umidade = float(numeros[0])
        peso_umido = float(numeros[1])
        return umidade, peso_umido
    return None, None

# Loop do chatbot
print("Chatbot iniciado. Digite 'sair' para encerrar.")
while True:
    frase = input("Você: ")
    if frase.lower() in ["sair", "quit", "exit", "tchau"]:
        print("Bot: Até mais!")
        break

    # transformar frase em bag_of_words e predizer intenção
    X = bag_of_words(tokenize(frase), all_words)
    X = torch.from_numpy(X).float().unsqueeze(0) # shape (1, input_size)

    with torch.no_grad():
        outputs = model_chat(X)
        probs = torch.softmax(outputs, dim=1)
        prob, predicted = torch.max(probs, dim=1)
        tag = tags[predicted.item()]

    if prob.item() > 0.70:
        #procura a intent correspondente em intens.json
        for intent in intents["intents"]:
            if intent['tag'] == tag:
                if tag == "peso_seco":
                    um, pu = extrair_umidade_peso(frase)
                    if um is None or pu is None:
                        # Se não extraiu, pede mais info
                        print("Bot:", random.choice(intent["responses"]))
                    else:
                        #prepara input para o modelo de regressão
                        entrada = np.array([[um, pu]], dtype=np.float32)
                        entrada_t = torch.from_numpy(entrada).float()

                        with torch.no_grad():
                            pred = model_umidity(entrada_t) # shape (1,1)
                        #se for (1,1) pega item
                        peso_seco = float(pred.squeeze().item())
                        print(f"Bot: O peso seco estimado é {peso_seco:.2f}")
                else:
                    print("Bot:", random.choice(intent['responses']))
                break
    else:
        print("Bot: Não entendi. Pode reformular?")
