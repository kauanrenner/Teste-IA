import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd

train_sheet = pd.read_excel("C:/Users/Krenn/OneDrive/Documentos/dados.xlsx")
test_sheet = pd.read_excel("C:/Users/Krenn/OneDrive/Documentos/teste_dados.xlsx")

train_features = train_sheet.iloc[:, :-1]
train_labels = train_sheet.iloc[:, -1]

test_features = test_sheet.iloc[:, :-1]
test_labels = test_sheet.iloc[:, -1]

trainfeatures_tensor = torch.tensor(train_features.values, dtype=torch.float32)
trainlabels_tensor = torch.tensor(train_labels.values, dtype=torch.float32).view(-1, 1)

testfeatures_tensor = torch.tensor(test_features.values, dtype=torch.float32)
testlabels_tensor = torch.tensor(test_labels.values, dtype=torch.float32).view(-1,1)

print("Train Features shape:", trainfeatures_tensor.shape)
print('Train Labels shape:', trainlabels_tensor.shape)
print("Test Features shape:", testfeatures_tensor.shape)
print("Test labels shape:", testlabels_tensor.shape)

batch_size = 32

train_dataset = TensorDataset(trainfeatures_tensor, trainlabels_tensor)
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = TensorDataset(testfeatures_tensor, testlabels_tensor)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

for X, y in train_dataloader:
    print(f"Shape of X: {X.shape}")
    print(f'Shape of y: {y.shape}')
    break

device = 'cpu'

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits
    
model = NeuralNetwork().to(device)
print(model)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")

def test(dataloader, model, loss_fn):
    print("Testing model...")
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss= 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
    test_loss /= num_batches
    print(f"Avg MSE: {test_loss:>8f}, RMSE: {test_loss**0.5:>8f}\n")

epochs = 15
for t in range(epochs):
    print(f"Epoch {t+1}\n---------------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)

novo = [
    [1.74, 60.02],
    [0.61, 60.00],
    [0.9, 60.05]
]
novo_t = torch.tensor(novo, dtype=torch.float32)
with torch.no_grad():
    pred = model(novo_t)
    for i, valor in enumerate(pred):
        print(f"Amostra {i}: {valor.item():.2f}")
