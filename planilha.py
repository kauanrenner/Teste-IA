import pandas as pd
import random

data_test = {
    "UMIDADE": [],
    "PESO UMIDO": [],
    "PESO SECO": []
}

data_train = {
    "UMIDADE": [],
    "PESO UMIDO": [],
    "PESO SECO": []
}

def criarPlanilha(dicionario):
    for i in range(20000):
        dicionario['UMIDADE'].append(round(random.uniform(0.3, 1.90), 2))
        dicionario['PESO UMIDO'].append(round(random.uniform(60.00, 60.10), 2))
        dicionario['PESO SECO'].append(round(dicionario['PESO UMIDO'][i] / (1 + dicionario['UMIDADE'][i]/100), 2))

criarPlanilha(data_test)
criarPlanilha(data_train)

train_df = pd.DataFrame(data_train)
test_df = pd.DataFrame(data_test)

train_df.to_excel('train_data.xlsx', index=False)
test_df.to_excel('test_data.xlsx', index=False)
