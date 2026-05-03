import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import random

# ==================== CONFIGURAÇÃO ====================
CLASSE_MAPEAMENTO = {
    0: "Tem jogo (ninguém venceu, ainda há casas vazias)",
    1: "X venceu",
    2: "O venceu",
    3: "Empate (tabuleiro cheio, ninguém venceu)"
}

random.seed(42)
np.random.seed(42)

# Função para verificar vitória
def check_win(board):
    """Verifica se alguém venceu no tabuleiro"""
    lines = [
        [0,1,2], [3,4,5], [6,7,8],  # linhas
        [0,3,6], [1,4,7], [2,5,8],  # colunas
        [0,4,8], [2,4,6]            # diagonais
    ]
    for line in lines:
        s = sum(board[i] for i in line)
        if s == 3:
            return 1  # X venceu
        elif s == -3:
            return 2  # O venceu
    return 0  # nenhum venceu

# Classificar estado do jogo
def classificar_estado(board):
    """Classifica o estado do jogo em uma das 4 classes"""
    win = check_win(board)
    has_blank = 0 in board
    
    if win == 1:
        return 1  # X venceu
    elif win == 2:
        return 2  # O venceu
    elif not has_blank:
        return 3  # Empate (tabuleiro cheio)
    else:
        return 0  # Tem jogo (ninguém venceu e ainda há casas)

# Gerar casos sintéticos de "Tem jogo"
def gerar_casos_tem_jogo(num_casos=200):
    """Gera casos sintéticos de estados intermediários do jogo"""
    casos = []
    tentativas = 0
    max_tentativas = num_casos * 10
    
    while len(casos) < num_casos and tentativas < max_tentativas:
        tentativas += 1
        
        # Gerar um tabuleiro aleatório
        board = [random.choice([0, 1, -1]) for _ in range(9)]
        
        # Verificar se é um estado válido de "Tem jogo"
        if check_win(board) == 0 and 0 in board:  # Ninguém venceu e há casas vazias
            casos.append(board)
    
    return casos

# Gerar casos sintéticos de "Empate"
def gerar_casos_empate(num_casos=200):
    """Gera casos sintéticos de empate (tabuleiro cheio, ninguém venceu)"""
    casos = []
    tentativas = 0
    max_tentativas = num_casos * 50  # Aumentar tentativas
    
    while len(casos) < num_casos and tentativas < max_tentativas:
        tentativas += 1
        
        # Estratégia: garantir que os 9 espaços tenham X ou O
        # com número similar para não haver padrão vencedor
        x_count = random.randint(4, 5)
        o_count = 9 - x_count
        
        # Criar lista com x's e o's
        board_list = [1] * x_count + [-1] * o_count
        random.shuffle(board_list)
        board = board_list
        
        # Verificar se é um estado válido de empate (ninguém venceu)
        if check_win(board) == 0 and 0 not in board:  # Ninguém venceu e tabuleiro cheio
            if board not in casos:  # Evitar duplicatas
                casos.append(board)
    
    return casos

print("=" * 70)
print("LIMPEZA E PROCESSAMENTO DO DATASET - TIC TAC TOE")
print("=" * 70)

# Carregar dataset original
print("\n[1] Carregando dataset original...")
data_path = 'tic-tac-toe.data'
df = pd.read_csv(data_path, header=None)
print(f"    Total de registros: {len(df)}")

# Mapear posições: x=1, o=-1, b=0
print("\n[2] Mapeando valores: x→1, o→-1, b→0")
mapping = {'x': 1, 'o': -1, 'b': 0}
df_features = df.iloc[:, :9].apply(lambda x: x.map(mapping))

# Classificar em 4 classes
print("\n[3] Reclassificando em 4 classes:")
print("    Classe 0: Tem jogo (ninguém venceu, há casas vazias)")
print("    Classe 1: X venceu")
print("    Classe 2: O venceu")
print("    Classe 3: Empate (tabuleiro cheio)")

new_data = []
for idx, row in df_features.iterrows():
    board = row.values.tolist()
    label = classificar_estado(board)
    new_data.append(board + [label])

# GERAR CASOS SINTÉTICOS DE "TEM JOGO"
print("\n[3.1] Gerando casos sintéticos de 'Tem jogo'...")
print("      (Dataset original não possui estados intermediários)")
casos_tem_jogo = gerar_casos_tem_jogo(250)
print(f"      ✓ {len(casos_tem_jogo)} casos sintéticos gerados")
for board in casos_tem_jogo:
    new_data.append(board + [0])  # Classe 0 = Tem jogo

# GERAR CASOS SINTÉTICOS DE "EMPATE"
print("\n[3.2] Gerando casos sintéticos de 'Empate'...")
print("      (Dataset original possui apenas 16 empates)")
casos_empate = gerar_casos_empate(32)  # Apenas 32 casos adicionais
print(f"      ✓ {len(casos_empate)} casos sintéticos gerados")
for board in casos_empate:
    new_data.append(board + [3])  # Classe 3 = Empate

# Criar novo DataFrame com nomes de variáveis contendo "32"
new_df = pd.DataFrame(new_data, columns=[f'pos_32_{i}' for i in range(9)] + ['class'])

# Verificar distribuição
print("\n[4] Distribuição de classes antes do balanceamento:")
class_dist = new_df['class'].value_counts().sort_index()
for cls, count in class_dist.items():
    print(f"    Classe {cls} ({CLASSE_MAPEAMENTO[cls]}): {count} amostras")

# Balancear: 200 amostras por classe (ou menos se não houver)
print("\n[5] Balanceando dataset (200 amostras por classe)...")
balanced_list = []
for cls in [0, 1, 2, 3]:
    cls_df = new_df[new_df['class'] == cls]
    sample_size = min(200, len(cls_df))
    if len(cls_df) >= 200:
        balanced_list.append(cls_df.sample(200, random_state=42))
        print(f"    Classe {cls}: 200 amostras selecionadas")
    else:
        balanced_list.append(cls_df)
        print(f"    Classe {cls}: {len(cls_df)} amostras (todas usadas)")

balanced_df = pd.concat(balanced_list, ignore_index=True)

# Salvar dataset balanceado
print("\n[6] Salvando dataset balanceado...")
balanced_df.to_csv('tic-tac-toe_balanced.csv', index=False)
print(f"    ✓ Arquivo: tic-tac-toe_balanced.csv")
print(f"    Total de amostras: {len(balanced_df)}")

# Dividir em treino (70%), validação (15%), teste (15%)
print("\n[7] Dividindo dataset em treino/validação/teste...")
X = balanced_df.iloc[:, :9]
y = balanced_df['class']

# Primeiro: treino (70%) e temp (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Segundo: temp dividido em validação (50% de 30% = 15%) e teste (15%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# Criar DataFrames com labels
train_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
val_df = pd.concat([X_val.reset_index(drop=True), y_val.reset_index(drop=True)], axis=1)
test_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

# Salvar arquivos
train_df.to_csv('train_32.csv', index=False)
val_df.to_csv('validation_32.csv', index=False)
test_df.to_csv('test_32.csv', index=False)

print(f"    ✓ Treino: {len(train_df)} amostras (train_32.csv)")
print(f"    ✓ Validação: {len(val_df)} amostras (validation_32.csv)")
print(f"    ✓ Teste: {len(test_df)} amostras (test_32.csv)")

# Mostrar distribuição final
print("\n[8] Distribuição final de classes:")
for split_name, split_df in [("Treino", train_df), ("Validação", val_df), ("Teste", test_df)]:
    print(f"\n    {split_name}:")
    for cls in range(4):
        count = (split_df['class'] == cls).sum()
        print(f"        Classe {cls}: {count} amostras")

print("\n" + "=" * 70)
print("✓ PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 70)