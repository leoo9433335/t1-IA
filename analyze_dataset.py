import pandas as pd

df = pd.read_csv("tic-tac-toe.data", header=None)
print("Dataset original:")
print(df.iloc[:, 9].value_counts())
print(f"Total: {len(df)}")

mapping = {"x": 1, "o": -1, "b": 0}
features = df.iloc[:, :9].apply(lambda c: c.map(mapping))


def check_win(b):
    linhas = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],
        [0, 3, 6], [1, 4, 7], [2, 5, 8],
        [0, 4, 8], [2, 4, 6],
    ]
    for line in linhas:
        s = sum(b[i] for i in line)
        if s == 3:
            return 1
        if s == -3:
            return 2
    return 0


contagem = {0: 0, 1: 0, 2: 0, 3: 0}
nomes = {0: "Tem jogo", 1: "X venceu", 2: "O venceu", 3: "Empate"}
for _, row in features.iterrows():
    b = row.values.tolist()
    v = check_win(b)
    if v:
        contagem[v] += 1
    elif 0 not in b:
        contagem[3] += 1
    else:
        contagem[0] += 1

print("\nClasses re-rotuladas a partir do tabuleiro:")
for c, n in sorted(contagem.items()):
    print(f"  {c} - {nomes[c]}: {n}")
