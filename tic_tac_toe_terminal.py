import os

import joblib
import pandas as pd

mlp_model = joblib.load("mlp_model.pkl")

CLASSES = {0: "Tem jogo", 1: "X venceu", 2: "O venceu", 3: "Empate"}


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def print_board(board):
    print()
    for i in range(3):
        print(" | ".join(board[i * 3:(i + 1) * 3]))
        if i < 2:
            print("---+---+---")


def check_winner(board, player):
    linhas = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],
        [0, 3, 6], [1, 4, 7], [2, 5, 8],
        [0, 4, 8], [2, 4, 6],
    ]
    for cond in linhas:
        if all(board[p] == player for p in cond):
            return True
    return False


def is_draw(board):
    return all(c != " " for c in board)


def predict_game_state(board):
    numeric = [1 if c == "X" else -1 if c == "O" else 0 for c in board]
    df = pd.DataFrame([numeric], columns=[f"pos_{i}" for i in range(9)])
    return mlp_model.predict(df)[0]


def tic_tac_toe():
    board = [" "] * 9
    players = ["X", "O"]
    atual = 0

    while True:
        clear_screen()
        print_board(board)

        if " " not in board:
            estado = predict_game_state(board)
            print(f"\nEstado previsto pelo modelo: {CLASSES.get(estado, estado)}")

        try:
            move = int(input(f"Jogador {players[atual]} escolha uma posição (1-9): ")) - 1
            if move < 0 or move >= 9 or board[move] != " ":
                raise ValueError("Movimento inválido!")
        except ValueError as e:
            print(e)
            input("Pressione Enter para tentar novamente...")
            continue

        board[move] = players[atual]

        estado = predict_game_state(board)
        print(f"\nClasse prevista pelo modelo após a jogada: {CLASSES.get(estado, estado)}")

        if check_winner(board, players[atual]):
            clear_screen()
            print_board(board)
            print(f"\nJogador {players[atual]} venceu!")
            break

        if is_draw(board):
            clear_screen()
            print_board(board)
            print("\nEmpate!")
            break

        atual = 1 - atual


if __name__ == "__main__":
    tic_tac_toe()
