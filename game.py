import joblib
import pandas as pd

mlp_model = joblib.load("mlp_model.pkl")

COLUNAS_FEATURES = [f"pos_{i}" for i in range(9)]


def get_game_state(board, algorithm="MLP"):
    cells = [to_cell(c) for c in board]

    if has_won(CELL_X, cells):
        return X_GANHOU
    if has_won(CELL_O, cells):
        return O_GANHOU
    if CELL_B in cells:
        return TEM_JOGO

    if algorithm == "MLP":
        numeric = [c.value for c in cells]
        df = pd.DataFrame([dict(zip(COLUNAS_FEATURES, numeric))])
        return mlp_model.predict(df)[0]

    return TEM_JOGO
