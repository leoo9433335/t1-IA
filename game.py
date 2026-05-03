import pandas as pd
import joblib

# Carregar o modelo MLP salvo
mlp_model = joblib.load('mlp_model.pkl')

def get_game_state(board: list, algorithm="MLP"):
    game_state_cells = [to_cell(cell) for cell in board]

    # regra determinística primeiro
    if has_won(CELL_X, game_state_cells):
        return X_GANHOU
    if has_won(CELL_O, game_state_cells):
        return O_GANHOU
    if CELL_B in game_state_cells:
        return TEM_JOGO
    
    # fallback MLP (opcional)
    if algorithm == "MLP":
        input_numeric = [cell.value for cell in game_state_cells]
        input_df = pd.DataFrame([{
            columnNames[i]: input_numeric[i] for i in range(9)
        }])

        # Prever o estado do jogo usando o modelo MLP
        return mlp_model.predict(input_df)[0]

    # Caso o algoritmo não seja MLP, retornar um estado padrão
    return TEM_JOGO