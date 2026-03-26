import pandas as pd

def match_data(csv_path, df_sat):
    df_in = pd.read_csv(csv_path)

    # aquí puedes hacer match temporal luego
    df = pd.concat([df_in.reset_index(drop=True), df_sat], axis=1)

    return df