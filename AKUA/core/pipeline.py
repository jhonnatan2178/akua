from core.downloader import download_sentinel
from core.preprocess import run_acolite
from core.extract import extract_bands
from core.matchup import match_data
from core.model import predict

def run_pipeline(csv_path, start_date, end_date):
    print("Descargando imágenes...")
    download_sentinel(start_date, end_date)

    print("Ejecutando ACOLITE...")
    run_acolite()

    print("Extrayendo bandas...")
    df_sat = extract_bands()

    print("Match-up...")
    df_match = match_data(csv_path, df_sat)

    print("Predicción...")
    results = predict(df_match)

    results.to_csv("data/output/results.csv", index=False)

def run_pipeline(csv_path, start_date, end_date, col_map):
    df = pd.read_csv(csv_path)

    df_clean = clean_data(
        df,
        col_map['lat'],
        col_map['lon'],
        col_map['fecha'],
        col_map['target']
    )