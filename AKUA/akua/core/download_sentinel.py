from sentinelsat import SentinelAPI, geojson_to_wkt
import geopandas as gpd
import os

def download_safe(df_match, user, password, out_dir):

    from sentinelsat import SentinelAPI

    api = SentinelAPI(user, password, "https://scihub.copernicus.eu/dhus")

    ids = df_match["id"].unique().tolist()

    os.makedirs(out_dir, exist_ok=True)

    for sid in ids:
        try:
            print(f"Buscando: {sid}")

            products = api.query(
                filename=f"*{sid}*",
                platformname="Sentinel-2",
                processinglevel="Level-1C"
            )

            if not products:
                print(f"No encontrado: {sid}")
                continue

            product_id = list(products.keys())[0]

            print(f"Descargando: {sid}")
            api.download(product_id, directory_path=out_dir)

        except Exception as e:
            print(f"Error con {sid}: {e}")