import ee
import pandas as pd

ee.Initialize()

def get_s2_collection(aoi, start, end):
    return (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    )

def match_scenes(df, window=3):
    results = []

    for i, row in df.iterrows():
        point = ee.Geometry.Point([row["lon"], row["lat"]])
        date = pd.to_datetime(row["fecha"])

        start = (date - pd.Timedelta(days=window)).strftime("%Y-%m-%d")
        end   = (date + pd.Timedelta(days=window)).strftime("%Y-%m-%d")

        col = get_s2_collection(point, start, end)

        imgs = col.toList(col.size())

        n = imgs.size().getInfo()

        for j in range(n):
            img = ee.Image(imgs.get(j))

            results.append({
                "insitu_id": i,
                "lat": row["lat"],
                "lon": row["lon"],
                "fecha_insitu": row["fecha"],
                "image_id": img.get("system:index").getInfo(),
                "fecha_img": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd").getInfo(),
                "cloud": img.get("CLOUDY_PIXEL_PERCENTAGE").getInfo()
            })

    return pd.DataFrame(results)