import folium

def plot_points_map(df_points, save_path="map.html"):
    if df_points.empty:
        print("No hay puntos para mostrar")
        return

    center_lat = df_points["lat"].mean()
    center_lon = df_points["lon"].mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10)

    for _, row in df_points.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=3,
            color="red",
            fill=True
        ).add_to(m)

    m.save(save_path)
    print(f"Mapa guardado en: {save_path}")