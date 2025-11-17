# export_waypoints_txt.py
# Exporta o caminho suavizado no formato .waypoints para MissionPlanner/QGC

import os
import json
import config

def exportar_waypoints_para_txt(json_path=None, output_path=None):
    json_path = json_path or config.WAYPOINTS_JSON_PATH
    output_path = output_path or os.path.join(config.OUTPUT_DIR, "rota_exportada.waypoints")

    if not os.path.exists(json_path):
        print(f"❌ Ficheiro JSON não encontrado: {json_path}")
        return False

    try:
        with open(json_path, "r") as f:
            waypoints = json.load(f)
    except Exception as e:
        print(f"❌ Erro ao ler JSON: {e}")
        return False

    if not waypoints:
        print("❌ Lista de waypoints vazia.")
        return False

    linhas = ["QGC WPL 110"]
    for idx, wp in enumerate(waypoints):
        seq = idx
        current = 1 if idx == 0 else 0
        frame = 3  # Frame Global Relative Alt
        command = 16  # NAV_WAYPOINT
        autocontinue = 1
        params = [0, 0, 0, 0]  # p1, p2, p3, p4
        lat = wp["latitude"]
        lon = wp["longitude"]
        alt = wp["altitude"]

        linha = f"{seq}\t{current}\t0\t{command}\t" \
                f"{params[0]}\t{params[1]}\t{params[2]}\t{params[3]}\t" \
                f"{lat:.8f}\t{lon:.8f}\t{alt:.2f}\t{autocontinue}"
        linhas.append(linha)

    try:
        with open(output_path, "w") as f_out:
            f_out.write("\n".join(linhas))
        print(f"✅ Ficheiro .waypoints gerado: {output_path}")
        return True
    except Exception as e:
        print(f"❌ Erro ao escrever ficheiro .waypoints: {e}")
        return False


if __name__ == "__main__":
    exportar_waypoints_para_txt()
