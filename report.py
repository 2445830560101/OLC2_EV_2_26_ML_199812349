import csv
import os
import config as C

COLUMNS=C.COLUMNS

def export_csv(results, out_path="reportes/evaluacion.csv"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agente"] + COLUMNS)
        for nombre, d in results.items():
            row = [nombre]
            for c in COLUMNS:
                v = d.get(c, "")
                if isinstance(v, float):
                    v = round(v, 2)
                row.append(v)
            w.writerow(row)
    print(f"[report] CSV guardado en: {out_path}")
    return out_path


def export_txt(results, out_path="reportes/evaluacion.txt"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    lines = []
    lines.append("=" * 95)
    lines.append("AgroMind - Reporte de evaluacion final (100 temporadas)")
    lines.append("=" * 95)
    lines.append("")
    header = (f"{'Agente':<20} {'Recomp.':>9} {'Crecim.':>9} "
              f"{'Salud':>7} {'Agua(mm)':>9} {'Superv.%':>9} "
              f"{'Dias opt':>9} {'Pasos':>7}")
    lines.append(header)
    lines.append("-" * 95)
    for nombre, d in results.items():
        lines.append(
            f"{nombre:<20} "
            f"{d['recompensa_media']:>9.2f} "
            f"{d['crecimiento_medio']:>9.2f} "
            f"{d['salud_media']:>7.2f} "
            f"{d['agua_media_mm']:>9.1f} "
            f"{d['supervivencia_%']:>9.1f} "
            f"{d['dias_optimos_medio']:>9.1f} "
            f"{d['pasos_medios']:>7.1f}"
        )
    lines.append("-" * 95)
    lines.append("")
    lines.append("Notas:")
    lines.append(" - Recompensa total incluye bono/penalización terminal.")
    lines.append(" - Supervivencia = % episodios con día 90 y S>0.")
    lines.append(" - Dias opt = promedio de dias con H resultante en 45-75.")
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[report] TXT guardado en: {out_path}")
    return out_path


def export_train_csv(stats, out_path="reportes/entrenamiento.csv"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episodio", "semilla", "recompensa_total", "dias",
                    "crecimiento_final", "salud_final", "agua_mm",
                    "supervivencia", "dias_optimos"])
        for st in stats:
            w.writerow([st.episode, st.seed, round(st.total_reward, 2),
                        st.days, round(st.final_G, 2), st.final_S,
                        st.final_W, int(st.survived), st.optimal_day])
    print(f"[report] Entrenamiento CSV guardado en: {out_path}")
    return out_path