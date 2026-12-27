import os
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


def average_moving(rewards, window):
    out = []
    for i in range(len(rewards)):
        lo = max(0, i - window + 1)
        t = rewards[lo:i + 1]
        out.append(sum(t) / len(t))
    return out


def save_plot(rewards_q, rewards_sarsa, out_path="reportes/recompensas.png",
              window=50):
    if not HAVE_MPL:
        print("[plot_rewards] matplotlib no instalado; se omite.")
        return None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, len(rewards_q) + 1), rewards_q,
            color="#1f77b4", alpha=0.25, linewidth=0.8)
    ax.plot(range(1, len(rewards_sarsa) + 1), rewards_sarsa,
            color="#ff7f0e", alpha=0.25, linewidth=0.8)
    ax.plot(range(1, len(rewards_q) + 1), average_moving(rewards_q, window),
            color="#1f77b4", linewidth=2.0,
            label=f"Q-Learning (prom. móvil {window})")
    ax.plot(range(1, len(rewards_sarsa) + 1),
            average_moving(rewards_sarsa, window),
            color="#ff7f0e", linewidth=2.0,
            label=f"SARSA (prom. móvil {window})")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total del episodio")
    ax.set_title("AgroMind - Curva de aprendizaje")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot_rewards] Gráfica guardada en: {out_path}")
    return out_path