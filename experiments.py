import os
import config as C
from agents import (QLearningAgent, SarsaAgent, AgentConfig, RandomBaseline, FixedIrrigationBaseline, ThresholdBaseline)
from train import train_agent
from evaluate import evaluate_agent, compare_all
from plot_rewards import save_plot

try:
    from report import export_csv, export_txt, export_train_csv
except ImportError:
    print("[Advertencia] No se encontró 'report.py'. Se omitirán las exportaciones CSV/TXT.")
    def export_csv(*args, **kwargs): pass
    def export_txt(*args, **kwargs): pass
    def export_train_csv(*args, **kwargs): pass

CONFIGS = {
    "inicial":  AgentConfig(alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995),
    "alpha_02": AgentConfig(alpha=0.2, gamma=0.95, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995),
    "gamma_09": AgentConfig(alpha=0.1, gamma=0.90, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995),
}

def run_experiments(episodes: int = 2000, seed_agent: int = 0):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reportes", exist_ok=True)

    best = {}
    summary = []

    for alg_name, Alg in [("qlearning", QLearningAgent), ("sarsa", SarsaAgent)]:
        best_val = -1e9
        best_agent = None
        best_cfg_name = None
        
        for cfg_name, cfg in CONFIGS.items():
            print(f"\n=== {alg_name} | config {cfg_name} | {episodes} ep ===")
            ag = Alg(cfg, seed=seed_agent)
            
            # Entrenamiento
            stats, hist = train_agent(ag, episodes, seed_start=0)
            
            # Validación
            val = evaluate_agent(ag, C.VALIDATION_SEEDS)
            print(f"  Validación: R={val['recompensa_media']:.2f} G={val['crecimiento_medio']:.1f} Agua={val['agua_media_mm']:.1f} Sup={val['supervivencia_%']:.1f}%")
            
            
            ag.save(f"models/{alg_name}_{cfg_name}.pkl")
            save_plot(hist, hist, out_path=f"reportes/aprendizaje_{alg_name}_{cfg_name}.png")
            export_train_csv(stats, out_path=f"reportes/entrenamiento_{alg_name}_{cfg_name}.csv")
            
            summary.append((alg_name, cfg_name, val))
            
           
            if val["recompensa_media"] > best_val:
                best_val = val["recompensa_media"]
                best_agent = ag
                best_cfg_name = cfg_name

        
        if best_agent:
            print(f"  >>> Mejor config para {alg_name}: {best_cfg_name} (R={best_val:.2f})")
            best_agent.save(f"models/{alg_name}_mejor.pkl")
            best[alg_name] = best_agent
        else:
            print(f"  [Error] No se encontró mejor agente para {alg_name}")

    
    agents = {
        "Q-Learning": best.get("qlearning"),
        "SARSA": best.get("sarsa"),
        "Aleatorio": RandomBaseline(),
        "Riego fijo": FixedIrrigationBaseline(),
        "Riego por umbral": ThresholdBaseline(),
    }
    
    
    agents = {k: v for k, v in agents.items() if v is not None}
    
    results = compare_all(agents, seeds=C.TEST_SEEDS)
    export_csv(results)
    export_txt(results)
    return results, summary

if __name__ == "__main__":
    run_experiments(episodes=1000)