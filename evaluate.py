import statistics
import config as C 
from environment import AgroMindEnv
from train import run_episode 

from agents import RandomBaseline, FixedIrrigationBaseline, ThresholdBaseline

def evaluate_agent(agent,seeds:list[int])->dict:
    env =AgroMindEnv()
    rewards,growths,healths,waters,optimal,steps=[],[],[],[],[],[]
    surv=0
    for seed in seeds:
        st=run_episode(agent,env,seed,training=False)
        rewards.append(st.total_reward)
        growths.append(st.final_G)
        healths.append(st.final_S)
        waters.append(st.final_W)
        optimal.append(st.optimal_day)
        steps.append(st.days)
        if st.survived:
            surv+=1
    n=len(seeds)
    return {
        "recompensa_media": statistics.mean(rewards),
        "crecimiento_medio": statistics.mean(growths),
        "salud_media": statistics.mean(healths),
        "agua_media_mm": statistics.mean(waters),
        "supervivencia_%": 100.0 * surv / n,
        "dias_optimos_medio": statistics.mean(optimal),
        "pasos_medios": statistics.mean(steps),
    }

def compare_all(agents:dict,seeds:list[int]=None) ->dict:
    if seeds is None:
        seeds=C.TEST_SEEDS
    results ={}
    for name,ag in agents.items():
        results[name]=evaluate_agent(ag,seeds)
        r=results[name]
        print(f"{name:>20} | R {r['recompensa_media']:7.2f} | "
              f"G {r['crecimiento_medio']:6.2f} | "
              f"Agua {r['agua_media_mm']:6.1f} | "
              f"Sup {r['supervivencia_%']:5.1f}% | "
              f"Dias opt {r['dias_optimos_medio']:5.1f}")
    return results
        
if __name__ == "__main__":
    print("--- Evaluación Rápida de Líneas Base ---")    
    test_seeds = C.TEST_SEEDS[:10]     
    baselines = {
        "Aleatorio": RandomBaseline(),
        "Riego Fijo": FixedIrrigationBaseline(),
        "Umbral H<45": ThresholdBaseline()
    }
    
    compare_all(baselines, seeds=test_seeds)        
        
    

