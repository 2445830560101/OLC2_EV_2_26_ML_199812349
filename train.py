import time
import statistics
import random
from dataclasses import dataclass
import config as C 
from environment import AgroMindEnv
from agents import QLearningAgent, SarsaAgent 
@dataclass
class EpisodeStats:
    episode:int
    seed:int
    total_reward:float
    days:int
    final_G:float
    final_S:int
    final_W:float
    survived:bool
    optimal_day:int
    alive_day:int
def make_weather(seed:int)->list[int]:
    rng=random.Random(seed)
    return rng.choices(C.WEATHER_CODES,weights=C.WEATHER_WEIGHTS,k=C.MAX_DAYS)

def run_episode(agent,env:AgroMindEnv,seed:int,training:bool,trace:list | None=None) -> EpisodeStats:
    env.reset_with_weather(make_weather(seed))
    if hasattr(agent,"start_episode"):
        agent.start_episode(seed)
    state=env.state
    total_r=0.0
    days=0
    optimal_day=0
    alive_days=0
    
    if isinstance(agent, SarsaAgent) and training:
        action = agent.select_action(state)
    else:
        action = None
    while True:
        res=env.step(action)
        days+=1
        total_r +=res.reward
        if 45<=res.info["H_env"] <=75:
            optimal_day +=1
        if res.next_state.S > 0:
            alive_days +=1
            
        if trace is not None:
            trace.append({"day":days,"weather":state.weather,"action":action,"H":res.info["H_new"],"S":res.info["S_new"],"dG":res.info["dG"],"reward":res.reward,"done":res.done})
            
        if res.done:
            agent.update(state,action,res.reward,res.next_state,0,True)
            state=res.next_state
            break
        next_action=agent.select_action(res.next_state)
        agent.update(state,action,res.reward,res.next_state,next_action,False)
        state,action=res.next_state,next_action
    else:
        while True:
            action=(agent.select_action(state) if training else agent.greedy_action(state))
            res=env.step(action)
            days+=1
            total_r +=res.reward
            if 45<=res.info["H_new"] <=75:
                optimal_day +=1
            if res.next_state.S>0:
                alive_days +=1
            if trace is not None:
                trace.append({"day": days, "weather": state.weather,"action": action, "H": res.info["H_new"],"S": res.info["S_new"], "dG": res.info["dG"],"reward": res.reward, "done": res.done})
            if isinstance(agent,QLearningAgent):
                agent.update(state,action,res.reward,res.next_state,res.done)
            state=res.next_state
            if res.done:
                break
    agent.end_episode()
    return EpisodeStats(episode=0,seed=seed,total_reward=total_r,days=days,final_G=state.G,final_S=state.S,final_W=state.W,survived=(state.S>0 and days==C.MAX_DAYS),optimal_day=optimal_day,alive_day=alive_days,)

def train_agent(agent,n_episodes:int,seed_start:int=0,verbose_every:int =200):
    env=AgroMindEnv()
    stats=[]
    rewards_history=[]
    t0=time.time()
    for ep in range(n_episodes):
        seed = seed_start+ep
        st=run_episode(agent,env,seed,training=True)
        st.episode=ep
        stats.append(st)
        rewards_history.append(st.total_reward)
        if verbose_every and (ep+1)%verbose_every==0:
            recent = stats[-verbose_every:]
            avg_r = statistics.mean(x.survived for x in recent) 
            surv=100.0 * sum(x.survived for x in recent) /verbose_every
            print(f"[{agent.__class__.__name__}] ep {ep+1:>5} | R medio {avg_r:7.2f} | superv. {surv:5.1f}% | eps {agent.epsilon:.3f}")
    print(f"Entrenamiento Terminado en {time.time()-t0:.1f}s")    
    return stats,rewards_history

if __name__ == "__main__":
    # Configuración básica para prueba
    agent = QLearningAgent()
    stats, history = train_agent(agent, n_episodes=1000, verbose_every=100)            
                
    