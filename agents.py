import random
import pickle
import config as C 
from discretizer import discretize

N_ACTIONS = C.N_ACTIONS

class AgentConfig:
    def __init__(self, alpha=0.1,gamma=0.95,epsilon_start=1.0,epsilon_min=0.05,epsilon_decay=0.995):
        self.alpha=alpha
        self.gamma=gamma
        self.epsilon_start=epsilon_start
        self.epsilon_min=epsilon_min
        self.epsilon_decay=epsilon_decay
    def to_dict(self):
        return {"alpha":self.alpha,"gamma":self.gamma,"epsilon_start":self.epsilon_start,"epsilon_min":self.epsilon_min,"epsilon_decay":self.epsilon_decay}

def _greedy_min_tie(q_row):
    best = max(q_row)
    for a in range(N_ACTIONS):
        if q_row[a] == best:
            return a
    return 0

class TabularAgent:
    def __init__(self,cfg=None,seed=None):
        self.cfg=cfg or AgentConfig()
        self.rng = random.Random(seed)
        self.Q:dict[tuple,list[float]]={}
        self.epsilon=self.cfg.epsilon_start
        
    def _row(self,key):
        if key not in self.Q:
            self.Q[key]=[0.0]*N_ACTIONS
        return self.Q[key]
    
    def select_action(self,state):
        row=self._row(discretize(state))
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(N_ACTIONS)
        best = max(row)
        ties = [a for a,v in enumerate(row) if v==best]
        return self.rng.choice(ties)
    
    def greedy_action(self,state):
        return _greedy_min_tie(self._row(discretize(state)))
    
    def end_episode(self):
        self.epsilon=max(self.cfg.epsilon_min,self.epsilon*self.cfg.epsilon_decay)
    
    def save (self,path):
        with open(path,"wb") as f:
            pickle.dump({"Q":dict(self.Q),"epsilon":self.epsilon,"cfg":self.cfg.to_dict()},f)
    
    def load(self,path):
        with open(path,"rb") as f:
            data=pickle.load(f)
        self.Q={k:list(v) for k,v in data["Q"].items()}
        self.epsilon=data.get("epsilon",0.0)
        cfg_d=data.get("cfg",{})
        self.cfg=AgentConfig(**cfg_d)
    

class QLearningAgent(TabularAgent):
    def update(self,state,action,reward,next_state,done):
        row=self._row(discretize(state))
        target=reward
        if not done:
            target += self.cfg.gamma*max(self._row(discretize(next_state)))
        row[action]+=self.cfg.alpha * (target-row[action])
        
class SarsaAgent(TabularAgent):
    def update(self, state,action,reward,next_state,next_action,done):
        row =self._row(discretize(state))
        target = reward
        if not done:
            target += self.cfg.gamma * self._row(discretize(next_state))[next_action]
        row[action] += self.cfg.alpha * (target - row[action])
        

class RandomBaseline:
    name="Aleatorio"
    def __init__(self, seed_offset=None):
        self.seed_offset =(seed_offset if seed_offset is not None
                           else C.RANDOM_BASELINE_OFFSET)
        self.rng=random.Random(0)
        
    def start_episode(self,weather_seed):
        self.rng=random.Random(weather_seed+self.seed_offset)
        
    def select_action(self,state): return self.rng.randrange(N_ACTIONS)
    def greedy_action(self,state): return self.rng.randrange(N_ACTIONS)
    def end_episode(self):pass
    def save(self):pass
    def load(self):pass
    
class FixedIrrigationBaseline:
    name = "Riego fijo"
    def start_episode(self, weather_seed): pass
    def select_action(self, state): return 1
    def greedy_action(self, state): return 1
    def end_episode(self): pass
    def save(self, path): pass
    def load(self, path): pass
        
class ThresholdBaseline:
    name = "Riego por umbral"
    def start_episode(self, weather_seed): pass
    def select_action(self, state): return 2 if state.H < 45 else 0
    def greedy_action(self, state): return 2 if state.H < 45 else 0
    def end_episode(self): pass
    def save(self, path): pass
    def load(self, path): pass       
            
        
                