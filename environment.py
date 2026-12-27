import random
from dataclasses import dataclass,field
import config as C

@dataclass
class State:
    day: int
    H:int
    S:int
    G:float = 0.0
    W:float = 0.0
    weather: int = 0
    
    @property
    def phase(self) ->int:
        return C.phase_of_day(self.day)
    
@dataclass
class StepResult:
    next_state :State
    reward :float
    reward_daily:float
    reward_terminal:float
    done:bool
    info:dict = field(default_factory=dict)

class AgroMindEnv:
    def __init__(self,seed:int | None = None):
        self.rng = random.Random(seed)
        self._weather_seg:list[int]=[]
        self.state:State | None=None
        
    def _generate_weather(self, seed:int) -> list[int]:
        rng = random.Random(seed)
        return rng.choices(C.WEATHER_CODES,weights=C.WEATHER_WEIGHTS,k=C.MAX_DAYS)
    
    def reset(self,seed:int | None=None) -> State:
        if seed is not None:
            self._weather_seg=self._generate_weather(seed)
        elif not self._weather_seg:
            self._weather_seg= self._generate_weather(self.rng.randint(0,10**9))
        self.state=State(day=1,H=C.INIT_H,S=C.INIT_S,weather=self._weather_seg[0])
        return self.state
    
    def reset_with_weather(self,weather_seg:list[int])->State:
        assert len(weather_seg) == C.MAX_DAYS
        self._weather_seg=list(weather_seg)
        self.state=State(day=1,H=C.INIT_H,S=C.INIT_S,G=C.INIT_G,W=C.INIT_W,weather=self._weather_seg[0])
        return self.state
    
    def step(self,action:int) ->StepResult:
        assert self.state is not None
        s= self.state
        _,P,E = C.WEATHER[s.weather]
        I=C.irrigation_of(action)
        
        H_new=C.clip(s.H+C.K_HUMIDITY*(I+P)-E,0,100)
        dS=C.delta_s_for_humidity(H_new)
        S_new=C.clip(s.S+dS,0,100)
        
        if S_new==0:
            dG=0.0
        elif 45<=H_new <=75 and S_new >=70:
            dG=2.0
        elif 30<=H_new <=85 and S_new >=40:
            dG=1.0
        else:
            dG=0.2
        G_new=s.G+dG
        W_new=s.W+I
        
        R_H=C.reward_h_for_humidity(H_new)
        if S_new> s.S: R_S =2
        elif S_new< s.S:R_S=-2
        else: R_S=0
        R_daily=R_H+R_S-I/5.0
        
        next_day=s.day+1
        died=(S_new==0)
        finished_90=(s.day==C.MAX_DAYS and not died)
        done= died or finished_90
        
        if died:
            B=C.TERMINAL_DEATH
        elif finished_90:
            B=C.TERMINAL_SURVIVE_BASE +C.TERMINAL_SURVIVE_GROWTH_FACTOR*G_new
        else:
            B=0.0
            
        if done:
            w=self._weather_seg[-1]
        else:
            w=self._weather_seg[next_day-1]
        
        next_state=State(day=min(next_day,C.MAX_DAYS),H=H_new,S=S_new,G=G_new,W=W_new,weather=w)
        self.state=next_state
        return StepResult(next_state=next_state,
                          reward=R_daily+B,
                          reward_daily=R_daily,
                          reward_terminal=B,
                          done=done,
                          info={"H_new":H_new,"S_new":S_new,"dG":dG,"I":I,"P":P,"E": E})
            
        
        
        
