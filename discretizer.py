def h_level(h:int) -> int:
    if h<=29:return 0
    if h<=44:return 1
    if h<=75:return 2
    if h<=85:return 3
    return 4

def s_level(s:int) -> int:
    if s<=24:return 0
    if s<=49:return 1
    if s<=69:return 2    
    return 3

def phase_code(day:int)->int:
    if day <= 30: return 0
    if day <= 60: return 1
    return 2

def discretize(state) -> tuple:
    return (phase_code(state.day),h_level(state.H),state.weather,s_level(state.s))

    