MAX_DAYS = 90
#ESTADO INICIAL
INIT_H = 50   #Humedad
INIT_S = 80   #Salud
INIT_G = 0.0  #Crecimiento
INIT_W = 0.0  #Agua

#CLIMA
WEATHER ={
    0: (0.45,0,8),     #Soleado
    1: (0.30,0,5),     #Nublado
    2: (0.15,5,3),     #Lluvia Ligera
    3: (0.10,10,2),    #Lluvia Fuerte
}

WEATHER_CODES = [0,1,2,3]
WEATHER_WEIGHTS = [45,30,15,10] #pesos
WEATHER_NAMES = {
    0:"Soleado",
    1:"Nublado",
    2:"Lluvia Ligera",
    3:"Lluvia Fuerte"}

N_ACTIONS = 4

ACTION_NAME={
    0:"No Regar",
    1:"Riego Bajo",
    2:"Riego Medio",
    3:"Riego Alto"
}

K_HUMIDITY = 1

#SEMILLAS
TRAIN_SEEDS_START = 0
TRAIN_SEEDS_END = 100000
VALIDATION_SEEDS = list(range(100_000,100_100))
TEST_SEEDS = list(range(200_000,200_100))
RANDOM_BASELINE_OFFSET = 300_000

MAX_GROWTH=100.0
TERMINAL_DEATH=-30
TERMINAL_SURVIVE_BASE=20
TERMINAL_SURVIVE_GROWTH_FACTOR=0.5

N_PHASES = 3
N_H_LEVELS =5
N_WEATHERS = 4 
N_S_LEVELS= 4
N_STATES = N_PHASES * N_H_LEVELS * N_WEATHERS * N_S_LEVELS


COLUMNS = ["recompensa_media", "crecimiento_medio", "salud_media",
           "agua_media_mm", "supervivencia_%", "dias_optimos_medio",
           "pasos_medios"]


def phase_of_day(day: int) -> int:
    if day <= 30 : return 0
    if day <= 60 : return 1
    return 2


def irrigation_of(action:int) -> int:
    return action * 5

def delta_s_for_humidity(h: int) -> int:
    if (45 <= h <=75): return 3
    if (30 <= h <=44) or (76 <= h <=85) : return 1
    if (20 <= h <=29) or (86 <= h <=95) : return -3
    return -6

def reward_h_for_humidity(h:int) ->int:
    if (45 <= h <=75): return 5
    if (30 <= h <=44) or (76 <= h <=85) : return 2
    if (20 <= h <=29) or (86 <= h <=95) : return -3
    return -8

def clip(x,lo=0,hi=100):
    if x < lo: return lo
    if x > hi: return hi
    return x
    