# Manual Técnico — AgroMind

**Proyecto 2 — Organización de Lenguajes y Compiladores 2**  
Universidad de San Carlos de Guatemala  
Escuela de Vacaciones, diciembre de 2026

---

## 1. Arquitectura del sistema

AgroMind está construido en Python 3 con una arquitectura en capas, sin librerías de aprendizaje por refuerzo.

┌─────────────────────────────────────────────────────────┐
│ Interfaz web local (app.py + templates/index.html)      │
│ Flask, HTML/CSS/JS                                      │
└───────────────────────┬─────────────────────────────────┘

                        │ HTTP JSON

┌───────────────────────▼─────────────────────────────────┐
│ Orquestación (main.py, experiments.py)                  │
└───────────────────────┬─────────────────────────────────┘

                        │

┌───────────────────────▼─────────────────────────────────┐
│ Agentes (agents.py)                                     │
│ Q-Learning, SARSA, Aleatorio, Riego fijo, Umbral        │
└───────────────────────┬─────────────────────────────────┘

                        │

┌───────────────────────▼─────────────────────────────────┐
│ Discretización (discretizer.py) — 240 estados           │
└───────────────────────┬─────────────────────────────────┘

                        │
                        
┌───────────────────────▼─────────────────────────────────┐
│ Simulador MDP (environment.py, config.py)               │
│ Humedad, salud, crecimiento, agua, recompensas          │
└─────────────────────────────────────────────────────────┘


### 1.1 Descripción de módulos

| Módulo | Responsabilidad |
|---|---|
| `config.py` | Constantes obligatorias: días, estado inicial, clima, acciones, funciones de salud y recompensa, semillas |
| `environment.py` | Simulador MDP: `AgroMindEnv`, `State`, `StepResult`. Aplica las ecuaciones del enunciado |
| `discretizer.py` | Transforma `(day, H, weather, S)` en `(F, H_nivel, C, S_nivel)` |
| `agents.py` | `QLearningAgent`, `SarsaAgent` (tabulares manuales) y los 3 baselines oficiales |
| `train.py` | Bucle de entrenamiento con semillas oficiales; función `run_episode` |
| `evaluate.py` | Métricas obligatorias sobre un conjunto de semillas |
| `experiments.py` | 3 configuraciones por algoritmo; selección por validación; evaluación final |
| `plot_rewards.py` | Gráfica de recompensa por episodio (matplotlib) |
| `report.py` | Exportación a CSV y TXT |
| `app.py` + `templates/index.html` | Interfaz web local |
| `main.py` | Punto de entrada CLI |
| `tests/` | Verificación contra los ejemplos del enunciado |

---

## 2. Reglas implementadas

### 2.1 Estado inicial

| Variable | Valor |
|---|---|
| Día `t` | 1 |
| Humedad `H` | 50 |
| Salud `S` | 80 |
| Crecimiento `G` | 0 |
| Agua `W` | 0 mm |
| Recompensa acumulada | 0 |
| Fase `F` | 0 (temprana: 1–30), 1 (media: 31–60), 2 (tardía: 61–90) |

### 2.2 Clima

| Código | Clima | Prob. | Lluvia `P` (mm) | Pérdida `E` (puntos) |
|---|---|---|---|---|
| 0 | Soleado | 45% | 0 | 8 |
| 1 | Nublado | 30% | 0 | 5 |
| 2 | Lluvia ligera | 15% | 5 | 3 |
| 3 | Lluvia fuerte | 10% | 10 | 2 |

La secuencia de 90 climas se genera al inicio de cada episodio con `random.Random(semilla).choices([0,1,2,3], weights=[45,30,15,10], k=90)`. El agente solo conoce el clima del día actual.

### 2.3 Acciones

| `a` | Acción | Riego `I` (mm) |
|---|---|---|
| 0 | No regar | 0 |
| 1 | Riego bajo | 5 |
| 2 | Riego medio | 10 |
| 3 | Riego alto | 15 |

`I(a) = 5a`

### 2.4 Actualización de humedad

H_new = clip(H + 1·(I + P) − E, 0, 100)


### 2.5 Actualización de salud

Una sola regla según `H_new` (intervalos inclusivos):

| `H_new` | DS |
|---|---|
| 45–75 | +3 |
| 30–44 ó 76–85 | +1 |
| 20–29 ó 86–95 | −3 |
| 0–19 ó 96–100 | −6 |

S_new = clip(S + DS, 0, 100)


### 2.6 Crecimiento (en orden de prioridad)

| Prioridad | Condición | DG |
|---|---|---|
| 1 | `S_new = 0` | 0 |
| 2 | 45 ≤ `H_new` ≤ 75 y `S_new` ≥ 70 | 2.0 |
| 3 | 30 ≤ `H_new` ≤ 85 y `S_new` ≥ 40 | 1.0 |
| 4 | Otro caso con `S_new > 0` | 0.2 |

`G_new = G + DG` (máximo teórico 180). `W_new = W + I` (solo riego, no lluvia).

### 2.7 Recompensa diaria

R_diaria = R_H + R_S − I/5


- `R_H`: +5 (H 45–75), +2 (30–44 ó 76–85), −3 (20–29 ó 86–95), −8 (0–19 ó 96–100)
- `R_S`: +2 si `S_new > S_prev`, 0 si igual, −2 si baja. Se evalúa **después** de limitar S a [0, 100]

### 2.8 Recompensa terminal

| Condición | Bono `B` |
|---|---|
| `S_new = 0` (incluso en día 90) | −30 |
| Día 90 completado y `S_new > 0` | 20 + 0.5·`G_final` |
| Episodio no finalizado | 0 |

`R_paso = R_diaria + B` (el bono se suma una sola vez).

### 2.9 Verificación con ejemplos del enunciado

| Ejemplo  | Esperado | Resultado |
|---|---|---|
| H=50, soleado, a=2 | H=52 | 52  |
| H=50, lluvia ligera, a=2 | H=62 | 62  |
| S=80, H=52 | S=83 | 83 |
| Día 1 soleado a=0, día 2 nublado a=2, día 3 lluvia ligera a=0  | H: 42→47→49; S: 81→84→87; G: 1→3→5; R: 4→5→7 |  |
| Día 90 vivo G=150 | B=95 | 95  |
| Muerte, R_diaria=−10  | R_paso=−40 | −40 |
| Día 3: H=54, S=86, G=4, W=20, R=10, nublado, a=2 | H=59, S=89, G=6, W=30, R_diaria=5, R_acum=15 | |

Los tests `tests/test_env.py` reproducen todos estos casos.

---

## 3. Representación discreta del estado 

El estado es la tupla ordenada:

s = (F, H_nivel, C, S_nivel)


| Componente | Código | Valores |
|---|---|---|
| Fase `F` | 0 / 1 / 2 | Temprana (1–30), Media (31–60), Tardía (61–90) |
| Humedad `H_nivel` | 0 / 1 / 2 / 3 / 4 | Muy baja (0–29), Baja (30–44), Adecuada (45–75), Alta (76–85), Muy alta (86–100) |
| Clima `C` | 0 / 1 / 2 / 3 | Soleado, Nublado, Lluvia ligera, Lluvia fuerte |
| Salud `S_nivel` | 0 / 1 / 2 / 3 | Crítica (1–24), Baja (25–49), Media (50–69), Alta (70–100). Salud 0 es terminal |

**Total: 3 × 5 × 4 × 4 = 240 estados; 240 × 4 = 960 valores Q.**

La tabla Q se inicializa en cero para cada estado-acción.

**Ejemplo de discretización:**
- Día 1, H=50, soleado, S=80 → `s = (0, 2, 0, 3)`
- Día 2, H=42, nublado, S=81 → `s' = (0, 1, 1, 3)`

---

## 4. Algoritmos implementados 

### 4.1 Q-Learning (off-policy)

Q(s, a) <- Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]


En un paso terminal, el objetivo es únicamente `r`:

Q(s, a) <- Q(s, a) + α [ r − Q(s, a) ]


### 4.2 SARSA (on-policy)

Q(s, a) <- Q(s, a) + α [ r + γ · Q(s', a') − Q(s, a) ]


donde `a'` es la acción que el agente **realmente eligió** en `s'` con la política ε-greedy. En terminal, el objetivo es `r`.

### 4.3 Selección de acción

| Contexto | Regla |
|---|---|
| Entrenamiento | ε-greedy: con probabilidad ε -> acción uniforme; con 1−ε -> máximo Q. Empates -> aleatorio |
| Evaluación | ε = 0; empates -> **menor código de acción**; no modifica Q |

### 4.4 Ejemplo numérico 

Con α=0.1, γ=0.95, r=5, Q(s,a)=2 y Q(s')=[2, 6, 4, 1]:

Q-Learning: Q_new = 2 + 0.1 [5 + 0.95(6) − 2] = 2.87
SARSA: Q_new = 2 + 0.1 [5 + 0.95(4) − 2] = 2.68 
Terminal: Q_new = 2 + 0.1 [−40 − 2] = −2.2


Verificado por `tests/test_agents.py`.

---

## 5. Estrategias de referencia 

| Agente | Regla |
|---|---|
| **Aleatorio** | Elige uniformemente entre las 4 acciones. RNG independiente sembrado con `semilla climática + 300,000` |
| **Riego fijo** | Siempre 5 mm (acción 1) |
| **Riego por umbral** | Si `H` exacta < 45 → 10 mm (acción 2); si no → no regar (acción 0) |

Estos baselines no entrenan tablas Q.

---

## 6. Entrenamiento y experimentación 

### 6.1 Configuraciones probadas

| Config | α | γ | ε₀ | ε_min | Decay |
|---|---|---|---|---|---|
| `inicial` | 0.1 | 0.95 | 1.0 | 0.05 | 0.995 |
| `alpha_02` | 0.2 | 0.95 | 1.0 | 0.05 | 0.995 |
| `gamma_09` | 0.1 | 0.90 | 1.0 | 0.05 | 0.995 |

Se entrenan 2,000 episodios por configuración (6 entrenamientos en total). Se selecciona la mejor por **recompensa media en validación** (semillas 100,000–100,099).

### 6.2 Semillas

| Etapa | Semillas |
|---|---|
| Entrenamiento | 0 a 99,999 (semilla = índice del episodio desde 0) |
| Validación | 100,000 a 100,099 (100 episodios) |
| Prueba final | 200,000 a 200,099 (100 episodios) |
| Baseline aleatorio | semilla climática + 300,000 |

El clima de cada episodio se genera con `random.Random(semilla).choices(...)`. El generador de clima es independiente del generador de exploración del agente.

### 6.3 Protocolo de evaluación

- Los 5 agentes se evalúan en **las mismas 100 temporadas de prueba**.
- La evaluación usa ε = 0 (greedy) y **no modifica las tablas Q**.
- No se ajustan hiperparámetros con la prueba final.

### 6.4 Métricas obligatorias

| Métrica | Descripción |
|---|---|
| Recompensa total | Suma de recompensas diarias + bono/penalización terminal |
| Crecimiento final | `G` al terminar el episodio |
| Salud final | `S` al terminar el episodio |
| Agua de riego | `W` acumulada (solo riego, no lluvia) |
| Supervivencia | % de episodios que completan día 90 con `S > 0` |
| Días óptimos | Promedio de días con `H` resultante en 45–75 |
| Pasos medios | Días promedio por episodio |

---

## 7. Pruebas y verificación

### 7.1 Tests automáticos

| Test | Verifica |
|---|---|
| `tests/test_env.py` ||
| `tests/test_discretizer.py` | `(0,2,0,3)` y `(0,1,1,3)` |
| `tests/test_agents.py` | 2.87, 2.68, −2.2 |

### 7.2 Resultados de la evaluación final

*(A completar tras ejecutar `python main.py --mode experiments --episodes 2000`)*

| Agente | Recompensa media | Crecimiento medio | Salud media | Agua media (mm) | Supervivencia (%) | Días óptimos | Pasos medios |
|---|---|---|---|---|---|---|---|
| Q-Learning | 478.38 | 173.74 | 99.81 | 370.6 | 100.0 | 83.93 | 90.0 |
| SARSA | 477.24 | 173.44 | 99.88 | 372.0 | 100.0 | 83.62 | 90.0 |
| Aleatorio | -185.47 | 22.83 | 0.00 | 249.45 | 0.0 | 7.6 | 32.36 |
| Riego fijo | -18.47 | 72.65 | 19.28 | 319.95 | 28.0 | 27.16 | 63.99 |
| Riego por umbral | 378.30 | 143.32 | 100.0 | 361.9 | 100.0 | 53.32 | 90.0 |

### 7.3 Curvas de aprendizaje

![Curva de aprendizaje](reportes/aprendizaje_qlearning_inicial.png)

*Figura 1. Recompensa por episodio durante el entrenamiento de Q-Learning (config inicial).*

### 7.4 Interpretación

#### Q-Learning vs SARSA

Q-Learning (R=478.38) y SARSA (R=477.24) aprenden políticas casi equivalentes: la diferencia de 1.14 puntos (0.24%) no es significativa
con 100 temporadas. En crecimiento (173.74 vs 173.44), salud (99.81 vs 99.88), agua (370.6 vs 372.0 mm), supervivencia (100% ambos), días
óptimos (83.9 vs 83.6) y pasos (90.0 ambos) también están casi empatados.

La equivalencia es esperable porque el entorno es determinista (dado clima y acción, la transición es única) y la discretización es gruesa
(240 estados). En un MDP determinista, ambos algoritmos convergen a la misma política óptima; la diferencia mínima proviene de la exploración
residual durante el entrenamiento (ε>0), que SARSA penaliza ligeramente al aprender la política que sigue mientras explora.

En validación, Q-Learning elige la configuración inicial (α=0.1, γ=0.95, R=479.98) y SARSA elige gamma_09 (α=0.1, γ=0.90, R=479.81). SARSA es
más sensible a los hiperparámetros: con alpha_02 (α=0.2) cae a 424.19 (−42 puntos), mientras Q-Learning solo baja a 477.71 (−2.3). Con
gamma_09 (γ=0.90) SARSA sube a 479.81 y supera su config inicial por +13 puntos. Esto es coherente con su naturaleza on-policy: un α alto
introduce más ruido en la estimación y un γ menor prioriza recompensas inmediatas, favorable en este entorno. Q-Learning, al usar el máximo del
siguiente estado, es más robusto a cambios de hiperparámetros.

#### Contra los baselines

| Agente | Recomp. | D vs Q-Learning | Superv. | Pasos |
|---|---:|---:|---:|---:|
| Q-Learning | 478.38 | — | 100% | 90.0 |
| SARSA | 477.24 | −1.14 | 100% | 90.0 |
| Riego por umbral | 378.30 | −100.08 | 100% | 90.0 |
| Riego fijo | −18.47 | −496.85 | 28% | 64.0 |
| Aleatorio | −185.47 | −663.85 | 0% | 32.4 |

- **Aleatorio**: 0% de supervivencia, salud media 0.00, crecimiento 22.83, días óptimos 7.6, 32.4 pasos promedio. Riega al azar y lleva la
  humedad a zonas críticas. Muere en promedio al día 32.

- **Riego fijo** (5 mm siempre): 28% de supervivencia, 64.0 pasos promedio. 5 mm/día no compensa la evaporación en días soleados (E=8)
  ni nublados (E=5); la humedad cae hasta zona crítica y el 72% de los episodios muere antes del día 90. Desperdicia riego en días lluviosos.

- **Riego por umbral** (H<45 → 10 mm): el baseline más fuerte, 100% de supervivencia, R=378.30, salud media 100.00. Pero riega solo cuando H
  ya bajó a zona aceptable (30–44), no óptima. Por eso pasa solo 53.3 días en la franja óptima (vs 83.9 de Q-Learning) y acumula días con
  R_H=+2 en lugar de +5. La salud se mantiene en 100 pero el crecimiento es menor (143.32 vs 173.74).

Q-Learning y SARSA superan al mejor baseline por ≈100 puntos (26%) y +30 días óptimos por temporada. La diferencia no es de agua (370.6 vs
361.9 mm, +2.4%), sino de oportunidad: los agentes RL riegan antes de que la humedad caiga de 45, manteniéndola en la franja óptima la mayor
parte del tiempo. El baseline reactivo solo riega cuando ya es tarde para la franja óptima.

#### Compromiso crecimiento / agua / salud

| Agente | Agua (mm) | Crecim. | Salud | Recomp. | Días opt. |
|---|---:|---:|---:|---:|---:|
| Aleatorio | 249.4 | 22.83 | 0.00 | −185.47 | 7.6 |
| Riego fijo | 319.9 | 72.65 | 19.28 | −18.47 | 27.2 |
| Riego por umbral | 361.9 | 143.32 | 100.00 | 378.30 | 53.3 |
| Q-Learning | 370.6 | 173.74 | 99.81 | 478.38 | 83.9 |
| SARSA | 372.0 | 173.44 | 99.88 | 477.24 | 83.6 |

Los agentes RL usan solo ~2.4% más de agua que el mejor baseline (370.6 vs 361.9 mm) pero obtienen +21% más de crecimiento (173.74 vs
143.32) y +26% más de recompensa (478.38 vs 378.30). El agua adicional está bien invertida: cada milímetro extra se traduce en crecimiento y
días óptimos, no en desperdicio.

Riego fijo ilustra el extremo opuesto: usa 319.9 mm (menos que los RL) pero solo logra 72.65 de crecimiento y 28% de supervivencia. Usar menos
agua no es mejor si el cultivo muere o crece poco. El trade-off no es lineal: hay una franja de humedad (45–75) donde cada mm rinde al máximo
(ΔG=2.0, R_H=+5), y fuera de ella el agua se desperdicia o el cultivo sufre.

Salud media: Q-Learning (99.81), SARSA (99.88) y Riego por umbral (100.00) mantienen el cultivo casi al máximo. Aleatorio (0.00) y Riego
fijo (19.28) mueren en la mayoría de episodios, arrastrando el promedio.

Pasos medios: 90.0 en Q-Learning, SARSA y Riego por umbral confirma 100% de supervivencia (completan los 90 días). Riego fijo (64.0) refleja que el 72% de los episodios muere antes del día 90. Aleatorio (32.4) muere muy temprano.

Conclusión: en este entorno, agua y crecimiento no son objetivos en conflicto en el rango relevante. La política óptima usa un poco más de
agua que la mejor heurística, pero ese gasto se recupera con creces en crecimiento, recompensa y días óptimos. El verdadero conflicto está
entre regar poco y morir (Riego fijo, Aleatorio) vs regar bien y crecer (Q-Learning, SARSA). Los agentes RL mantienen la humedad en la franja
óptima el 93% del tiempo (83.9 de 90 días), lo que requiere riego anticipado.

---

## 8. Decisiones de diseño

1. **Discretización**: los niveles de humedad coinciden exactamente con los intervalos de las tablas de salud y recompensa, para que el agente distinga las zonas que importan.
   
2. **Semillas**: cada episodio usa `seed = índice` (entrenamiento) o `seed = 100000+k` / `200000+k` (validación/prueba), garantizando reproducibilidad y comparación justa.
   
3. **RNG separado**: el generador del clima (`random.Random(seed)`) es independiente del generador de exploración del agente (`random.Random(seed_agent)`).
   
4. **Tabla Q persistente**: no se reinicia entre episodios durante el entrenamiento.
   
5. **Implementación manual**: Q-Learning y SARSA se implementaron sin librerías de RL, usando solo diccionarios de Python.


---
Manual Tecnico PDF
![Manual Tecnico](docs/manual_tecnico.pdf)

## 9. Referencias

- Sutton, R. S. y Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2ª ed.
https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf

- Guía del machine learning 2026
https://www.ibm.com/mx-es/think/machine-learning#2044191246

- Introducción a Q-Learning: aprendizaje por refuerzo
https://www.freecodecamp.org/espanol/news/introduccion-a-q-learning-aprendizaje-por-refuerzo/

- Aprendizaje Q en el aprendizaje por refuerzo
https://www.geeksforgeeks.org/machine-learning/q-learning-in-python/

- An Introduction to Q-Learning: A Tutorial For Beginners
https://www.datacamp.com/tutorial/introduction-q-learning-beginner-tutorial?utm_cid=21057859163&utm_aid=157296744417&utm_campaign=230119_1-ps-other%7Edsa-tofu%7Eall_2-b2c_3-latam-en_4-prc_5-na_6-na_7-le_8-pdsh-go_9-nb-e_10-na_11-na&utm_loc=9077344-&utm_mtd=-c&utm_kw=&utm_source=google&utm_medium=paid_search&utm_content=ps-other%7Elatam-en%7Een%7Edsa%7Etofu%7Etutorial%7Emachine-learning&gad_source=1&gad_campaignid=21057859163&gbraid=0AAAAADQ9WsGBLbIQ4Th4N3cNYn6NL3_b5&gclid=Cj0KCQiA6L3ZBhD_ARIsAPN7R79I8DGRE01koj18d-j4NZRfjmv4321QyPCJsP_nm1MwARTrHLCRjeoaAsy9EALw_wcB&tutorial-registration=complete#tutorial-registration-signup-form


- SARSA (Estado-Acción-Recompensa-Estado-Acción) en el aprendizaje por refuerzo
https://www.geeksforgeeks.org/machine-learning/sarsa-reinforcement-learning/

- SARSA Reinforcement Learning Algorithm: A Guide
https://builtin.com/machine-learning/sarsa
- Documentación de Python: https://docs.python.org/3/library/random.html
- Documentación de NumPy: https://numpy.org/doc/
- Documentación de Matplotlib: https://matplotlib.org/stable/
- Documentación de Flask: https://flask.palletsprojects.com/