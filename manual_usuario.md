# Manual de Usuario — AgroMind

**Proyecto 2 — Organización de Lenguajes y Compiladores 2**  
Universidad de San Carlos de Guatemala  
Escuela de Vacaciones, diciembre de 2026

---

## 1. Introducción

AgroMind es una aplicación que simula el riego de una parcela virtual de papa y permite entrenar, cargar y evaluar agentes de aprendizaje por refuerzo (Q-Learning y SARSA) frente a tres estrategias de referencia.

Este manual explica cómo instalar la aplicación, entrenar los agentes, usar la interfaz web y evaluar los resultados.

---

## 2. Instalación

### 2.1 Requisitos

- Python 3.10 o superior
- Conexión a internet solo para instalar dependencias (luego funciona localmente)

### 2.2 Pasos

```bash
# 1) Abrir una terminal y ubicarse en la carpeta del proyecto
cd agromind

# 2) Crear un entorno virtual (recomendado)
python -m venv venv

# 3) Activar el entorno virtual
# En Linux / macOS:
source venv/bin/activate
# En Windows:
venv\Scripts\activate

# 4) Instalar dependencias
pip install -r requirements.txt

```

## 2.3 Verificar la instalación

```bash
python tests/test_env.py
python tests/test_discretizer.py
python tests/test_agents.py
```

## 3. Entrenamiento de los agentes
### 3.1 Entrenamiento completo

```bash
python main.py --mode experiments --episodes 2000
```

Esto entrena Q-Learning y SARSA con 3 configuraciones cada uno, selecciona la mejor por validación y evalúa los 5 agentes en 100 temporadas de prueba.

Duración aproximada: 6–8 minutos.

Al terminar, en la carpeta reportes/ se generan:

evaluacion.txt — tabla comparativa de los 5 agentes

evaluacion.csv — misma tabla en CSV

aprendizaje_*.png — curvas de aprendizaje

entrenamiento_*.csv — métricas por episodio

Y en models/:

qlearning_mejor.pkl y sarsa_mejor.pkl — los mejores modelos

qlearning_inicial.pkl, qlearning_alpha_02.pkl, etc. — todos los modelos entrenados

### 3.2 Entrenamiento más corto

```bash
python main.py --mode experiments --episodes 500
```

Genera los mismos archivos pero con menos episodios (útil para una prueba rápida).

## 4. Interfaz web
### 4.1 Arrancar la aplicación

```bash
python app.py
```

 * Running on http://127.0.0.1:5000
 * 
Abre un navegador y ve a:

http://127.0.0.1:5000

No abra templates/index.html con doble clic. Siempre se usa a través de python app.py

## 4.2 Pantalla principal
La pantalla tiene cuatro zonas:

Controles superiores: selector de agente, semilla, y botones de acción.
Parcela virtual: visualización del cultivo con clima animado.
Panel de indicadores: barras de humedad, salud y crecimiento, más información del estado.
Registro y entrenamiento: historial de días y panel para entrenar desde la UI.

![Principal](reportes/img1.png)

### 4.3 Uso paso a paso

#### Paso 1: elegir agente y episodio
En el desplegable Agente, elige uno:

Q-Learning o SARSA — usan los modelos entrenados (models/*_mejor.pkl)
Aleatorio, Riego fijo o Riego por umbral — estrategias de referencia
Deja Semilla en 0 (o cámbiala para ver otros climas).
Clic en Nuevo episodio.
Se Verá la parcela con el clima del día 1 y los indicadores iniciales: H=50, S=80, G=0, W=0.

![Sección](reportes/img2.png)

#### Paso 2: ejecutar la simulación
Tienes tres opciones:
Siguiente día — ejecuta un solo día con la acción del agente. Útil para ver el efecto día a día.
Temporada completa — ejecuta los 90 días (o hasta que el cultivo muera). Rápido para ver el resultado final.
Exportar trazabilidad CSV — guarda reportes/trazabilidad.csv con el detalle diario.

![salida](reportes/img3.png)

#### Paso 3: interpretar los indicadores

Indicador	Significado
Humedad	Índice 0–100. Óptimo: 45–75
Salud	Índice 0–100. Si llega a 0, el cultivo muere y el episodio termina
Crecimiento	Índice 0–180. Máximo teórico: 90 días × 2.0
Agua acumulada	Riego total aplicado (la lluvia no cuenta)
Fase	Temprana (días 1–30), Media (31–60), Tardía (61–90)
Clima	Soleado, Nublado, Lluvia ligera o Lluvia fuerte
Acción	Última acción ejecutada (0 = no regar, 1 = 5 mm, 2 = 10 mm, 3 = 15 mm)
Recompensa día	Recompensa del último día
Recompensa acum.	Suma de recompensas del episodio
Terminal	"SÍ" si el cultivo murió o se completaron los 90 días


#### Paso 4: entrenar desde la UI 
En la zona Entrenamiento (abajo):
Elige algoritmo (Q-Learning o SARSA).
Configura episodios, α, γ, ε inicial, ε mínimo, decay y semilla.
Clic en Iniciar entrenamiento.
Observa la barra de progreso y el log en vivo.
Al terminar, el modelo se guarda en models/qlearning_ui.pkl o models/sarsa_ui.pkl.

## 4.4 Detener la aplicación
En la consola donde corre Flask, presiona Ctrl + C.

## 5. Interpretar los reportes
### 5.1 reportes/evaluacion.txt
Tabla comparativa de los 5 agentes en las 100 temporadas de prueba:
================================================================================
AgroMind - Reporte de evaluacion final (100 temporadas)
================================================================================

Agente                 Recomp.   Crecim.   Salud  Agua(mm)  Superv.%  Dias opt   Pasos
----------------------------------------------------------------------------------------------------
Q-Learning              [478.38]    [173.74]   [99.81]     [370.6]     [100.0]      [83.9]    [90.0]
SARSA                   [477.24]    [173.44]   [99.88]     [372.0]     [100.0]      [83.6]    [90.0]
Aleatorio              [-185.47]     [22.83]    [0.00]     [249.4]       [0.0]       [7.6]    [32.4]
Riego fijo              [-18.47]     [72.65]   [19.28]     [319.9]      [28.0]      [27.2]    [64.0]
Riego por umbral        [378.30]    [143.32]  [100.00]     [361.9]     [100.0]      [53.3]    [90.0]
----------------------------------------------------------------------------------------------------


Columna	Significado
Recomp.	Recompensa total media (incluye bono/penalización terminal)
Crecim.	Crecimiento final promedio
Salud	Salud final promedio
Agua(mm)	Riego acumulado promedio (mm)
Superv.%	% de episodios que completaron día 90 con S > 0
Días opt	Promedio de días con humedad resultante en 45–75
Pasos	Días simulados promedio por episodio


### 5.2 reportes/aprendizaje_*.png
Gráfica de recompensa por episodio durante el entrenamiento. La línea sólida es el promedio móvil de 50 episodios. Sirve para ver cuándo el agente "aprende".

### 5.3 reportes/trazabilidad.csv
Detalle día a día de una temporada: día, acción, H, S, G, W, recompensa y si terminó.

Manual Usuario PDF
![Manual Usuario](docs/manual_usuario.pdf)

