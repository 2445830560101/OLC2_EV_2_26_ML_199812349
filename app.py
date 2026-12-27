import os
import csv
import threading
import time
from flask import Flask, render_template, request, jsonify
import config as C
from environment import AgroMindEnv
from train import make_weather, run_episode
from agents import (QLearningAgent, SarsaAgent, AgentConfig, RandomBaseline, FixedIrrigationBaseline, ThresholdBaseline)
from evaluate import evaluate_agent, compare_all

app = Flask(__name__)
env = AgroMindEnv()
state = None
trace = []
agent = None
acc_reward = 0.0
last_action = None
last_reward_daily = 0.0
last_reward_terminal = 0.0
agent_name = "Q-Learning"


train_state = {"running": False, "progress": 0, "total": 0, "log": []}


def _get_agent(name):
    if name == "Q-Learning":
        a = QLearningAgent(AgentConfig())
        if os.path.exists("models/qlearning_mejor.pkl"):
            a.load("models/qlearning_mejor.pkl")
        return a
    if name == "SARSA":
        a = SarsaAgent(AgentConfig())
        if os.path.exists("models/sarsa_mejor.pkl"):
            a.load("models/sarsa_mejor.pkl")
        return a
    if name == "Aleatorio":
        return RandomBaseline()
    if name == "Riego fijo":
        return FixedIrrigationBaseline()
    return ThresholdBaseline()


def _state_dict(s):
    return {
        "day": s.day,
        "phase": C.phase_of_day(s.day),
        "H": s.H,
        "S": s.S,
        "G": s.G,
        "W": s.W,
        "weather": s.weather,
        "weather_name": C.WEATHER_NAMES[s.weather],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/nuevo", methods=["POST"])
def nuevo():
    global state, trace, agent, acc_reward, last_action
    global last_reward_daily, last_reward_terminal, agent_name
    data = request.json or {}
    agent_name = data.get("agent", "Q-Learning")
    seed = int(data.get("seed", 0))
    agent = _get_agent(agent_name)
    env.reset_with_weather(make_weather(seed))
    state = env.state
    trace = []
    acc_reward = 0.0
    last_action = None
    last_reward_daily = 0.0
    last_reward_terminal = 0.0
    return jsonify({"ok": True, "state": _state_dict(state),
                    "agent": agent_name})


@app.route("/api/paso", methods=["POST"])
def paso():
    global state, acc_reward, last_action
    global last_reward_daily, last_reward_terminal
    if state is None:
        return jsonify({"error": "primero /api/nuevo"}), 400
    if state.S == 0 or state.day > C.MAX_DAYS:
        return jsonify({"error": "episodio terminado"}), 400

    action = agent.greedy_action(state)
    res = env.step(action)
    state = res.next_state
    acc_reward += res.reward
    last_action = action
    last_reward_daily = res.reward_daily
    last_reward_terminal = res.reward_terminal
    trace.append({
        "day": state.day, "action": action,
        "H": state.H, "S": state.S, "G": state.G, "W": state.W,
        "reward": res.reward, "done": res.done,
    })
    return jsonify({
        "state": _state_dict(state),
        "action": action,
        "reward_daily": res.reward_daily,
        "reward_terminal": res.reward_terminal,
        "acc_reward": acc_reward,
        "done": res.done,
    })


@app.route("/api/temporada", methods=["POST"])
def temporada():
    global state, acc_reward, last_action
    global last_reward_daily, last_reward_terminal
    if state is None:
        return jsonify({"error": "primero /api/nuevo"}), 400
    
    if state.S ==0 or state.day >= C.MAX_DAYS:
        return jsonify({
            "state": _state_dict(state),
            "days": len(trace),
            "survived": (state.S > 0 and state.day == C.MAX_DAYS),
            "acc_reward": acc_reward,
            "reward_terminal": last_reward_terminal,
            "error": "temporada ya terminada; pulsa Nuevo episodio",
        })

    while not (state.S == 0 or state.day == C.MAX_DAYS):
        action = agent.greedy_action(state)
        res = env.step(action)
        state = res.next_state
        acc_reward += res.reward
        last_action = action
        last_reward_daily = res.reward_daily
        last_reward_terminal = res.reward_terminal
        trace.append({
            "day": state.day, "action": action,
            "H": state.H, "S": state.S, "G": state.G, "W": state.W,
            "reward": res.reward, "done": res.done,
        })
        if res.done:
            break

    survived = (state.S > 0 and state.day == C.MAX_DAYS)
    return jsonify({
        "state": _state_dict(state),
        "days": len(trace),
        "survived": survived,
        "acc_reward": acc_reward,
        "reward_terminal": last_reward_terminal,
    })


@app.route("/api/trazabilidad", methods=["GET"])
def trazabilidad():
    os.makedirs("reportes", exist_ok=True)
    path = "reportes/trazabilidad.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["day", "action", "H", "S", "G", "W", "reward", "done"])
        for row in trace:
            w.writerow([row["day"], row["action"], row["H"], row["S"],
                        row["G"], row["W"], round(row["reward"], 2),
                        int(row["done"])])
    return jsonify({"path": path})



def _train_worker(alg, episodes, alpha, gamma, eps_start, eps_min,
                  eps_decay, seed_agent):
    global train_state
    train_state = {"running": True, "progress": 0, "total": episodes,
                   "log": []}
    cfg = AgentConfig(alpha=alpha, gamma=gamma,
                      epsilon_start=eps_start, epsilon_min=eps_min,
                      epsilon_decay=eps_decay)
    Cls = QLearningAgent if alg == "Q-Learning" else SarsaAgent
    ag = Cls(cfg, seed=seed_agent)
    env_local = AgroMindEnv()
    stats = []
    for ep in range(episodes):
        st = run_episode(ag, env_local, seed=ep, training=True)
        st.episode = ep
        stats.append(st)
        if (ep + 1) % 100 == 0:
            recent = stats[-100:]
            avg = sum(x.total_reward for x in recent) / 100
            train_state["progress"] = ep + 1
            train_state["log"].append(
                f"ep {ep+1} | R medio {avg:.2f} | eps {ag.epsilon:.3f}")
    os.makedirs("models", exist_ok=True)
    out = f"models/{alg.lower().replace('-','')}_ui.pkl"
    ag.save(out)
    train_state["log"].append(f"Modelo guardado en {out}")
    train_state["running"] = False


@app.route("/api/entrenar", methods=["POST"])
def entrenar():
    global train_state
    if train_state["running"]:
        return jsonify({"error": "ya hay un entrenamiento en curso"}), 400
    d = request.json or {}
    t = threading.Thread(target=_train_worker, args=(
        d.get("alg", "Q-Learning"),
        int(d.get("episodes", 500)),
        float(d.get("alpha", 0.1)),
        float(d.get("gamma", 0.95)),
        float(d.get("eps_start", 1.0)),
        float(d.get("eps_min", 0.05)),
        float(d.get("eps_decay", 0.995)),
        int(d.get("seed", 0)),
    ), daemon=True)
    t.start()
    return jsonify({"ok": True})


@app.route("/api/progreso", methods=["GET"])
def progreso():
    return jsonify(train_state)


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)