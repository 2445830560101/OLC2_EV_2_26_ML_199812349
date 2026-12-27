import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from agents import QLearningAgent, SarsaAgent, AgentConfig
from discretizer import discretize

class S:
    def __init__(self, day, H, w, S):
        self.day, self.H, self.weather, self.S = day, H, w, S

def check(n, got, exp, tol=1e-9):
    print(f"{'OK   ' if abs(got - exp) <= tol else 'FALLA'} {n}: {got} (esperado {exp})")
    assert abs(got - exp) <= tol

if __name__ == "__main__":
    cfg = AgentConfig(alpha=0.1, gamma=0.95)
    q = QLearningAgent(cfg); sa = SarsaAgent(cfg)
    s = S(1, 50, 0, 80); s2 = S(2, 50, 0, 80)
    q.Q[discretize(s)] = [2.0, 0, 0, 0]
    q.Q[discretize(s2)] = [2.0, 6.0, 4.0, 1.0]
    q.update(s, 0, 5, s2, False)
    check("Q-Learning", q.Q[discretize(s)][0], 2.87, 1e-2)

    sa.Q[discretize(s)] = [2.0, 0, 0, 0]
    sa.Q[discretize(s2)] = [2.0, 6.0, 4.0, 1.0]
    sa.update(s, 0, 5, s2, next_action=2, done=False)
    check("SARSA", sa.Q[discretize(s)][0], 2.68, 1e-2)

    q.Q[discretize(s)] = [2.0, 0, 0, 0]
    q.update(s, 0, -40, s2, True)
    check("Terminal", q.Q[discretize(s)][0], -2.2, 1e-2)
    print("\nTODOS LOS TESTS DE AGENTES OK")