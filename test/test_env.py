import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import environment as E
import config as C

def check(nombre, got, exp, tol=1e-9):
    ok = abs(got - exp) <= tol
    print(f"{'OK   ' if ok else 'FALLA'} {nombre}: {got} (esperado {exp})")
    assert ok, nombre

def test_tres_dias():
    env = E.AgroMindEnv()
    env.reset_with_weather([0, 1, 2] + [0]*87)
    r1 = env.step(0)
    check("Dia1 H", r1.info["H_new"], 42); check("Dia1 S", r1.info["S_new"], 81)
    check("Dia1 dG", r1.info["dG"], 1.0); check("Dia1 R", r1.reward_daily, 4.0)
    r2 = env.step(2)
    check("Dia2 H", r2.info["H_new"], 47); check("Dia2 S", r2.info["S_new"], 84)
    check("Dia2 dG", r2.info["dG"], 2.0); check("Dia2 R", r2.reward_daily, 5.0)
    check("Dia2 W", r2.next_state.W, 10)
    r3 = env.step(0)
    check("Dia3 H", r3.info["H_new"], 49); check("Dia3 S", r3.info["S_new"], 87)
    check("Dia3 dG", r3.info["dG"], 2.0); check("Dia3 R", r3.reward_daily, 7.0)
    check("Dia3 G", r3.next_state.G, 5.0)

def test_interaccion_h1():
    env = E.AgroMindEnv()
    env.reset_with_weather([1] + [0]*89)
    env.state.day = 3; env.state.H = 54; env.state.S = 86
    env.state.G = 4.0; env.state.W = 20.0; env.state.weather = 1
    r = env.step(2)
    check("H1 H", r.info["H_new"], 59); check("H1 S", r.info["S_new"], 89)
    check("H1 G", r.next_state.G, 6.0); check("H1 W", r.next_state.W, 30)
    check("H1 R", r.reward_daily, 5.0); check("H1 dia", r.next_state.day, 4)

def test_terminal():
    env = E.AgroMindEnv()
    env.reset_with_weather([0]*90)
    env.state.day = 90; env.state.G = 148.0; env.state.S = 80; env.state.H = 50
    r = env.step(2)
    check("Bono terminal", r.reward_terminal, 95.0)
    env.reset_with_weather([0]*90)
    env.state.S = 5; env.state.H = 0
    r = env.step(0)
    check("Penalizacion muerte", r.reward_terminal, -30.0)

if __name__ == "__main__":
    test_tres_dias(); test_interaccion_h1(); test_terminal()
    print("\nTODOS LOS TESTS DEL ENTORNO OK")