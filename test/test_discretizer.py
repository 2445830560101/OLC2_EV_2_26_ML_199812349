import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from discretizer import discretize, h_level, s_level, phase_code

class S:
    def __init__(self, day, H, w, S):
        self.day, self.H, self.weather, self.S = day, H, w, S

def check(n, got, exp):
    print(f"{'OK   ' if got == exp else 'FALLA'} {n}: {got} (esperado {exp})")
    assert got == exp

if __name__ == "__main__":
    check("H nivel 50", h_level(50), 2)
    check("H nivel 42", h_level(42), 1)
    check("S nivel 80", s_level(80), 3)
    check("S nivel 81", s_level(81), 3)
    check("Fase dia 1", phase_code(1), 0)
    check("Fase dia 31", phase_code(31), 1)
    check("Fase dia 61", phase_code(61), 2)
    check("Estado dia1", discretize(S(1, 50, 0, 80)), (0, 2, 0, 3))
    check("Estado dia2", discretize(S(2, 42, 1, 81)), (0, 1, 1, 3))
    print("\nTODOS LOS TESTS DE DISCRETIZACION OK")