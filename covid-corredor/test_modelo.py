"""Testes: python -m pytest"""
import numpy as np
from modelo import Parametros, simular, numero_reprodutivo, rk4

P = Parametros(cobertura=.3, b=.3)


def test_populacao_se_conserva():
    _, y = simular(P)
    assert np.allclose(sum(y[k] for k in "SEUPQCHRO"), P.N, rtol=1e-6)


def test_leitos_nunca_passam_da_capacidade():
    _, y = simular(P.com(K=300))
    assert y["H"].max() <= 300 + 1e-6 and y["C"].max() > 0


def test_abaixo_do_limiar_o_surto_diminui():
    p = P.com(beta0=.1, beta1=.1)
    assert numero_reprodutivo(p, .1) < 1
    _, y = simular(p)
    assert y["U"][-1] + y["P"][-1] + y["Q"][-1] < 1


def test_limiar_coincide_com_a_formula():
    # com Rc = 1 exato a prevalencia fica estavel (S praticamente = N)
    b = 1 / numero_reprodutivo(P, 1.0)
    p = P.com(beta0=b, beta1=b, N=1e12)
    t, y = simular(p, 240)
    I = y["E"] + y["U"] + y["P"] + y["Q"]
    assert abs(I[-1] / I[len(t) // 2] - 1) < 1e-3


def test_rk4_concorda_com_scipy():
    a = rk4(P, 40)
    _, y = simular(P, 40)
    assert all(abs(a[k] - y[k][-1]) < 1 for k in y)
