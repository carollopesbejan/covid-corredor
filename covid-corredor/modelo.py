"""Modelo compartimental SEIR com autoteste, leitos limitados e corredor.

  S  suscetiveis            P  infectantes que terao autoteste positivo
  E  expostos (latencia)    Q  em isolamento depois do positivo
  U  infectantes sem teste positivo (nao testaram ou deu falso negativo)
  C  casos graves no corredor, esperando leito
  H  internados em leito    R  recuperados    O  obitos
  A  contador: casos graves acumulados (nao e compartimento)

Tempo em dias.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.integrate import solve_ivp

NOMES = ["S", "E", "U", "P", "Q", "C", "H", "R", "O", "A"]


@dataclass(frozen=True)
class Parametros:
    N: float = 1_488_920     # populacao do Recife (Censo 2022)
    beta0: float = 0.6       # transmissao antes do distanciamento
    beta1: float = 0.15      # transmissao depois
    tc: float = 30.0         # dia central da transicao
    largura: float = 5.0     # duracao da transicao
    I0: float = 100.0        # infectantes no dia 0
    sigma: float = 1 / 3     # 1/latencia
    gama: float = 1 / 6      # 1/(dias ate se recuperar ou internar)
    h: float = 0.025         # fracao das infeccoes que vira caso grave
    omega: float = 1 / 9     # 1/(dias de internacao)
    f: float = 2380 / 9035   # letalidade dos casos graves
    K: float = 1350.0        # leitos
    alfa: float = 12.0       # admissoes por paciente-dia com hospital vazio
    # autoteste
    cobertura: float = 0.0   # fracao dos sintomaticos que faz o teste
    inicio: float = 0.0      # dia em que a campanha comeca
    sintomaticos: float = 0.80
    sens: float = 0.705      # sensibilidade
    espera: float = 2.0      # dias entre ficar infectante e se isolar
    q: float = 0.30          # transmissao que resta durante o isolamento
    b: float = 0.0           # aumento de contatos apos falso negativo

    def com(self, **m):
        return replace(self, **m)


def beta(t, p):
    x = np.clip((t - p.tc) / p.largura, -50, 50)
    return p.beta1 + (p.beta0 - p.beta1) / (1 + np.exp(x))


def fracoes(p, ativo=True):
    """(verdadeiros positivos, falsos negativos) entre todos os infectados."""
    u = p.cobertura * p.sintomaticos if ativo else 0.0
    return u * p.sens, u * (1 - p.sens)


def derivadas(t, y, p):
    S, E, U, P, Q, C, H, R, O, A = y
    vp, fn = fracoes(p, t >= p.inicio)
    # quem recebe falso negativo pode relaxar os cuidados (fator 1+b)
    m = 1 + p.b * fn / (1 - vp)
    novas = beta(t, p) * S * (m * U + P + p.q * Q) / p.N
    saida = p.gama * (U + P + Q)
    k = 1 / p.espera
    admissao = p.alfa * C * max(0.0, 1 - H / p.K)
    return [-novas,
            novas - p.sigma * E,
            (1 - vp) * p.sigma * E - p.gama * U,
            vp * p.sigma * E - (p.gama + k) * P,
            k * P - p.gama * Q,
            p.h * saida - admissao - p.omega * C,
            admissao - p.omega * H,
            (1 - p.h) * saida + (1 - p.f) * p.omega * (C + H),
            p.f * p.omega * (C + H),
            p.h * saida]


def simular(p, dias=240, passo=0.5):
    t = np.arange(0, dias + passo / 2, passo)
    y0 = np.zeros(10)
    y0[0], y0[2] = p.N - p.I0, p.I0
    s = solve_ivp(derivadas, (0, dias), y0, args=(p,), t_eval=t, method="LSODA",
                  rtol=1e-7, atol=1e-4, max_step=1.0)
    if not s.success:
        raise RuntimeError(s.message)
    return t, dict(zip(NOMES, s.y))


def numero_reprodutivo(p, b):
    """Numero reprodutivo de controle para uma transmissao b, com S = N."""
    vp, fn = fracoes(p)
    k = 1 / p.espera
    return b / p.gama * (1 - vp + p.b * fn
                         + vp * (p.gama + p.q * k) / (p.gama + k))


def rk4(p, dias, dt=0.01):
    """Runge-Kutta de 4a ordem, usado para conferir o integrador do SciPy."""
    y = np.zeros(10)
    y[0], y[2] = p.N - p.I0, p.I0
    f = lambda t, y: np.array(derivadas(t, y, p))
    for i in range(int(round(dias / dt))):
        t = i * dt
        k1 = f(t, y); k2 = f(t + dt / 2, y + dt / 2 * k1)
        k3 = f(t + dt / 2, y + dt / 2 * k2); k4 = f(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return dict(zip(NOMES, y))
