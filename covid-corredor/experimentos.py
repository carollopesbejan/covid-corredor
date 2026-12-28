"""Calibra com os boletins do Recife e gera figuras e tabelas do artigo.

Uso: python experimentos.py
"""
import csv
from datetime import date
import numpy as np
from scipy.optimize import least_squares, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from modelo import Parametros, simular, numero_reprodutivo, rk4

DIA0 = date(2020, 3, 12)          # primeiros casos confirmados no Recife
AZUL, LARANJA, VERDE, CINZA = "#0072B2", "#D55E00", "#009E73", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})


def ler():
    with open("dados/boletins_recife_2020.csv", encoding="utf-8") as f:
        ls = list(csv.DictReader(f))
    n = lambda s: float(s) if s else np.nan
    return (np.array([(date.fromisoformat(l["data"]) - DIA0).days for l in ls]),
            *[np.array([n(l[c]) for l in ls])
              for c in ("srag_acumulado", "obitos_acumulados", "internados")])


DIAS, SRAG, OBITOS, INTERNADOS = ler()


def calibrar(p, x0=(4.6, 0.55, 0.14, 25.0)):
    """Ajusta I0, beta0, beta1 e tc aos casos graves acumulados."""
    def aplica(x):
        return p.com(I0=np.exp(x[0]), beta0=x[1], beta1=x[2], tc=x[3])

    def res(x):
        t, y = simular(aplica(x), 200, 1.0)
        return (y["A"][DIAS] - SRAG) / SRAG
    s = least_squares(res, x0, bounds=([0, .2, .01, 5], [9, 1.5, .4, 70]),
                      x_scale=[1, .1, .05, 10], diff_step=1e-3)
    return aplica(s.x), np.sqrt(np.mean(s.fun ** 2)), s.x


def indicadores(p):
    t, y = simular(p)
    dt = t[1] - t[0]
    demanda = y["C"] + y["H"]
    return dict(pico_corredor=y["C"].max(), corredor_dias=y["C"].sum() * dt,
                pico_demanda=demanda.max(), graves=y["A"][-1], obitos=y["O"][-1])


def main():
    p, erro, x = calibrar(Parametros())
    print(p); print(f"erro relativo medio (rms) = {erro:.3%}")
    print("R0 inicial", p.beta0 / p.gama, "depois", p.beta1 / p.gama)
    t, y = simular(p)
    iv = lambda c, d: np.interp(d, t, y[c])
    for d, s, o, i in zip(DIAS, SRAG, OBITOS, INTERNADOS):
        print(d, s, round(iv("A", d)), "| obitos", o, round(iv("O", d)),
              "| internados", i, round(iv("H", d) + iv("C", d)))
    ref = rk4(p, 60)
    print("RK4 x LSODA, max =", max(abs(ref[k] - iv(k, 60)) for k in y))
    print("conservacao", max(abs(sum(y[k] for k in "SEUPQCHRO") - p.N)))
    dem = y["C"] + y["H"]
    print("pico demanda", dem.max(), "dia", t[dem.argmax()], "infectados", 1 - y["S"][-1] / p.N)

    # Figura 1: ajuste e verificacao
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    a.plot(t, y["A"] / 1e3, color=LARANJA, lw=1.8, label="modelo: casos graves")
    a.plot(DIAS, SRAG / 1e3, "o", color="black", ms=4, label="boletins (ajuste)")
    a.plot(t, y["O"] / 1e3, color=AZUL, lw=1.8, ls="--", label="modelo: mortes")
    a.plot(DIAS, OBITOS / 1e3, "s", mfc="white", color="black", ms=4, label="boletins (teste)")
    a.set(xlabel="dias desde 12/03/2020", ylabel="acumulado (mil)", xlim=(0, 200), ylim=(0, 13))
    a.legend(frameon=False, fontsize=7, loc="upper left")
    b.plot(t, dem, color=LARANJA, lw=1.8, label="modelo: leito + corredor")
    b.plot(DIAS, INTERNADOS, "s", mfc="white", color="black", ms=5, label="boletim de 14/05 (teste)")
    b.axhline(p.K, color=CINZA, ls=":", label="leitos")
    b.set(xlabel="dias desde 12/03/2020", ylabel="pacientes", xlim=(0, 200), ylim=(0, 2100))
    b.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("figuras/fig1_ajuste.png"); plt.close(fig)

    # Cenarios de cobertura (campanha desde o dia 0)
    linhas = []
    for c in (0, .1, .3, .5, .7):
        q = p.com(cobertura=c)
        linhas.append([c, numero_reprodutivo(q, p.beta0), *indicadores(q).values()])
    with open("resultados/cenarios.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cobertura", "Rc_inicial", "pico_corredor", "corredor_dias",
                    "pico_demanda", "graves", "obitos"])
        w.writerows(linhas)
    for l in linhas: print(np.round(l, 2))

    # Figura 2: corredor por cobertura e por numero de leitos
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.7))
    ks = np.arange(500, 1801, 50)
    for c, cor, ls in [(0, CINZA, "-"), (.1, AZUL, "--"), (.3, LARANJA, "-"), (.5, VERDE, "-.")]:
        q = p.com(cobertura=c)
        tt, yy = simular(q)
        ax.plot(tt, yy["C"], color=cor, ls=ls, lw=1.8,
                label="sem autoteste" if c == 0 else f"{c*100:.0f}% testam")
        bx.plot(ks, [indicadores(q.com(K=k))["pico_corredor"] for k in ks], color=cor, ls=ls, lw=1.8)
        # leitos necessarios para o pico do corredor nao passar de 50
        k50 = brentq(lambda K: indicadores(q.com(K=K))["pico_corredor"] - 50, 200, 4000, xtol=1)
        print(f"cobertura {c}: leitos para corredor <= 50: {k50:.0f}; pico com 1000 leitos:"
              f" {indicadores(q.com(K=1000))['pico_corredor']:.0f}")
    ax.set(xlabel="dias desde 12/03/2020", ylabel="pacientes no corredor", xlim=(20, 140), ylim=(0, None))
    ax.set_title("a) 1.350 leitos", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    bx.axhline(50, color="black", lw=.8, ls=":")
    bx.set(xlabel="leitos disponíveis", ylabel="pico no corredor", xlim=(500, 1800), ylim=(0, 500))
    bx.set_title("b) pico conforme os leitos", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig("figuras/fig2_corredor.png"); plt.close(fig)

    # Figura 3: atraso no inicio da campanha
    base = indicadores(p)["corredor_dias"]
    dias = np.arange(0, 91, 5)
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for c, cor, ls in [(.1, AZUL, "--"), (.3, LARANJA, "-"), (.5, VERDE, "-.")]:
        r = [100 * (1 - indicadores(p.com(cobertura=c, inicio=d))["corredor_dias"] / base) for d in dias]
        ax.plot(dias, r, color=cor, ls=ls, lw=1.8, label=f"{c*100:.0f}% testam")
        print(c, dict(zip(dias.tolist(), np.round(r, 1).tolist())))
    ax.set(xlabel="início da campanha (dias desde 12/03/2020)", ylabel="redução do corredor (%)",
           xlim=(0, 90), ylim=(0, 100))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figuras/fig3_atraso.png"); plt.close(fig)

    # Falso negativo e repeticao do teste em 48 h
    q = p.com(cobertura=.3)
    rep = dict(sens=1 - (1 - q.sens) ** 2)
    tardio = q.sens * 2 + q.sens * (1 - q.sens) * 4
    rep["espera"] = tardio / rep["sens"]
    print("teste repetido:", rep)
    for nome, m in [("um teste", {}), ("um teste, b=0.5", dict(b=.5)), ("um teste, b=1", dict(b=1.)),
                    ("repete", rep), ("repete, b=0.5", dict(b=.5, **rep)), ("repete, b=1", dict(b=1., **rep))]:
        print(nome, round(100 * (1 - indicadores(q.com(**m))["corredor_dias"] / base), 1))

    # Incerteza: hipercubo latino, com novo ajuste em cada combinacao
    faixas = [("h", .015, .04), ("sigma", 1 / 4, 1 / 2), ("gama", 1 / 8, 1 / 5), ("omega", 1 / 11, 1 / 7),
              ("K", 1200, 1500), ("alfa", 6, 24), ("sens", .643, .760), ("espera", 1, 4),
              ("q", .1, .6), ("b", 0, .5), ("sintomaticos", .6, .9)]
    rng, n = np.random.default_rng(2026), 200
    u = np.array([(rng.permutation(n) + rng.random(n)) / n for _ in faixas]).T
    saida = []
    for linha in u:
        v = {k: a + (bb - a) * z for (k, a, bb), z in zip(faixas, linha)}
        s, e, _ = calibrar(Parametros(**v), x)
        i0 = indicadores(s); i3 = indicadores(s.com(cobertura=.3)); i30 = indicadores(s.com(cobertura=.3, inicio=45))
        saida.append([*v.values(), e, i0["pico_corredor"], 1 - i3["corredor_dias"] / i0["corredor_dias"],
                      1 - i30["corredor_dias"] / i0["corredor_dias"], 1 - i3["graves"] / i0["graves"]])
    saida = np.array(saida)
    np.savetxt("resultados/incerteza.csv", saida, delimiter=",", comments="",
               header=",".join([f[0] for f in faixas] + ["erro_ajuste", "pico_corredor_base",
                      "reducao_30pct", "reducao_30pct_dia45", "reducao_graves_30pct"]))
    m = len(faixas)
    for k, nome in enumerate(["erro", "pico corredor", "red 30% dia0", "red 30% dia45", "red graves"]):
        print(nome, np.percentile(saida[:, m + k], [5, 50, 95]).round(3), "max", saida[:, m + k].max().round(3))
    posto = lambda z: np.argsort(np.argsort(z))
    print({f[0]: round(np.corrcoef(posto(saida[:, j]), posto(saida[:, m + 2]))[0, 1], 2) for j, f in enumerate(faixas)})


if __name__ == "__main__":
    main()
