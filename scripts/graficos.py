"""Gera os gráficos (DQN, PPO e SAC) a partir de resultados/ (rodar depois de treinar e avaliar).

Uso:
    python scripts/graficos.py

Saída em resultados/graficos/:
    curva_aprendizado.png  — retorno e distância final ao longo do treino
    avaliacao.png          — distância final nos 100 episódios de teste, por método
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("resultados")
OUT = RES / "graficos"
OUT.mkdir(exist_ok=True)

# paleta (dataviz: categóricas em ordem fixa; referências em tinta neutra)
COR = {"DQN 81 ações": "#2a78d6", "DQN 625 ações": "#eb6834", "PPO": "#1baa6b", "SAC": "#8a4fd0"}
TINTA, TINTA2, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "figure.facecolor": FUNDO,
                     "axes.facecolor": FUNDO, "axes.spines.top": False, "axes.spines.right": False})

GRADE_PASSOS = np.arange(10_000, 2_000_001, 10_000)  # até 2M: cobre DQN/SAC (500 mil) e PPO (1M)
JANELA = 50  # média móvel sobre os últimos 50 episódios


def curva(monitor_csv, coluna, escala=1.0):
    df = pd.read_csv(monitor_csv, skiprows=1)
    passos = df["l"].cumsum().to_numpy()
    valor = (df[coluna] * escala).rolling(JANELA, min_periods=10).mean().to_numpy()
    grade = GRADE_PASSOS[GRADE_PASSOS <= passos[-1]]
    return grade, np.interp(grade, passos, valor)


aval = pd.read_csv(RES / "avaliacao_episodios.csv")
ref = aval[aval.metodo.isin(["Aleatória", "Torque zero"])].groupby("metodo")

fig, eixos = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, (col, escala, titulo, col_aval) in zip(eixos, [
        ("r", 1.0, "Retorno por episódio (maior = melhor)", "retorno"),
        ("distancia", 100.0, "Distância final ao alvo, cm (menor = melhor)", "dist_final_cm")]):
    for nome, padrao in [("DQN 81 ações", "dqn_n3_s*"), ("DQN 625 ações", "dqn_n5_s*"), ("PPO", "ppo_s*"), ("SAC", "sac_s*")]:
        curvas = [curva(p / "monitor.csv", col, escala) for p in sorted(RES.glob(padrao))
                  if (p / "monitor.csv").exists()]
        if not curvas:
            continue
        m = min(len(c[0]) for c in curvas)
        x = curvas[0][0][:m] / 1000
        ys = np.array([c[1][:m] for c in curvas])
        ax.fill_between(x, ys.min(0), ys.max(0), color=COR[nome], alpha=0.18, linewidth=0)
        ax.plot(x, ys.mean(0), color=COR[nome], linewidth=2)
        ax.annotate(nome, (x[-1], ys.mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                    color=TINTA, fontsize=10, va="center")
    vals = {nome: g[col_aval].mean() for nome, g in ref}
    for nome, v in vals.items():
        ax.axhline(v, color=TINTA2, linestyle="--" if nome == "Aleatória" else ":", linewidth=1.5)
    if vals:  # as duas referências ficam quase sobrepostas: um rótulo só
        texto = " · ".join(f"{n} {v:.0f}" for n, v in vals.items())
        y = max(vals.values()) if col == "distancia" else max(vals.values())
        ax.annotate(f"Referências: {texto}", (0.5, y), xycoords=("axes fraction", "data"),
                    xytext=(0, 6 if col == "r" else -14), textcoords="offset points",
                    ha="center", color=TINTA2, fontsize=10)
    ax.set_title(titulo, loc="left", fontsize=13, color=TINTA)
    ax.set_xlabel("Passos de treino (mil)")
    ax.grid(axis="y", color=GRADE)
fig.text(0.01, 0.005, "Linha = média de 3 sementes (média móvel de 50 episódios); faixa = pior e melhor semente. "
         "No treino o agente explora\n(DQN: 5% de ações aleatórias; PPO/SAC: torque sorteado em torno da média); "
         "a comparação justa é o teste, sem exploração.", fontsize=9.5, color=TINTA2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "curva_aprendizado.png", dpi=160)

# --- avaliação: distribuição da distância final nos 100 episódios de teste
ordem = ["Torque zero", "Aleatória", "DQN 625 ações", "DQN 81 ações", "PPO", "SAC"]
ordem = [o for o in ordem if o in set(aval.metodo)]
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, nome in enumerate(ordem):
    d = aval.loc[aval.metodo == nome, "dist_final_cm"].to_numpy()
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    cor = COR.get(nome, TINTA2)
    ax.plot([q1, q3], [i, i], color=cor, linewidth=10, solid_capstyle="round", alpha=0.35)
    ax.plot(med, i, "o", color=cor, markersize=10, markeredgecolor=FUNDO, markeredgewidth=2)
    ax.annotate(f"mediana {med:.0f} cm", (q3, i), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=10, color=TINTA)
ax.set_yticks(range(len(ordem)), ordem)
ax.set_xlabel("Distância final ao alvo (cm) — ponto = mediana, barra = 50% central dos episódios")
ax.set_title("Teste em 100 episódios novos (mesmos alvos para todos)", loc="left", fontsize=13)
ax.grid(axis="x", color=GRADE)
ax.set_xlim(left=0)
fig.tight_layout()
fig.savefig(OUT / "avaliacao.png", dpi=160)
print("Gráficos salvos em", OUT)
