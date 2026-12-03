"""Avalia os DQNs, PPOs e SACs treinados e duas referências nos MESMOS 100 episódios (alvos e poses iguais).

Referências:
    aleatória    — torques contínuos sorteados a cada passo
    torque zero  — não faz nada (o braço cai pela gravidade)

Uso:
    python scripts/avaliar.py                 # avalia tudo em resultados/dqn_*, ppo_* e sac_*
    python scripts/avaliar.py --episodios 100

Saída:
    resultados/avaliacao_episodios.csv  — uma linha por episódio e método
    resultados/avaliacao_resumo.csv     — médias por método (sementes agrupadas)
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO, SAC

from braco4 import Braco4Env
from braco4.discreto import AcoesDiscretas, RegistroEpisodio

SEMENTE_AVAL = 10_000  # episódios de avaliação usam sementes 10000..10099 (nunca vistas no treino)


def rodar(env, politica, n_ep):
    linhas = []
    for i in range(n_ep):
        obs, _ = env.reset(seed=SEMENTE_AVAL + i)
        env.action_space.seed(SEMENTE_AVAL + i)
        ret, fim = 0.0, False
        while not fim:
            obs, r, term, trunc, info = env.step(politica(obs))
            ret += r
            fim = term or trunc
        linhas.append({"episodio": i, "retorno": ret,
                       "dist_final_cm": 100 * info["distancia"], "dist_min_cm": 100 * info["dist_min"],
                       "erro_ang_final_graus": np.degrees(info["erro_angulo"]),
                       "sucesso": info["sucesso"], "perto_5cm": info["distancia"] < 0.05,
                       "passos_violacao": info["passos_violacao"]})
    return linhas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodios", type=int, default=100)
    args = ap.parse_args()

    todos = []
    # referências (ação contínua)
    env = RegistroEpisodio(Braco4Env())
    for nome, pol in [("Aleatória", lambda o: env.action_space.sample()),
                      ("Torque zero", lambda o: np.zeros(4))]:
        for l in rodar(env, pol, args.episodios):
            todos.append({"metodo": nome, "seed": 0, **l})

    # DQNs treinados
    for pasta in sorted(Path("resultados").glob("dqn_n*_s*")):
        if not (pasta / "modelo.zip").exists():
            continue
        cfg = json.loads((pasta / "config.json").read_text())
        env = RegistroEpisodio(AcoesDiscretas(Braco4Env(), cfg["niveis"]))
        modelo = DQN.load(pasta / "modelo", device="cpu")
        pol = lambda o: int(modelo.predict(o, deterministic=True)[0])
        nome = f"DQN {cfg['n_acoes']} ações"
        for l in rodar(env, pol, args.episodios):
            todos.append({"metodo": nome, "seed": cfg["seed"], **l})
        print("avaliado:", pasta.name)

    # PPOs treinados (ação contínua). A rede foi treinada vendo a observação normalizada,
    # então aplica-se a MESMA normalização salva no treino (congelada: training=False).
    for pasta in sorted(Path("resultados").glob("ppo_s*")):
        if not (pasta / "modelo.zip").exists():
            continue
        cfg = json.loads((pasta / "config.json").read_text())
        with open(pasta / "vecnormalize.pkl", "rb") as f:
            vn = pickle.load(f)
        vn.training, vn.norm_reward = False, False
        env = RegistroEpisodio(Braco4Env())
        modelo = PPO.load(pasta / "modelo", device="cpu")
        pol = lambda o: modelo.predict(vn.normalize_obs(o), deterministic=True)[0]
        for l in rodar(env, pol, args.episodios):
            todos.append({"metodo": "PPO", "seed": cfg["seed"], **l})
        print("avaliado:", pasta.name)

    # SACs treinados (ação contínua, sem normalização da observação)
    for pasta in sorted(Path("resultados").glob("sac_s*")):
        if not (pasta / "modelo.zip").exists():
            continue
        cfg = json.loads((pasta / "config.json").read_text())
        env = RegistroEpisodio(Braco4Env())
        modelo = SAC.load(pasta / "modelo", device="cpu")
        pol = lambda o: modelo.predict(o, deterministic=True)[0]
        for l in rodar(env, pol, args.episodios):
            todos.append({"metodo": "SAC", "seed": cfg["seed"], **l})
        print("avaliado:", pasta.name)

    df = pd.DataFrame(todos)
    df.to_csv("resultados/avaliacao_episodios.csv", index=False)
    resumo = df.groupby("metodo").agg(
        episodios=("retorno", "size"),
        retorno_medio=("retorno", "mean"),
        dist_final_mediana_cm=("dist_final_cm", "median"),
        dist_final_media_cm=("dist_final_cm", "mean"),
        dist_min_mediana_cm=("dist_min_cm", "median"),
        erro_ang_mediano_graus=("erro_ang_final_graus", "median"),
        taxa_perto_5cm=("perto_5cm", "mean"),
        taxa_sucesso=("sucesso", "mean"),
        passos_violacao_medio=("passos_violacao", "mean"),
    ).round(3)
    resumo.to_csv("resultados/avaliacao_resumo.csv")
    print(resumo.to_string())
