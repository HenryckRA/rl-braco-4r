"""Etapa 3: treina um PPO (Stable-Baselines3) no braço de 4 juntas com ação CONTÍNUA.

Uso:
    python scripts/treinar_ppo.py --passos 50000 --seed 0       # teste rápido (cronometrar)
    python scripts/treinar_ppo.py --passos 1000000 --seed 0     # treino completo

Saída em resultados/ppo_s{seed}/:
    modelo.zip        — rede treinada
    vecnormalize.pkl  — estatísticas de normalização da observação (OBRIGATÓRIO no teste)
    monitor.csv       — uma linha por episódio de treino (os 8 ambientes juntos, em ordem de tempo)
    config.json
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from braco4 import Braco4Env
from braco4.discreto import RegistroEpisodio

N_ENVS = 8
# Padrões do SB3 para PPO; n_steps=256 por ambiente × 8 ambientes = 2048 por atualização.
HIPER = dict(
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=5,               # ajuste: 10 → 5 (ver testes de 300 mil passos)
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    policy_kwargs=dict(net_arch=[256, 256]),  # mesmo tamanho de rede do DQN
)
INFO = ("distancia", "dist_min", "erro_angulo", "sucesso", "passos_violacao")


def juntar_monitores(pasta):
    """make_vec_env grava 0.monitor.csv ... 7.monitor.csv; junta num monitor.csv só, ordenado por tempo."""
    partes = sorted(pasta.glob("[0-9]*.monitor.csv"))
    df = pd.concat([pd.read_csv(p, skiprows=1) for p in partes]).sort_values("t")
    with open(pasta / "monitor.csv", "w", newline="") as f:
        f.write('#{"juntado_de": %d}\n' % len(partes))  # 1ª linha de comentário, igual ao Monitor
        df.to_csv(f, index=False)
    for p in partes:
        p.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)  # rede pequena: 1 thread é mais rápido e permite rodar treinos juntos
    pasta = Path("resultados") / f"ppo_s{args.seed}"
    pasta.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(lambda: RegistroEpisodio(Braco4Env()), n_envs=N_ENVS, seed=args.seed,
                       monitor_dir=str(pasta), monitor_kwargs=dict(info_keywords=INFO))
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    modelo = PPO("MlpPolicy", env, seed=args.seed, verbose=0, device="cpu", **HIPER)
    print(f"PPO | ação contínua (4 torques) | {N_ENVS} ambientes | {args.passos} passos")

    t0 = time.time()
    modelo.learn(total_timesteps=args.passos, progress_bar=False)
    minutos = (time.time() - t0) / 60
    modelo.save(pasta / "modelo")
    env.save(str(pasta / "vecnormalize.pkl"))
    env.close()
    juntar_monitores(pasta)

    (pasta / "config.json").write_text(json.dumps(
        {"algoritmo": "PPO", "passos": args.passos, "seed": args.seed, "n_envs": N_ENVS,
         "minutos": round(minutos, 1), "passos_por_s": round(args.passos / (minutos * 60)),
         "hiperparametros": {k: str(v) for k, v in HIPER.items()}}, indent=2))
    print(f"Concluído em {minutos:.1f} min ({args.passos / (minutos * 60):.0f} passos/s) → {pasta}")
