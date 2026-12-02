"""Etapa 2: treina um DQN (Stable-Baselines3) no braço de 4 juntas com ações discretizadas.

Uso:
    python scripts/treinar_dqn.py --niveis 3 --passos 300000 --seed 0
    python scripts/treinar_dqn.py --niveis 5 --passos 300000 --seed 0

Saída em resultados/dqn_n{niveis}_s{seed}/:
    modelo.zip   — rede treinada
    monitor.csv  — uma linha por episódio de treino (retorno, duração, distância final...)
"""
import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from braco4 import Braco4Env
from braco4.discreto import AcoesDiscretas, RegistroEpisodio

# Hiperparâmetros: mesmos nomes do dqn.yml da atividade de Atari, ajustados para
# observação vetorial (MlpPolicy em vez de CnnPolicy) e episódios curtos.
HIPER = dict(
    learning_rate=5e-4,
    buffer_size=200_000,
    learning_starts=5_000,
    batch_size=128,
    gamma=0.99,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,
    exploration_fraction=0.2,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[256, 256]),
)


def criar_env(n_niveis, pasta=None):
    env = RegistroEpisodio(AcoesDiscretas(Braco4Env(), n_niveis))
    if pasta is not None:
        env = Monitor(env, str(pasta / "monitor.csv"),
                      info_keywords=("distancia", "dist_min", "erro_angulo", "sucesso", "passos_violacao"))
    return env


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--niveis", type=int, choices=[3, 5], default=3)
    ap.add_argument("--passos", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)  # rede pequena: 1 thread é mais rápido e permite rodar 2 treinos juntos
    pasta = Path("resultados") / f"dqn_n{args.niveis}_s{args.seed}"
    pasta.mkdir(parents=True, exist_ok=True)

    env = criar_env(args.niveis, pasta)
    modelo = DQN("MlpPolicy", env, seed=args.seed, verbose=0, **HIPER)
    print(f"DQN | {args.niveis} níveis por junta → {env.action_space.n} ações | {args.passos} passos")

    t0 = time.time()
    modelo.learn(total_timesteps=args.passos, progress_bar=False)
    minutos = (time.time() - t0) / 60
    modelo.save(pasta / "modelo")

    (pasta / "config.json").write_text(json.dumps(
        {"niveis": args.niveis, "n_acoes": int(env.action_space.n), "passos": args.passos,
         "seed": args.seed, "minutos": round(minutos, 1),
         "hiperparametros": {k: str(v) for k, v in HIPER.items()}}, indent=2))
    print(f"Concluído em {minutos:.1f} min → {pasta}")
