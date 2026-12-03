"""Etapa 3: treina um SAC (Stable-Baselines3) no braço de 4 juntas com ação CONTÍNUA.

SAC = Soft Actor-Critic: off-policy (reaproveita a experiência num buffer, como o DQN)
e de máxima entropia (é recompensado por manter a política variada, o que evita o
colapso de exploração que travou o PPO).

Uso:
    python scripts/treinar_sac.py --passos 20000 --seed 99      # teste rápido (cronometrar)
    python scripts/treinar_sac.py --passos 500000 --seed 0      # treino completo (mesmo orçamento do DQN)

Saída em resultados/sac_s{seed}/:
    modelo.zip   — redes treinadas
    monitor.csv  — uma linha por episódio de treino
    config.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from braco4 import Braco4Env
from braco4.discreto import RegistroEpisodio

# Padrões do SB3 para SAC, com a mesma rede do DQN e do PPO.
HIPER = dict(
    learning_rate=3e-4,
    buffer_size=1_000_000,
    learning_starts=10_000,   # primeiros 10 mil passos com ações aleatórias, para encher o buffer
    batch_size=256,
    gamma=0.99,
    tau=0.005,                # atualização suave das redes-alvo
    train_freq=1,
    gradient_steps=1,
    ent_coef="auto",          # peso da entropia ajustado sozinho durante o treino
    policy_kwargs=dict(net_arch=[256, 256]),
)
INFO = ("distancia", "dist_min", "erro_angulo", "sucesso", "passos_violacao")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)  # rede pequena: 1 thread é mais rápido e permite rodar treinos juntos
    pasta = Path("resultados") / f"sac_s{args.seed}"
    pasta.mkdir(parents=True, exist_ok=True)

    env = Monitor(RegistroEpisodio(Braco4Env()), str(pasta / "monitor.csv"), info_keywords=INFO)
    modelo = SAC("MlpPolicy", env, seed=args.seed, verbose=0, device="cpu", **HIPER)
    print(f"SAC | ação contínua (4 torques) | {args.passos} passos")

    t0 = time.time()
    modelo.learn(total_timesteps=args.passos, progress_bar=False)
    minutos = (time.time() - t0) / 60
    modelo.save(pasta / "modelo")

    (pasta / "config.json").write_text(json.dumps(
        {"algoritmo": "SAC", "passos": args.passos, "seed": args.seed,
         "minutos": round(minutos, 1), "passos_por_s": round(args.passos / (minutos * 60)),
         "hiperparametros": {k: str(v) for k, v in HIPER.items()}}, indent=2))
    print(f"Concluído em {minutos:.1f} min ({args.passos / (minutos * 60):.0f} passos/s) → {pasta}")
