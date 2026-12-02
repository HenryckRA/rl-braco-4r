"""Abre o visualizador do MuJoCo e roda o braço.

Uso:
    python scripts/visualizar.py                      # ações aleatórias
    python scripts/visualizar.py resultados/sac_braco4.zip   # política treinada
    python scripts/visualizar.py resultados/dqn_n3_s2/modelo.zip   # DQN (Etapa 2)
"""
import sys
import time

import mujoco.viewer

from braco4 import Braco4Env

env = Braco4Env()
politica = None
if len(sys.argv) > 1 and "dqn" in sys.argv[1].lower():
    import json
    from pathlib import Path
    from stable_baselines3 import DQN
    from braco4.discreto import AcoesDiscretas
    cfg = Path(sys.argv[1]).with_name("config.json")
    niveis = json.loads(cfg.read_text())["niveis"] if cfg.exists() else 3
    env = AcoesDiscretas(env, niveis)  # DQN escolhe entre torques discretizados
    politica = DQN.load(sys.argv[1], device="cpu")
elif len(sys.argv) > 1:
    from stable_baselines3 import PPO, SAC
    algo = SAC if "sac" in sys.argv[1] else PPO
    politica = algo.load(sys.argv[1])

obs, _ = env.reset()
with mujoco.viewer.launch_passive(env.unwrapped.model, env.unwrapped.data) as viewer:
    while viewer.is_running():
        a = env.action_space.sample() if politica is None else politica.predict(obs, deterministic=True)[0]
        obs, r, term, trunc, info = env.step(a)
        viewer.sync()
        time.sleep(env.unwrapped.frame_skip * env.unwrapped.model.opt.timestep)
        if term or trunc:
            obs, _ = env.reset()
