"""Discretização da ação para usar DQN.

O DQN escolhe UMA ação de um conjunto finito (uma saída da rede por ação).
O nosso braço recebe 4 torques contínuos em [-1, 1], então cada combinação de
níveis de torque vira uma ação discreta:

    níveis = (-1, 0, 1)             → 3⁴ =  81 ações
    níveis = (-1, -0.5, 0, 0.5, 1)  → 5⁴ = 625 ações
"""
import itertools

import gymnasium as gym
import numpy as np
from gymnasium import spaces

NIVEIS = {
    3: (-1.0, 0.0, 1.0),
    5: (-1.0, -0.5, 0.0, 0.5, 1.0),
}


class AcoesDiscretas(gym.ActionWrapper):
    """Transforma a ação contínua (4 torques) em Discrete(n_niveis ** 4)."""

    def __init__(self, env: gym.Env, n_niveis: int = 3):
        super().__init__(env)
        niveis = NIVEIS[n_niveis]
        n_juntas = env.action_space.shape[0]
        # tabela: índice da ação → vetor de 4 torques normalizados
        self.tabela = np.array(list(itertools.product(niveis, repeat=n_juntas)), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.tabela))

    def action(self, acao):
        return self.tabela[int(acao)]


class RegistroEpisodio(gym.Wrapper):
    """Acumula métricas do episódio e as entrega no `info` do último passo."""

    def reset(self, **kwargs):
        self._passos_violacao = 0
        self._dist_min = np.inf
        return self.env.reset(**kwargs)

    def step(self, acao):
        obs, r, term, trunc, info = self.env.step(acao)
        self._passos_violacao += int(info["violacao"])
        self._dist_min = min(self._dist_min, info["distancia"])
        if term or trunc:
            info["passos_violacao"] = self._passos_violacao
            info["dist_min"] = self._dist_min
        return obs, r, term, trunc, info
