# Ensinando um braço robótico de 4 juntas a alcançar alvos com Aprendizado por Reforço

Projeto da disciplina **GBC063 — Inteligência Artificial** (UFU/FACOM), Prof. Marcelo Albertini.

**Dupla:** Henrique Rodrigues Alves · Lucas Lara Carvalho

Em vez de programar o caminho do braço ponto a ponto, um agente de RL aprende por tentativa e erro **quanta força (torque) aplicar em cada motor** para levar a ponta até um alvo no espaço, chegando com o ângulo pedido (por exemplo, por cima). O agente não conhece as equações do robô: só observa o estado, age e recebe recompensa. A física é simulada no [MuJoCo](https://mujoco.org).

## O braço

4 juntas rotativas: **1 base** (gira em torno do eixo vertical), **2 ombro**, **3 cotovelo** e **4 punho** (sobem e descem o braço). O alvo tem 4 requisitos (x, y, z e o ângulo de chegada) para 4 juntas, então não há redundância.

## Formulação (MDP)

| | Definição |
|---|---|
| **Estado** `sₜ ∈ ℝ²¹` | `cos qᵢ, sin qᵢ` (8), velocidades `q̇ᵢ` (4), posição do alvo (3), `cos φ*, sin φ*` (2), erro de posição `Δp` (3), erro de ângulo `Δφ` (1) |
| **Ação** `aₜ ∈ [−1, 1]⁴` | Torque normalizado de cada motor: `τᵢ = τmax,ᵢ · aᵢ` (contínua); o agente decide a cada 20 ms |
| **Recompensa** | `rₜ = −d − w·|Δφ| − λ‖aₜ‖² + Rsuc − Rlim` |
| **Sucesso** | `d < 2 cm`, `|Δφ| < 10°` e braço praticamente parado → bônus e fim da tentativa |
| **Violação** | Junta acima da velocidade máxima ou ponta abaixo do chão → −1 a cada passo em violação (não encerra a tentativa) |
| **Duração** | Até 200 decisões (4 s) |

O alvo é gerado a partir de uma pose aleatória do próprio braço, o que garante que ele é alcançável com o ângulo pedido.

Algoritmos (Stable-Baselines3): **DQN** com torques discretizados (Etapa 2), **PPO** com ação contínua (pedido na entrega final) e **SAC** com ação contínua (extra).

## Resultado final

Mesmo teste para todos: 100 tentativas novas (sementes 10000–10099). DQN, PPO e SAC: 3 sementes × 100 tentativas.

| Método | Distância final (mediana) | Terminou a < 5 cm | Sucesso completo | Erro de ângulo (mediana) |
|---|---|---|---|---|
| Torques aleatórios | 82 cm | 0% | 0% | 64° |
| DQN 81 ações | 16 cm | 6% | 0% | 23° |
| PPO (5 épocas por lote) | 26 cm | 5% | 0,3% | 19° |
| **SAC** | **15 cm** | 5% | **0,7%** | **14°** |

Detalhes, gráficos e GIFs em [`docs/final`](docs/final).

| DQN 81 ações | PPO | SAC |
|---|---|---|
| ![DQN](docs/etapa2/dqn81.gif) | ![PPO](docs/final/ppo.gif) | ![SAC](docs/final/sac.gif) |

## Estrutura

```
├── docs/
│   ├── etapa1/              # apresentação da Etapa 1 (PDF)
│   ├── etapa2/              # resultados do DQN: gráficos, tabela e modelo treinado
│   └── final/               # entrega final: slides, resumo, gráficos e GIFs (DQN, PPO, SAC)
├── src/braco4/
│   ├── braco4.xml           # modelo do braço no MuJoCo (elos, juntas, motores)
│   ├── ambiente.py          # ambiente Gymnasium Braco4-v0 (estado, ação, recompensa)
│   └── discreto.py          # discretização dos torques para o DQN
├── scripts/
│   ├── treinar.py           # treino PPO/SAC simples da Etapa 1 (substituído pelos dois abaixo)
│   ├── treinar_dqn.py       # treino DQN (Etapa 2)
│   ├── treinar_ppo.py       # treino PPO (entrega final)
│   ├── treinar_sac.py       # treino SAC (entrega final)
│   ├── avaliar.py           # teste em 100 tentativas + referências
│   ├── graficos.py          # curvas de aprendizado e gráfico de teste
│   ├── gravar_gif.py        # GIF das tentativas de teste
│   └── visualizar.py        # abre o visualizador 3D do MuJoCo
└── tests/
    └── test_ambiente.py     # checagem da API Gymnasium e sanidade da física
```

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
pytest                                            # valida o ambiente
python scripts/visualizar.py                      # braço com ações aleatórias (3D)

# Etapa 2: DQN (8–15 min por treino numa CPU)
python scripts/treinar_dqn.py --niveis 3 --seed 0   # 81 ações
python scripts/treinar_dqn.py --niveis 5 --seed 0   # 625 ações
python scripts/avaliar.py                          # testa tudo em resultados/
python scripts/graficos.py                         # gera resultados/graficos/*.png
python scripts/visualizar.py docs/etapa2/modelo_dqn81/modelo.zip   # assistir o DQN (janela 3D)
python scripts/gravar_gif.py docs/etapa2/modelo_dqn81/modelo.zip --saida dqn81.gif   # GIF

# Entrega final: PPO (~7–17 min por semente) e SAC (~2 h 15 por semente)
python scripts/treinar_ppo.py --passos 1000000 --seed 0
python scripts/treinar_sac.py --passos 500000 --seed 0
python scripts/avaliar.py && python scripts/graficos.py
python scripts/gravar_gif.py resultados/sac_s0/modelo.zip --saida sac.gif
```

## Entregas

- [x] **Etapa 1 (29/10/2026):** descrição do problema: ambiente/estado, ações e recompensas ([`docs/etapa1`](docs/etapa1))
- [x] **Etapa 2 (17/11/2026):** DQN com torques discretizados: resultados e gráficos ([`docs/etapa2`](docs/etapa2))
- [x] **Entrega final (03/12/2026):** PPO (pedido) e SAC (extra), comparados com o DQN no mesmo teste ([`docs/final`](docs/final))
