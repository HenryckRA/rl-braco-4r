# Leia primeiro: onde estamos e o que falta (entrega de 03/12: PPO)

## 1. O que tem neste zip

Este zip é o repositório completo **como ficou depois da Etapa 2 (DQN)**. O GitHub (`HenryckRA/rl-braco-4r`) ainda **não** tem estes arquivos: lá está só o PDF da apresentação da Etapa 2, na pasta errada (`docs/etapa1/`).

| Arquivo | O que é | Status no GitHub |
|---|---|---|
| `src/braco4/ambiente.py` | Ambiente do braço (estado, ação, recompensa) | **Desatualizado**: falta a mudança da violação (ver 2) |
| `src/braco4/braco4.xml` | Modelo do braço no MuJoCo | Igual |
| `src/braco4/discreto.py` | Discretiza os torques para o DQN (3 níveis = 81 ações; 5 = 625) | Falta |
| `scripts/treinar_dqn.py` | Treina o DQN | Falta |
| `scripts/avaliar.py` | Testa tudo em 100 tentativas fixas + referências | Falta |
| `scripts/graficos.py` | Gera curva de aprendizado e gráfico de teste | Falta |
| `scripts/gravar_gif.py` | Gera GIF do braço | Falta |
| `scripts/treinar.py` | Treino PPO/SAC **antigo e simples** (Etapa 1) | Igual; serve de ponto de partida, mas ver 4 |
| `docs/etapa2/` | Gráficos, tabela, GIFs, modelo DQN e texto da Etapa 2 | Falta |
| `resultados/` | Os 6 DQNs treinados + logs + avaliação (não vai pro GitHub, está no `.gitignore`) | — |

## 2. A única mudança no ambiente desde a Etapa 1

Em `src/braco4/ambiente.py`:

- **Linha 40:** `r_limite=1.0`, agora a penalidade é **por passo**.
- **Linha 125:** `terminated = bool(sucesso)`.

Violar um limite (junta acima de 10 rad/s ou ponta abaixo do chão) agora custa **−1 a cada passo e não encerra** a tentativa. **Só o sucesso encerra.** Antes, a violação dava −10 e encerrava, e isso podia premiar o agente por "se sabotar". O PPO **tem que usar esta versão**, senão a comparação com o DQN não vale.

## 3. Resultado do DQN (para comparar com o PPO)

Teste em 100 tentativas fixas (sementes 10000–10099). Nos DQNs, 3 sementes × 100 = 300 tentativas.

| Método | Distância final (mediana) | Passou a < 5 cm | Terminou a < 5 cm | Sucesso completo |
|---|---|---|---|---|
| Torque zero | 86 cm | 0% | 0% | 0% |
| Aleatória | 82 cm | 0% | 0% | 0% |
| DQN 625 ações | 30 cm | 12% | 1% | 0% |
| DQN 81 ações | 16 cm | 30% | 6% | 0% |

**Conclusão da Etapa 2:** o DQN se aproxima do alvo mas não para nele. Com só 3 níveis de torque, ele não aplica a força exata que segura o braço contra a gravidade, então passa do ponto e oscila. **A hipótese para o PPO:** com torque contínuo, ele deve fechar a diferença entre "passou perto" (30%) e "terminou perto" (6%).

## 4. O que fazer para o PPO (entrega 03/12)

### 4.1 Instalar e conferir (uns 10 min)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -e .
pytest                            # tem que dar 6 passed
```

### 4.2 Criar `scripts/treinar_ppo.py`

Copie `scripts/treinar_dqn.py` e adapte. O que muda:

1. **Sem `AcoesDiscretas`**: o PPO usa a ação contínua do ambiente direto (4 torques entre −1 e +1).
2. **Vários ambientes em paralelo**: `make_vec_env(...)` com `n_envs=8`, como na atividade de A2C da disciplina. Mantenha o `Monitor` com os mesmos `info_keywords` para gerar o `monitor.csv`. Esta montagem foi testada e funciona:
   ```python
   env = make_vec_env(lambda: RegistroEpisodio(Braco4Env()), n_envs=8, seed=args.seed,
                      monitor_dir=str(pasta),
                      monitor_kwargs=dict(info_keywords=("distancia", "dist_min", "erro_angulo",
                                                         "sucesso", "passos_violacao")))
   env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
   ```
   Com `monitor_dir`, sai um `monitor.csv` por ambiente (`0.monitor.csv`, `1.monitor.csv`...). Para a curva, junte todos e ordene pelo tempo (coluna `t`).
3. **`VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)`**: no MuJoCo, o PPO costuma aprender mal sem isso. Também está na atividade de A2C.
4. **Salvar as estatísticas de normalização** junto do modelo: `env.save(pasta / "vecnormalize.pkl")`. Sem elas o modelo não funciona no teste.
5. **Hiperparâmetros para começar**: os padrões do SB3 já são razoáveis (`learning_rate=3e-4`, `n_steps=2048` dividido entre os 8 ambientes, ou seja `n_steps=256`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`), com `policy_kwargs=dict(net_arch=[256, 256])` para ficar igual ao DQN.
6. **Pasta de saída**: `resultados/ppo_s{seed}/`, com `modelo.zip`, `vecnormalize.pkl`, `monitor.csv` e `config.json`.

**Antes do treino longo:** rode 50 mil passos e cronometre. Num teste rápido, essa configuração rodou a ~1.800 passos/s numa CPU (1 thread), ou seja, ~9 min por milhão de passos. Depois rode **1 milhão de passos por semente, 3 sementes (0, 1, 2)**. O PPO usa cada experiência uma vez só, então precisa de mais passos que o DQN (500 mil). Se a curva ainda estiver subindo no fim, vale 2 milhões.

### 4.3 Incluir o PPO na avaliação e nos gráficos

- **`scripts/avaliar.py`**: acrescente um laço igual ao dos DQNs (a partir da linha 60) para `resultados/ppo_s*`. A diferença: carregar o `VecNormalize` salvo, com `training=False` e `norm_reward=False`, e normalizar a observação antes do `predict(obs, deterministic=True)`. Use as **mesmas sementes de teste** (linhas 32–33). É isso que torna a comparação justa.
- **`scripts/graficos.py`**: acrescente `"PPO"` no dicionário de cores (linha 21), nas curvas (linha 47, que hoje busca só `dqn_n{n}_s*`) e na lista `ordem` do gráfico de teste (linha 76).

### 4.4 O que mostrar na quinta

- O mesmo gráfico de teste, agora com uma linha do PPO, comparada ao DQN 81 e às referências.
- **As métricas que importam:** "terminou a < 5 cm" e "sucesso completo". A distância sozinha não mostra se o problema do DQN foi resolvido.
- **Se o sucesso continuar 0%**, não é fracasso: o critério é bem exigente (< 2 cm, < 10° e parado). O ponto é ver se a diferença entre passou perto e terminou perto diminuiu.
- 2 slides, no mesmo estilo da Etapa 2.

## 5. Organizar o GitHub (quem estiver com o repositório clonado)

1. Copie o conteúdo deste zip por cima da pasta do repositório. A pasta `resultados/` é ignorada pelo git, então não sobe.
2. Mova `docs/etapa1/apresentacao_etapa2_.pdf` para `docs/etapa2/apresentacao_etapa2.pdf`.
3. `git add .`, depois `git commit -m "Etapa 2: DQN (código, resultados e ambiente atualizado)"` e `git push`.

## 6. Comandos úteis

```bash
python scripts/treinar_dqn.py --niveis 3 --passos 100000 --seed 0    # DQN rápido (~2 min)
python scripts/avaliar.py                                            # testa tudo em resultados/
python scripts/graficos.py                                           # gráficos em resultados/graficos/
python scripts/visualizar.py docs/etapa2/modelo_dqn81/modelo.zip     # ver o DQN em 3D
```
