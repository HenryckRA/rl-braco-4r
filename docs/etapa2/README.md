# Etapa 2: resultados do DQN

## O que foi feito

**DQN com torques discretizados.** O DQN escolhe uma ação de um conjunto finito, e o braço recebe 4 torques contínuos. Então cada torque foi limitado a alguns níveis, e cada combinação dos 4 motores virou uma ação:

| Configuração | Níveis por motor (fração do torque máximo) | Ações possíveis |
|---|---|---|
| DQN 81 ações | −1, 0, +1 | 3⁴ = 81 |
| DQN 625 ações | −1, −0,5, 0, +0,5, +1 | 5⁴ = 625 |

**Ajuste na recompensa.** Na Etapa 1, violar o limite (junta rápida demais ou ponta abaixo do chão) dava −10 e encerrava a tentativa. Isso podia premiar "se sabotar": encerrar cedo saía mais barato do que continuar acumulando −distância. Agora a violação custa **−1 a cada passo em que acontece** e **só o sucesso encerra** a tentativa.

**Treino.** Stable-Baselines3 `DQN`, com os mesmos hiperparâmetros da atividade de Atari adaptados para vetor de estado (`MlpPolicy` 256×256). O detalhe está em [`scripts/treinar_dqn.py`](../../scripts/treinar_dqn.py). Foram 500 mil passos por treino (2.500 tentativas de 4 s) e 3 sementes por configuração, o que dá 6 treinos. Cada treino levou 8 min (81 ações) ou 14 min (625 ações) numa CPU.

**Teste.** 100 tentativas novas (sementes 10000–10099, nunca vistas no treino), com **os mesmos alvos e poses iniciais para todos os métodos**. O DQN usa a ação de maior Q, sem exploração. Duas referências entram para comparação: torques aleatórios e torque zero.

## Resultados

![Curvas de aprendizado](curva_aprendizado.png)

![Avaliação](avaliacao.png)

| Método | Tentativas de teste | Retorno médio | Distância final (mediana) | Menor distância na tentativa (mediana) | Terminou a < 5 cm | Sucesso completo* | Passos em violação (média) |
|---|---|---|---|---|---|---|---|
| Torque zero | 100 | −293 | 86 cm | 48 cm | 0% | 0% | 117 |
| Aleatória | 100 | −282 | 82 cm | 46 cm | 0% | 0% | 104 |
| DQN 625 ações | 300 (3 sementes × 100) | −102 | 30 cm | 17 cm | 1% | 0% | 6 |
| **DQN 81 ações** | 300 (3 sementes × 100) | **−63** | **16 cm** | **8 cm** | **6%** | 0% | **1** |

\*Sucesso completo = menos de 2 cm, menos de 10° de erro no ângulo e braço praticamente parado. Tabela completa em [`avaliacao_resumo.csv`](avaliacao_resumo.csv).

## Leitura

1. **O DQN aprende.** Com 81 ações, a distância final cai de 82 cm (aleatória) para 16 cm, e o tempo em violação vai de 104 para 1 passo por tentativa.
2. **Mais ações piorou.** Com 625 ações, ele aprende mais devagar e de forma mais instável (faixa larga entre sementes no gráfico). Há 7,7 vezes mais valores Q para estimar por estado, e cada ação é experimentada menos vezes. É a "maldição da dimensionalidade" de discretizar: o número de ações cresce como níveis^motores.
3. **Ele passa perto, mas não para no alvo.** A menor distância (8 cm) é metade da distância final (16 cm). Em 30% das tentativas a ponta chegou a menos de 5 cm, mas só em 6% terminou lá. Com torques "tudo ou nada", ele não consegue aplicar o torque exato que segura o braço contra a gravidade, então passa do ponto e oscila. Por isso o sucesso completo, que exige parar, ficou em 0%.

**Conclusão:** o DQN resolve parte do problema (aproximar e evitar violações), mas a discretização é o gargalo para chegar e parar. Isso motiva os algoritmos de ação contínua (PPO, SAC) da próxima etapa.

## Simulação

As 3 primeiras tentativas de teste (as mesmas para os dois), em tempo real:

| DQN 81 ações | Torques aleatórios |
|---|---|
| ![DQN](dqn81.gif) | ![Aleatória](aleatoria.gif) |

O DQN leva a ponta para perto do alvo (bola laranja) e fica oscilando em volta dele. Com torques aleatórios o braço desaba; como as colisões estão desligadas na simulação, ele atravessa o chão, e cada passo assim conta como violação.

## Arquivos

- `curva_aprendizado.png`, `avaliacao.png`: gráficos acima
- `avaliacao_resumo.csv`: métricas de teste por método
- `dqn81.gif`, `aleatoria.gif`: simulações acima (`scripts/gravar_gif.py`)
- `modelo_dqn81/`: o DQN de 81 ações (semente 2, a melhor no teste) para assistir no visualizador
