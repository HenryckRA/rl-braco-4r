# Entrega final: DQN, PPO e SAC

Apresentação final em 03/12/2026. O DQN da Etapa 2 é apresentado junto, com a concordância do professor. O PPO é o algoritmo pedido. O SAC é um extra, motivado pelo diagnóstico do PPO.

- Slides: [`apresentacao_final.pdf`](apresentacao_final.pdf)
- Resumo escrito do projeto (ambiente, recompensa, DQN, PPO e SAC): [`resumo_do_projeto.pdf`](resumo_do_projeto.pdf)

## O que foi feito

| Método | Ação | Treino | Configuração |
|---|---|---|---|
| DQN 81 / 625 ações | Torques em 3 ou 5 níveis por motor | 500 mil passos × 3 sementes | [`scripts/treinar_dqn.py`](../../scripts/treinar_dqn.py) |
| PPO | Contínua (4 torques em [−1, 1]) | 1 milhão de passos × 3 sementes, 8 ambientes | [`scripts/treinar_ppo.py`](../../scripts/treinar_ppo.py): padrões do SB3, com `n_epochs=5` |
| SAC | Contínua | 500 mil passos × 3 sementes | [`scripts/treinar_sac.py`](../../scripts/treinar_sac.py): padrões do SB3 |

Todos usam o mesmo ambiente, a mesma recompensa e a mesma rede (2 × 256 neurônios). O teste é o mesmo para todos: 100 tentativas novas (sementes 10000–10099), sem exploração.

**Por que `n_epochs=5` no PPO.** Com os padrões do SB3 (10 épocas por lote), o PPO ficou em 42 cm de distância final mediana. Ele estacionava em ~250 mil passos, o desvio padrão da política caía de 1,0 para 0,07, e ele não aprendia a girar a base: no eixo y, a correlação entre a posição final da ponta e o alvo foi 0,01. Testamos 6 variantes por 300 mil passos: bônus de entropia, lotes maiores, gSDE, sem normalizar a recompensa e 5 épocas. Só as 5 épocas melhoraram nas duas sementes testadas. Os modelos do PPO padrão ficaram em `resultados/ppo_padrao_s*`, fora do git.

## Resultados

![Curvas de aprendizado](curva_aprendizado.png)

![Teste](avaliacao.png)

| Método | Tentativas de teste | Retorno médio | Distância final (mediana) | Passou a < 5 cm | Terminou a < 5 cm | Sucesso completo* | Erro de ângulo (mediana) | Passos em violação (média) |
|---|---|---|---|---|---|---|---|---|
| Torque zero | 100 | −293 | 86 cm | 0% | 0% | 0% | 72° | 117 |
| Aleatória | 100 | −282 | 82 cm | 0% | 0% | 0% | 64° | 104 |
| DQN 625 ações | 300 | −102 | 30 cm | 12% | 1% | 0% | 38° | 6,4 |
| DQN 81 ações | 300 | −63 | 16 cm | **30%** | **6%** | 0% | 23° | 0,95 |
| PPO padrão (10 épocas) | 300 | −119 | 42 cm | 3% | 0% | 0% | 32° | 5,6 |
| PPO ajustado (5 épocas) | 300 | −83 | 26 cm | 10% | 5% | 0,3% | 19° | 0,94 |
| **SAC** | 300 | **−51** | **15 cm** | 24% | 5% | **0,7%** | **14°** | **0,44** |

\*Sucesso completo = ponta a menos de 2 cm, ângulo a menos de 10° e braço praticamente parado. "Passou" usa a menor distância atingida na tentativa; "terminou", a distância no último passo. Tabela completa em [`avaliacao_resumo.csv`](avaliacao_resumo.csv), sem o PPO padrão, que foi avaliado antes do ajuste.

## Leitura

1. **SAC teve o melhor resultado geral.** Liderou em distância, ângulo, retorno, violações e sucessos (2 em 300), e aprendeu mais rápido (curva roxa). Ele junta o reaproveitamento de experiência do DQN (off-policy) com a ação contínua do PPO e mantém a exploração (máxima entropia).
2. **PPO: a ação contínua sozinha não bastou.** Com os padrões, ele foi pior que o DQN. Ajustado, chega menos perto que o DQN 81, mas **segura melhor quando chega**: das tentativas em que passou a menos de 5 cm, terminou lá em metade (5% de 10%), contra um quinto no DQN (6% de 30%).
3. **Ninguém para no alvo com frequência.** Terminar a menos de 5 cm fica entre 5 e 6% para DQN 81, PPO e SAC. O ambiente está correto (três algoritmos aprendem nele). O limite comum vem da recompensa: perto do alvo, ir de 3 cm para 1 cm muda a recompensa em só 0,02 por passo, e passar rápido pelo alvo quase não custa nada.

**Próximos passos:** moldar a recompensa (bônus perto do alvo e penalidade de velocidade perto dele), retreinando todos os métodos; currículo de tolerância (10 cm → 2 cm); HER.

## Simulação

As 3 primeiras tentativas de teste, as mesmas para todos, em tempo real. O alvo é a bola laranja.

| DQN 81 ações | DQN 625 ações |
|---|---|
| ![DQN 81](../etapa2/dqn81.gif) | ![DQN 625](dqn625.gif) |

| PPO ajustado | SAC |
|---|---|
| ![PPO](ppo.gif) | ![SAC](sac.gif) |

Todos os GIFs usam a semente 0 de cada método, exceto o DQN 81, que usa o modelo salvo em `docs/etapa2/modelo_dqn81` (semente 2).
