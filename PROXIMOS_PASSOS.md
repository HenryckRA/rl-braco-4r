# Estado do projeto e próximos passos

**Situação (03/12/2026):** projeto entregue. DQN (Etapa 2), PPO e SAC treinados com 3 sementes cada e avaliados no mesmo teste de 100 tentativas. Resultados, slides e resumo em [`docs/final`](docs/final).

## O que ficou em aberto

Nenhum método para no alvo com frequência: terminar a menos de 5 cm fica entre 5% e 6% para DQN 81, PPO e SAC. A causa provável é a recompensa (`src/braco4/ambiente.py`, linha 111):

- Perto do alvo, a diferença é pequena: ir de 3 cm para 1 cm muda a recompensa em só 0,02 por passo.
- Não há penalidade de velocidade: passar rápido pelo alvo custa quase o mesmo que parar nele.
- O bônus de sucesso (+10) quase nunca aparece no treino, porque o critério é exigente.

## Ideias, da mais simples à mais trabalhosa

1. **Moldar a recompensa:** bônus que cresce perto do alvo (por exemplo, `exp(−d / 5 cm)`) e penalidade de velocidade quando `d` < 10 cm. Exige retreinar todos os métodos para manter a comparação justa.
2. **Currículo:** começar com tolerância de sucesso de 10 cm e apertar até 2 cm ao longo do treino.
3. **HER (Hindsight Experience Replay) com SAC:** técnica clássica para tarefas de alcançar alvos; exige expor o alvo no formato `GoalEnv`.
4. **PPO:** com 5 épocas por lote, a curva ainda caía devagar em 1M de passos; 2M de passos provavelmente ajudaria um pouco.

## Arquivos que não vão para o git

`resultados/` (no `.gitignore`): modelos treinados, monitores e avaliações. `resultados/ppo_padrao_s*` guarda o PPO com os hiperparâmetros padrão (10 épocas), antes do ajuste.
