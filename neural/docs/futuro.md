

# Resumo: conceitos para ML em jogos

## 1. Evolutivo

É uma forma de treinar inspirada em evolução natural.

Funciona assim:

* cria várias redes aleatórias
* testa todas no jogo
* mede quem foi melhor
* mantém as melhores
* gera novas redes com mutações

É ótimo para:

* aprender do zero
* jogos simples
* visualizar a evolução acontecendo

---

## 2. Neuroevolução

É o método evolutivo aplicado a **redes neurais**.

Ou seja:

* o que evolui são os pesos da rede
* cada agente tem sua própria rede
* as melhores redes “passam adiante” seus pesos, com mutações

No seu Flappy-like, isso é exatamente o que você está fazendo.

---

## 3. Domain Randomization

É variar o ambiente durante o treino para evitar que a IA “decore” tudo.

Exemplos:

* mudar posição inicial
* mudar tamanho do gap
* mudar velocidade
* mudar obstáculos
* mudar pistas

Objetivo:

* fazer a IA aprender **comportamento**
* não só repetir um caminho fixo

---

## 4. Transfer Learning

É reaproveitar conhecimento aprendido antes.

Exemplo:

* treinou no mapa A
* usa esse modelo como base no mapa B

A IA não começa do zero, ela já leva parte do que aprendeu.

---

## 5. Fine-tuning

É continuar treinando um modelo já treinado.

Exemplo:

* treinou no mapa A
* salvou o melhor modelo
* carregou esse modelo
* continuou treinando no mapa B

Na prática:

* é um refinamento do que já existia

---

## 6. DQN

É um algoritmo de Reinforcement Learning moderno.

Funciona bem quando:

* as ações são discretas

Exemplo:

* pular / não pular
* esquerda / direita
* acelerar / frear

É uma boa escolha para jogos simples com poucas ações.

---

## 7. PPO

Também é um algoritmo de Reinforcement Learning, mais moderno e muito usado.

Funciona bem para:

* problemas mais complexos
* ambientes mais robustos
* ações discretas ou contínuas

É uma ótima escolha para:

* carros
* navegação
* controle mais sofisticado

---

## 8. Gymnasium Wrapper

É a camada que transforma o seu jogo em um ambiente padrão de RL.

Você cria algo como:

* `reset()`
* `step(action)`
* observação
* recompensa
* fim do episódio

Assim seu jogo pode ser usado com:

* PPO
* DQN
* outros algoritmos prontos

---

## 9. Fluxo ideal para você

O caminho mais inteligente é:

1. fazer um jogo simples
2. treinar com neuroevolução
3. entender bem entradas, saídas e fitness
4. depois transformar esse mesmo jogo em ambiente Gymnasium
5. testar DQN
6. testar PPO
7. depois ir para carros, pistas e outros jogos

---

## 10. Como salvar o melhor modelo

Se a rede é feita por você:

* salve os pesos e biases
* depois carregue de novo para reutilizar

Isso serve para:

* jogar sem treinar de novo
* continuar treino depois
* usar o modelo em outro mapa

Se estiver usando PPO ou DQN com biblioteca pronta:

* normalmente usa `save()` e `load()`

---

# Resumo final em uma frase

**Neuroevolução** é boa para aprender e visualizar, **Domain Randomization** ajuda a generalizar, **Transfer Learning/Fine-tuning** ajudam a reaproveitar modelos, e **Gymnasium + PPO/DQN** são o caminho moderno para escalar seus jogos e testes.


