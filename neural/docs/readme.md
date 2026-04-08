# flappy_evo_min.py

Documentação do projeto **Flappy Evo Minimal**.

Este projeto é um experimento simples de **neuroevolução** aplicado a um jogo estilo Flappy Bird, com:

- pássaro simples
- canos simples
- rede neural pequena
- população de agentes
- evolução por mutação
- mapa de decisão em tempo real

O foco aqui é **entender a lógica**, não fazer um jogo bonito.

---

# 1. Objetivo do projeto

O projeto tenta evoluir redes neurais para controlar um pássaro em um jogo estilo Flappy Bird.

Cada pássaro possui sua própria rede neural.

A rede recebe como entrada:

- **X** = distância horizontal até o próximo cano
- **Y** = distância vertical entre o pássaro e o centro do gap

A rede produz uma saída:

- **Z** = valor de decisão

Regra usada:

- `Z > 0` → pássaro pula
- `Z <= 0` → pássaro não pula

---

# 2. Conceito principal

A lógica geral é:

1. criar uma população de pássaros
2. cada pássaro recebe uma rede neural aleatória
3. todos tentam jogar
4. os melhores recebem maior fitness
5. os melhores são usados como base da próxima geração
6. novas redes surgem por mutação
7. o processo continua até aparecer um comportamento útil

---

# 3. Estrutura do sistema

O código é dividido em blocos conceituais:

## 3.1 Configuração
Aqui ficam os valores principais do jogo e do treino, como:

- tamanho da tela
- gravidade
- força do pulo
- quantidade de pássaros
- mutação
- limites do gráfico

## 3.2 Brain
Representa a rede neural.

Ela possui:

- pesos
- biases
- função `forward`
- função `decide_jump`
- função `mutate`

## 3.3 Bird
Representa cada pássaro.

Cada pássaro tem:

- posição vertical
- velocidade vertical
- estado vivo/morto
- score
- fitness
- cérebro (`Brain`)

## 3.4 Pipe
Representa os canos.

Cada cano tem:

- posição horizontal
- posição do gap
- ID único

## 3.5 Mundo / jogo
Cuida de:

- criar canos
- encontrar o próximo cano
- converter o estado em observação
- detectar colisões

## 3.6 Evolução
Cuida de:

- ordenar pássaros por fitness
- escolher elites
- gerar a próxima geração

## 3.7 Mapa de decisão
Mostra visualmente a função da rede.

- **verde** = não pula
- **azul** = pula
- **bola preta** = ponto fixo `(0, 0)`
- **bola vermelha** = situação atual do melhor pássaro

---

# 4. Como o jogo funciona

O jogo tem:

- um pássaro parado horizontalmente
- canos se movendo da direita para a esquerda
- gravidade puxando o pássaro para baixo
- pulo alterando a velocidade vertical

A cada frame:

1. os canos andam
2. cada pássaro calcula seu estado atual
3. a rede decide se ele pula ou não
4. a física é atualizada
5. colisões são verificadas
6. score e fitness são atualizados

Quando todos os pássaros morrem:

- a geração termina
- a próxima geração é criada

---

# 5. Como a rede neural funciona

A rede usada é:

- **2 entradas**
- **2 neurônios escondidos**
- **1 saída**

Estrutura:

- entrada: `[x, y]`
- camada escondida: ReLU
- saída: `z`

A decisão é binária:

- `z > 0` → pula
- `z <= 0` → não pula

---

# 6. Significado de X, Y e Z

## 6.1 X
Distância horizontal até o próximo cano.

No gráfico:
- quando o cano está longe, `X` é maior
- quando o cano está perto, `X` se aproxima de `0`

## 6.2 Y
Distância vertical entre o pássaro e o centro do gap.

Convenção usada:
- `Y > 0` → pássaro está acima do centro do gap
- `Y < 0` → pássaro está abaixo do centro do gap

## 6.3 Z
Saída da rede.

- `Z > 0` → região azul → pula
- `Z <= 0` → região verde → não pula

---

# 7. Como o mapa de decisão funciona

O mapa da direita representa todas as situações possíveis do pássaro.

Cada ponto do gráfico representa uma combinação de:

- `X` = distância horizontal
- `Y` = distância vertical

Para cada ponto do gráfico:

1. o código transforma o ponto em um estado
2. esse estado é passado para a rede
3. a rede calcula `Z`
4. o ponto é colorido:
   - azul se `Z > 0`
   - verde se `Z <= 0`

## 7.1 Bola preta
A bola preta é fixa e representa o ponto `(0, 0)`.

Esse é o ponto onde:
- a distância horizontal chegou a zero
- a distância vertical também está em zero

## 7.2 Bola vermelha
A bola vermelha representa a situação atual do melhor pássaro vivo.

Ela se move no gráfico conforme:
- o cano se aproxima
- a gravidade age
- o pássaro pula

---

# 8. Como a evolução funciona

A evolução segue este fluxo:

1. cria uma população inicial aleatória
2. todos jogam
3. cada pássaro acumula fitness
4. a população é ordenada por fitness
5. os melhores são escolhidos
6. a próxima geração é formada a partir deles

## 8.1 Elites
As melhores redes viram base para a próxima geração.

## 8.2 Mutação
As novas redes são cópias das elites com pequenas alterações aleatórias.

Isso muda:
- pesos
- biases

---

# 9. Como o fitness funciona

O fitness mede o quão boa foi a tentativa de um pássaro.

No código atual, o fitness cresce por:

- sobreviver frames
- passar canos

Em geral:
- mais tempo vivo = fitness maior
- passar mais canos = fitness maior

---

# 10. Variáveis principais do código

## 10.1 FPS
```python
FPS = 60