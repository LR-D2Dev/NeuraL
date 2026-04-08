import random
import numpy as np
import pygame

# =========================
# CONFIG
# =========================
GAME_W = 500
MAP_W = 420
WIDTH = GAME_W + MAP_W
HEIGHT = 600
FPS = 30

BIRD_X = 120
BIRD_RADIUS = 6

GRAVITY = 0.55
FLAP_VELOCITY = -8.5

PIPE_WIDTH = 60
PIPE_GAP = 150
PIPE_SPEED = 3
PIPE_SPACING = 220

POP_SIZE = 30          # quantidade de redes/pássaros por geração
ELITE_COUNT = 10       # melhores que viram "pais"
MUTATION_RATE = 0.10   # probabilidade de mutar cada peso
MUTATION_SCALE = 0.50  # força da mutação

TARGET_SCORE = 20      # para quando algum campeão atingir isso

# faixa real do gráfico
X_MAX_REAL = 600.0     # distância horizontal máxima mostrada no gráfico
Y_ABS_MAX_REAL = 400.0 # distância vertical máxima mostrada no gráfico

# área do gráfico
PLOT_LEFT = GAME_W + 60
PLOT_RIGHT = WIDTH - 20
PLOT_TOP = 25
PLOT_BOTTOM = HEIGHT - 25

ORIGIN_X = PLOT_LEFT
ORIGIN_Y = HEIGHT // 2

PLOT_W = PLOT_RIGHT - ORIGIN_X
PLOT_HALF_H = min(ORIGIN_Y - PLOT_TOP, PLOT_BOTTOM - ORIGIN_Y)

BG = (20, 20, 25)
WHITE = (235, 235, 235)
GREEN = (40, 230, 40)
BLUE = (35, 35, 240)
RED = (230, 50, 50)
YELLOW = (240, 220, 50)
GRAY = (160, 160, 160)
AXIS = (255, 220, 0)
BLACK = (0, 0, 0)


# =========================
# REDE 2 -> 2 -> 1
# =========================
class Brain:
    def __init__(self):
        self.w1 = np.random.randn(2, 2) * 1.0
        self.b1 = np.random.randn(2) * 0.2
        self.w2 = np.random.randn(2, 1) * 1.0
        self.b2 = np.random.randn(1) * 0.2

    def clone(self):
        new = Brain()
        new.w1 = self.w1.copy()
        new.b1 = self.b1.copy()
        new.w2 = self.w2.copy()
        new.b2 = self.b2.copy()
        return new

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, obs):
        h = self.relu(obs @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        return float(z[0])

    def decide_jump(self, obs):
        return self.forward(obs) > 0

    def mutate(self):
        self._mutate_array(self.w1)
        self._mutate_array(self.b1)
        self._mutate_array(self.w2)
        self._mutate_array(self.b2)

    def _mutate_array(self, arr):
        mask = np.random.rand(*arr.shape) < MUTATION_RATE
        noise = np.random.randn(*arr.shape) * MUTATION_SCALE
        arr += mask * noise


# =========================
# PÁSSARO
# =========================
class Bird:
    def __init__(self, brain=None):
        self.brain = brain if brain is not None else Brain()
        self.reset()

    def reset(self):
        self.y = HEIGHT / 2
        self.vy = 0.0
        self.alive = True
        self.score = 0
        self.fitness = 0.0
        self.passed_pipe_ids = set()

    def flap(self):
        self.vy = FLAP_VELOCITY

    def update_physics(self):
        self.vy += GRAVITY
        self.y += self.vy

    def rect(self):
        return pygame.Rect(
            int(BIRD_X - BIRD_RADIUS),
            int(self.y - BIRD_RADIUS),
            BIRD_RADIUS * 2,
            BIRD_RADIUS * 2,
        )


# =========================
# CANO
# =========================
class Pipe:
    def __init__(self, x, pipe_id):
        self.x = x
        self.id = pipe_id
        self.randomize_gap()

    def randomize_gap(self):
        self.gap_y = random.randint(120, HEIGHT - 120)

    def update(self):
        self.x -= PIPE_SPEED

    def top_rect(self):
        top_h = self.gap_y - PIPE_GAP // 2
        return pygame.Rect(int(self.x), 0, PIPE_WIDTH, int(top_h))

    def bottom_rect(self):
        bottom_y = self.gap_y + PIPE_GAP // 2
        return pygame.Rect(int(self.x), int(bottom_y), PIPE_WIDTH, HEIGHT - int(bottom_y))

    def is_offscreen(self):
        return self.x + PIPE_WIDTH < 0


# =========================
# MUNDO
# =========================
def create_pipes():
    pipes = []
    next_pipe_id = 0
    start_x = GAME_W + 150
    for i in range(4):
        pipes.append(Pipe(start_x + i * PIPE_SPACING, next_pipe_id))
        next_pipe_id += 1
    return pipes, next_pipe_id


def get_next_pipe(pipes):
    ahead = [p for p in pipes if p.x + PIPE_WIDTH >= BIRD_X]
    if ahead:
        return min(ahead, key=lambda p: p.x)
    return min(pipes, key=lambda p: p.x)


def get_state_real(bird, pipe):
    # X real: distância horizontal até a borda esquerda do próximo cano
    x_real = pipe.x - BIRD_X
    if x_real < 0:
        x_real = 0

    # Y real:
    # positivo -> pássaro está abaixo do centro do gap? não.
    # aqui usamos:
    # y_real = gap_y - bird.y
    # então:
    #   y_real > 0 => pássaro está abaixo do centro? não, está acima? cuidado:
    #   se bird.y menor que gap_y, pássaro está acima do centro e y_real fica positivo
    #   se bird.y maior que gap_y, pássaro está abaixo do centro e y_real fica negativo
    # isso combina com o gráfico matemático clássico:
    # positivo em cima, negativo embaixo
    y_real = pipe.gap_y - bird.y

    return x_real, y_real


def normalize_state(x_real, y_real):
    x_norm = np.clip(x_real / X_MAX_REAL, 0.0, 1.0)
    y_norm = np.clip(y_real / Y_ABS_MAX_REAL, -1.0, 1.0)
    return np.array([x_norm, y_norm], dtype=np.float32)


def collides(bird, pipes):
    if bird.y - BIRD_RADIUS <= 0 or bird.y + BIRD_RADIUS >= HEIGHT:
        return True

    bird_rect = bird.rect()
    for pipe in pipes:
        if bird_rect.colliderect(pipe.top_rect()) or bird_rect.colliderect(pipe.bottom_rect()):
            return True
    return False


def make_next_generation(old_birds):
    old_birds.sort(key=lambda b: b.fitness, reverse=True)

    elites = [b.brain.clone() for b in old_birds[:ELITE_COUNT]]

    new_birds = []

    # mantém o campeão intacto
    new_birds.append(Bird(elites[0].clone()))

    while len(new_birds) < POP_SIZE:
        parent = random.choice(elites).clone()
        parent.mutate()
        new_birds.append(Bird(parent))

    return new_birds, old_birds[0]


# =========================
# CONVERSÃO PLOT <-> ESTADO
# =========================
def real_to_plot(x_real, y_real):
    x_real = np.clip(x_real, 0.0, X_MAX_REAL)
    y_real = np.clip(y_real, -Y_ABS_MAX_REAL, Y_ABS_MAX_REAL)

    px = ORIGIN_X + int((x_real / X_MAX_REAL) * PLOT_W)
    py = ORIGIN_Y - int((y_real / Y_ABS_MAX_REAL) * PLOT_HALF_H)
    return px, py


def plot_to_real(px, py):
    x_ratio = (px - ORIGIN_X) / PLOT_W
    y_ratio = (ORIGIN_Y - py) / PLOT_HALF_H

    x_real = np.clip(x_ratio, 0.0, 1.0) * X_MAX_REAL
    y_real = np.clip(y_ratio, -1.0, 1.0) * Y_ABS_MAX_REAL
    return x_real, y_real


# =========================
# DESENHO
# =========================
def draw_game(screen, pipes, birds, generation, best_ever_score):
    screen.fill(BG)

    # área do jogo
    pygame.draw.rect(screen, (120, 200, 210), (0, 0, GAME_W, HEIGHT))

    for pipe in pipes:
        pygame.draw.rect(screen, (120, 200, 40), pipe.top_rect())
        pygame.draw.rect(screen, (120, 200, 40), pipe.bottom_rect())
        pygame.draw.rect(screen, (80, 120, 40), pipe.top_rect(), 3)
        pygame.draw.rect(screen, (80, 120, 40), pipe.bottom_rect(), 3)

    alive_birds = [b for b in birds if b.alive]
    for bird in alive_birds:
        pygame.draw.circle(screen, WHITE, (BIRD_X, int(bird.y)), BIRD_RADIUS)

    font = pygame.font.SysFont(None, 26)
    alive_count = len(alive_birds)
    current_best_score = max((b.score for b in birds), default=0)

    lines = [
        f"Generation: {generation}",
        f"Alive: {alive_count}/{len(birds)}",
        f"Best current score: {current_best_score}",
        f"Best ever score: {best_ever_score}",
        f"Population: {POP_SIZE}",
    ]

    y = 15
    for line in lines:
        txt = font.render(line, True, WHITE)
        screen.blit(txt, (15, y))
        y += 24


def draw_decision_map(screen, brain, current_state_real):
    pygame.draw.rect(screen, (12, 12, 12), (GAME_W, 0, MAP_W, HEIGHT))
    pygame.draw.rect(
        screen,
        (18, 18, 18),
        (ORIGIN_X, PLOT_TOP, PLOT_RIGHT - ORIGIN_X, PLOT_BOTTOM - PLOT_TOP),
    )

    step = 8

    # pinta o mapa inteiro baseado no sinal de z
    for px in range(ORIGIN_X, PLOT_RIGHT, step):
        for py in range(PLOT_TOP, PLOT_BOTTOM, step):
            x_real, y_real = plot_to_real(px, py)
            obs = normalize_state(x_real, y_real)
            z = brain.forward(obs)

            color = BLUE if z > 0 else GREEN
            pygame.draw.rect(screen, color, (px, py, step, step))

    # eixos fixos
    pygame.draw.line(screen, AXIS, (ORIGIN_X, ORIGIN_Y), (PLOT_RIGHT, ORIGIN_Y), 2)
    pygame.draw.line(screen, AXIS, (ORIGIN_X, PLOT_TOP), (ORIGIN_X, PLOT_BOTTOM), 2)

    # bola preta fixa = ponto (0, 0)
    pygame.draw.circle(screen, BLACK, (ORIGIN_X, ORIGIN_Y), 6)

    # bolinha vermelha = situação atual
    x_real, y_real = current_state_real
    rx, ry = real_to_plot(x_real, y_real)
    pygame.draw.circle(screen, RED, (rx, ry), 7)

    # texto
    font = pygame.font.SysFont(None, 24)
    small = pygame.font.SysFont(None, 20)

    screen.blit(font.render("Decision Map", True, WHITE), (GAME_W + 10, 10))
    screen.blit(small.render("Blue: jump", True, WHITE), (GAME_W + 10, 36))
    screen.blit(small.render("Green: no jump", True, WHITE), (GAME_W + 10, 56))

    screen.blit(small.render("X", True, RED), (PLOT_RIGHT + 4, ORIGIN_Y - 12))
    screen.blit(small.render("Y", True, WHITE), (ORIGIN_X - 14, PLOT_TOP - 16))

    # valores atuais
    label = f"({int(x_real)}, {int(y_real)})"
    screen.blit(small.render(label, True, WHITE), (rx + 10, ry - 12))

    # marcas do zero
    screen.blit(small.render("0", True, WHITE), (ORIGIN_X - 12, ORIGIN_Y + 8))


# =========================
# LOOP PRINCIPAL
# =========================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Flappy Evo Minimal")
    clock = pygame.time.Clock()

    generation = 1
    best_ever_score = 0
    best_ever_brain = None

    birds = [Bird() for _ in range(POP_SIZE)]
    pipes, next_pipe_id = create_pipes()

    running = True
    stopped = False

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not stopped:
            # atualiza canos
            for pipe in pipes:
                pipe.update()

            for pipe in pipes:
                if pipe.is_offscreen():
                    max_x = max(p.x for p in pipes)
                    pipe.x = max_x + PIPE_SPACING
                    pipe.id = next_pipe_id
                    next_pipe_id += 1
                    pipe.randomize_gap()

            next_pipe = get_next_pipe(pipes)

            # atualiza pássaros
            for bird in birds:
                if not bird.alive:
                    continue

                x_real, y_real = get_state_real(bird, next_pipe)
                obs = normalize_state(x_real, y_real)

                if bird.brain.decide_jump(obs):
                    bird.flap()

                bird.update_physics()
                bird.fitness += 1.0

                # contar passagem de cano
                for pipe in pipes:
                    if pipe.x + PIPE_WIDTH < BIRD_X and pipe.id not in bird.passed_pipe_ids:
                        bird.passed_pipe_ids.add(pipe.id)
                        bird.score += 1
                        bird.fitness += 200.0

                if collides(bird, pipes):
                    bird.alive = False

            # fim da geração
            alive_count = sum(1 for b in birds if b.alive)
            if alive_count == 0:
                birds, champion = make_next_generation(birds)

                if champion.score > best_ever_score:
                    best_ever_score = champion.score
                    best_ever_brain = champion.brain.clone()

                print(
                    f"Geração {generation:03d} | "
                    f"Melhor score: {champion.score} | "
                    f"Melhor fitness: {champion.fitness:.2f}"
                )

                if best_ever_score >= TARGET_SCORE:
                    print(f"\nObjetivo atingido! Score {best_ever_score}")
                    stopped = True

                generation += 1
                pipes, next_pipe_id = create_pipes()

        # escolhe o melhor pássaro vivo para mostrar no gráfico
        alive_birds = [b for b in birds if b.alive]
        if alive_birds:
            best_current = max(alive_birds, key=lambda b: (b.score, b.fitness))
            next_pipe = get_next_pipe(pipes)
            current_state_real = get_state_real(best_current, next_pipe)
            best_brain = best_current.brain
        else:
            best_brain = best_ever_brain if best_ever_brain is not None else birds[0].brain
            current_state_real = (0.0, 0.0)

        draw_game(screen, pipes, birds, generation, best_ever_score)
        draw_decision_map(screen, best_brain, current_state_real)

        if stopped:
            font = pygame.font.SysFont(None, 36)
            txt = font.render("TARGET SCORE ATINGIDO", True, YELLOW)
            screen.blit(txt, (90, HEIGHT // 2 - 18))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()