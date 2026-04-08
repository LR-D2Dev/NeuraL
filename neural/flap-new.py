import json
import os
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
BIRD_RADIUS = 8

GRAVITY = 0.55
FLAP_VELOCITY = -8.5

PIPE_WIDTH = 60
PIPE_GAP = 150
PIPE_SPEED = 5
# dynamic speed tuning: start from BASE_PIPE_SPEED, increase per generation and over time
BASE_PIPE_SPEED = PIPE_SPEED
SPEED_PER_GEN = 0.25        # add this much speed each generation
SPEED_RAMP_PER_SEC = 0.03   # additional speed increase per second within a run
MAX_PIPE_SPEED = BASE_PIPE_SPEED + 6.0
PIPE_SPACING = 220

POP_SIZE = 100          # quantidade de redes/passaros por geracao
ELITE_COUNT = 10       # melhores que viram "pais"
MUTATION_RATE = 0.10   # probabilidade de mutar cada peso
MUTATION_SCALE = 0.50  # forca da mutacao

TARGET_SCORE = 20      # para quando algum campeao atingir isso

# Exportacao / reutilizacao do melhor cerebro
SAVE_DIR = "saved_models"
SAVE_BRAIN_PATH = os.path.join(SAVE_DIR, "best_brain.npz")
SAVE_META_PATH = os.path.join(SAVE_DIR, "best_brain_meta.json")
AUTO_SAVE_BEST = True
LOAD_SAVED_BRAIN_AT_START = False
PLAY_SAVED_BRAIN_ONLY = False

# Faixa real do grafico
X_MAX_REAL = 600.0
Y_ABS_MAX_REAL = 400.0

# Area do grafico (coordenadas locais dentro da superficie do mapa)
PLOT_LEFT = 60
PLOT_RIGHT = MAP_W - 20
PLOT_TOP = 25
PLOT_BOTTOM = HEIGHT - 25
ORIGIN_X = PLOT_LEFT
ORIGIN_Y = HEIGHT // 2
PLOT_W = PLOT_RIGHT - ORIGIN_X
PLOT_HALF_H = min(ORIGIN_Y - PLOT_TOP, PLOT_BOTTOM - ORIGIN_Y)

# Otimizacao do mapa
MAP_CELL_SIZE = 6
MAP_REFRESH_FRAMES = 6

MANUAL_SAVE_MESSAGE_FRAMES = 120

BG = (20, 20, 25)
WHITE = (235, 235, 235)
GREEN = (40, 230, 40)
BLUE = (35, 35, 240)
RED = (230, 50, 50)
YELLOW = (240, 220, 50)
GRAY = (160, 160, 160)
AXIS = (255, 220, 0)
BLACK = (0, 0, 0)
GAME_BG = (120, 200, 210)
PIPE_FILL = (120, 200, 40)
PIPE_OUTLINE = (80, 120, 40)
MAP_BG = (12, 12, 12)
MAP_PANEL = (18, 18, 18)
HUD_BG = (0, 0, 0)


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
# PASSARO
# =========================
class Bird:
    def __init__(self, brain=None):
        self.brain = brain if brain is not None else Brain()
        self.reset()
        # visual color for this bird (randomized to differentiate individuals)
        self.color = (
            random.randint(40, 220),
            random.randint(40, 220),
            random.randint(40, 220),
        )

    def reset(self):
        self.y = HEIGHT / 2
        self.vy = 0.0
        self.alive = True
        self.score = 0
        self.distance = 0.0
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
# EXPORTAR / IMPORTAR MODELO
# =========================
def save_brain(brain, generation, score, fitness, save_path=SAVE_BRAIN_PATH, meta_path=SAVE_META_PATH):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    np.savez(
        save_path,
        w1=brain.w1,
        b1=brain.b1,
        w2=brain.w2,
        b2=brain.b2,
        generation=np.array([generation], dtype=np.int32),
        score=np.array([score], dtype=np.int32),
        fitness=np.array([fitness], dtype=np.float32),
    )

    meta = {
        "generation": int(generation),
        "score": int(score),
        "fitness": float(fitness),
        "save_path": save_path,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta


def load_brain(path=SAVE_BRAIN_PATH):
    data = np.load(path)
    brain = Brain()
    brain.w1 = data["w1"]
    brain.b1 = data["b1"]
    brain.w2 = data["w2"]
    brain.b2 = data["b2"]

    meta = {
        "generation": int(data["generation"][0]) if "generation" in data.files else None,
        "score": int(data["score"][0]) if "score" in data.files else None,
        "fitness": float(data["fitness"][0]) if "fitness" in data.files else None,
    }
    return brain, meta


def create_initial_population_from_saved_or_random():
    loaded_brain = None
    loaded_meta = None

    if LOAD_SAVED_BRAIN_AT_START and os.path.exists(SAVE_BRAIN_PATH):
        loaded_brain, loaded_meta = load_brain(SAVE_BRAIN_PATH)

        if PLAY_SAVED_BRAIN_ONLY:
            return [Bird(loaded_brain.clone())], loaded_brain.clone(), loaded_meta

        birds = [Bird(loaded_brain.clone())]

        seeded_children = max(1, POP_SIZE // 2)
        while len(birds) < seeded_children:
            child = loaded_brain.clone()
            child.mutate()
            birds.append(Bird(child))

        while len(birds) < POP_SIZE:
            birds.append(Bird())

        return birds, loaded_brain.clone(), loaded_meta

    birds = [Bird() for _ in range(POP_SIZE)]
    return birds, loaded_brain, loaded_meta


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
    x_real = pipe.x - BIRD_X
    if x_real < 0:
        x_real = 0

    # y_real > 0 -> passaro acima do centro do gap
    # y_real < 0 -> passaro abaixo do centro do gap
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

    new_birds = [Bird(elites[0].clone())]  # mantem o campeao intacto

    while len(new_birds) < POP_SIZE:
        parent = random.choice(elites).clone()
        parent.mutate()
        new_birds.append(Bird(parent))

    return new_birds, old_birds[0]


# =========================
# CONVERSAO PLOT <-> ESTADO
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
    pygame.draw.rect(screen, GAME_BG, (0, 0, GAME_W, HEIGHT))

    for pipe in pipes:
        pygame.draw.rect(screen, PIPE_FILL, pipe.top_rect())
        pygame.draw.rect(screen, PIPE_FILL, pipe.bottom_rect())
        pygame.draw.rect(screen, PIPE_OUTLINE, pipe.top_rect(), 3)
        pygame.draw.rect(screen, PIPE_OUTLINE, pipe.bottom_rect(), 3)

    alive_birds = [b for b in birds if b.alive]
    for bird in alive_birds:
        pygame.draw.circle(screen, bird.color, (BIRD_X, int(bird.y)), BIRD_RADIUS)

    font = pygame.font.SysFont(None, 26)
    alive_count = len(alive_birds)
    current_best_distance = max((b.distance for b in birds), default=0)

    lines = [
        f"Generation: {generation}",
        f"Alive: {alive_count}/{len(birds)}",
        f"Distancia Atual: {int(current_best_distance)}",
        f"Distancia Recorde: {int(best_ever_score)}",
        f"Population: {len(birds)}",
        "S = save current displayed brain",
        "R = restart (reinit)",
    ]

    y = 15
    for line in lines:
        txt = font.render(line, True, WHITE)
        screen.blit(txt, (15, y))
        y += 24



def render_decision_map_surface(brain):
    surface = pygame.Surface((MAP_W, HEIGHT))
    surface.fill(MAP_BG)
    pygame.draw.rect(surface, MAP_PANEL, (PLOT_LEFT, PLOT_TOP, PLOT_RIGHT - PLOT_LEFT, PLOT_BOTTOM - PLOT_TOP))

    for px in range(PLOT_LEFT, PLOT_RIGHT, MAP_CELL_SIZE):
        for py in range(PLOT_TOP, PLOT_BOTTOM, MAP_CELL_SIZE):
            x_real, y_real = plot_to_real(px, py)
            obs = normalize_state(x_real, y_real)
            z = brain.forward(obs)
            color = BLUE if z > 0 else GREEN
            pygame.draw.rect(surface, color, (px, py, MAP_CELL_SIZE, MAP_CELL_SIZE))

    pygame.draw.line(surface, AXIS, (ORIGIN_X, ORIGIN_Y), (PLOT_RIGHT, ORIGIN_Y), 2)
    pygame.draw.line(surface, AXIS, (ORIGIN_X, PLOT_TOP), (ORIGIN_X, PLOT_BOTTOM), 2)
    pygame.draw.circle(surface, BLACK, (ORIGIN_X, ORIGIN_Y), 6)

    font = pygame.font.SysFont(None, 24)
    small = pygame.font.SysFont(None, 20)
    surface.blit(font.render("Decision Map", True, WHITE), (10, 10))
    surface.blit(small.render("Blue: jump", True, WHITE), (10, 36))
    surface.blit(small.render("Green: no jump", True, WHITE), (10, 56))
    surface.blit(small.render("X", True, RED), (PLOT_RIGHT + 4, ORIGIN_Y - 12))
    surface.blit(small.render("Y", True, WHITE), (ORIGIN_X - 14, PLOT_TOP - 16))
    surface.blit(small.render("0", True, WHITE), (ORIGIN_X - 12, ORIGIN_Y + 8))

    return surface



def draw_decision_map(screen, map_surface, current_state_real):
    screen.blit(map_surface, (GAME_W, 0))

    x_real, y_real = current_state_real
    rx, ry = real_to_plot(x_real, y_real)
    gx = GAME_W + rx
    gy = ry

    pygame.draw.circle(screen, RED, (gx, gy), 7)

    small = pygame.font.SysFont(None, 20)
    label = f"({int(x_real)}, {int(y_real)})"
    screen.blit(small.render(label, True, WHITE), (gx + 10, gy - 12))



def draw_status_message(screen, text):
    if not text:
        return
    font = pygame.font.SysFont(None, 28)
    surf = font.render(text, True, WHITE)
    pad_x = 12
    pad_y = 8
    box = pygame.Rect(12, HEIGHT - 50, surf.get_width() + pad_x * 2, surf.get_height() + pad_y * 2)
    pygame.draw.rect(screen, HUD_BG, box)
    pygame.draw.rect(screen, YELLOW, box, 2)
    screen.blit(surf, (box.x + pad_x, box.y + pad_y))


# =========================
# LOOP PRINCIPAL
# =========================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Flappy Evo Minimal")
    clock = pygame.time.Clock()

    birds, loaded_brain, loaded_meta = create_initial_population_from_saved_or_random()

    generation = 1
    best_ever_brain = loaded_brain.clone() if loaded_brain is not None else None
    best_ever_score = int(loaded_meta["score"]) if loaded_meta and loaded_meta.get("score") is not None else 0
    best_ever_fitness = float(loaded_meta["fitness"]) if loaded_meta and loaded_meta.get("fitness") is not None else float("-inf")

    pipes, next_pipe_id = create_pipes()

    running = True
    stopped = False

    cached_map_surface = None
    cached_map_brain_id = None
    cached_map_frame_counter = 0

    # frame counter for intra-generation speed ramp
    frame_count = 0

    status_message = ""
    status_message_frames = 0

    displayed_brain = birds[0].brain if birds else Brain()
    displayed_score = 0
    displayed_fitness = 0.0
    current_state_real = (0.0, 0.0)

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    meta = save_brain(
                        displayed_brain,
                        generation=generation,
                        score=displayed_score,
                        fitness=displayed_fitness,
                    )
                    status_message = (
                        f"Saved manually: gen={meta['generation']} score={meta['score']} fitness={meta['fitness']:.2f}"
                    )
                    status_message_frames = MANUAL_SAVE_MESSAGE_FRAMES
                    print(f"[MANUAL SAVE] Saved brain to: {SAVE_BRAIN_PATH}")
                elif event.key == pygame.K_r:
                    # restart script (equivalent to closing and opening)
                    birds, loaded_brain, loaded_meta = create_initial_population_from_saved_or_random()
                    generation = 1
                    best_ever_brain = loaded_brain.clone() if loaded_brain is not None else None
                    best_ever_score = int(loaded_meta["score"]) if loaded_meta and loaded_meta.get("score") is not None else 0
                    best_ever_fitness = float(loaded_meta["fitness"]) if loaded_meta and loaded_meta.get("fitness") is not None else float("-inf")
                    pipes, next_pipe_id = create_pipes()
                    cached_map_surface = None
                    cached_map_brain_id = None
                    cached_map_frame_counter = 0
                    frame_count = 0
                    stopped = False
                    status_message = "Restarted (R)"
                    status_message_frames = MANUAL_SAVE_MESSAGE_FRAMES
                    print("[RESTART] Simulation restarted via R key")

        if not stopped:
            # update dynamic pipe speed (ramp per generation and per time)
            global PIPE_SPEED
            seconds = frame_count / FPS
            PIPE_SPEED = min(MAX_PIPE_SPEED, BASE_PIPE_SPEED + (generation - 1) * SPEED_PER_GEN + seconds * SPEED_RAMP_PER_SEC)
            frame_count += 1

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

            for bird in birds:
                if not bird.alive:
                    continue

                x_real, y_real = get_state_real(bird, next_pipe)
                obs = normalize_state(x_real, y_real)

                if bird.brain.decide_jump(obs):
                    bird.flap()

                bird.update_physics()
                # track distance travelled (approximate, based on pipe speed)
                bird.distance += PIPE_SPEED
                bird.fitness += 1.0

                for pipe in pipes:
                    if pipe.x + PIPE_WIDTH < BIRD_X and pipe.id not in bird.passed_pipe_ids:
                        bird.passed_pipe_ids.add(pipe.id)
                        bird.score += 1
                        bird.fitness += 200.0

                if collides(bird, pipes):
                    bird.alive = False

            alive_count = sum(1 for b in birds if b.alive)
            if alive_count == 0:
                if len(birds) > 0:
                    birds, champion = make_next_generation(birds)
                else:
                    birds = [Bird() for _ in range(POP_SIZE)]
                    champion = birds[0]

                    is_new_best = (
                        champion.distance > best_ever_score
                        or (champion.distance == best_ever_score and champion.fitness > best_ever_fitness)
                    )

                if is_new_best:
                    best_ever_score = champion.distance
                    best_ever_fitness = champion.fitness
                    best_ever_brain = champion.brain.clone()

                    if AUTO_SAVE_BEST:
                        save_brain(best_ever_brain, generation, best_ever_score, best_ever_fitness)
                        print(f"[AUTO SAVE] Melhor cerebro salvo em: {SAVE_BRAIN_PATH}")

                print(
                    f"Geracao {generation:03d} | "
                    f"Melhor distancia: {champion.distance:.1f} | "
                    f"Melhor fitness: {champion.fitness:.2f}"
                )

                if best_ever_score >= TARGET_SCORE:
                    print(f"\nObjetivo atingido! Distancia {best_ever_score}")
                    stopped = True

                generation += 1
                pipes, next_pipe_id = create_pipes()

                cached_map_surface = None
                cached_map_brain_id = None
                cached_map_frame_counter = 0

        alive_birds = [b for b in birds if b.alive]
        if alive_birds:
            best_current = max(alive_birds, key=lambda b: (b.distance, b.fitness))
            next_pipe = get_next_pipe(pipes)
            current_state_real = get_state_real(best_current, next_pipe)
            displayed_brain = best_current.brain
            displayed_score = best_current.distance
            displayed_fitness = best_current.fitness
        else:
            displayed_brain = best_ever_brain if best_ever_brain is not None else birds[0].brain
            displayed_score = best_ever_score
            displayed_fitness = best_ever_fitness if best_ever_fitness != float("-inf") else 0.0
            current_state_real = (0.0, 0.0)

        cached_map_frame_counter += 1
        displayed_brain_id = id(displayed_brain)
        if (
            cached_map_surface is None
            or cached_map_brain_id != displayed_brain_id
            or cached_map_frame_counter >= MAP_REFRESH_FRAMES
        ):
            cached_map_surface = render_decision_map_surface(displayed_brain)
            cached_map_brain_id = displayed_brain_id
            cached_map_frame_counter = 0

        screen.fill(BG)
        draw_game(screen, pipes, birds, generation, best_ever_score)
        draw_decision_map(screen, cached_map_surface, current_state_real)

        if stopped:
            font = pygame.font.SysFont(None, 36)
            txt = font.render("TARGET SCORE ATINGIDO", True, YELLOW)
            screen.blit(txt, (90, HEIGHT // 2 - 18))

        if status_message_frames > 0:
            draw_status_message(screen, status_message)
            status_message_frames -= 1

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
