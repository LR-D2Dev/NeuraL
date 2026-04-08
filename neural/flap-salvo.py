import importlib.util
import os
import sys
import pygame

ROOT = os.path.dirname(__file__)
FLAP_PATH = os.path.join(ROOT, "flap-new.py")

spec = importlib.util.spec_from_file_location("flap_new", FLAP_PATH)
flap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flap)

def run_saved():
    if not os.path.exists(flap.SAVE_BRAIN_PATH):
        print("No saved brain found at:", flap.SAVE_BRAIN_PATH)
        return

    brain, meta = flap.load_brain(flap.SAVE_BRAIN_PATH)
    print("Loaded brain meta:", meta)

    pygame.init()
    screen = pygame.display.set_mode((flap.WIDTH, flap.HEIGHT))
    pygame.display.set_caption("Flap Salvo - Playback")
    clock = pygame.time.Clock()

    pipes, next_id = flap.create_pipes()
    bird = flap.Bird(brain=brain)

    running = True
    while running:
        clock.tick(flap.FPS)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False

        # update
        for pipe in pipes:
            pipe.update()

        for pipe in pipes:
            if pipe.is_offscreen():
                max_x = max(p.x for p in pipes)
                pipe.x = max_x + flap.PIPE_SPACING
                pipe.id = next_id
                next_id += 1
                pipe.randomize_gap()

        next_pipe = flap.get_next_pipe(pipes)
        x_real, y_real = flap.get_state_real(bird, next_pipe)
        obs = flap.normalize_state(x_real, y_real)
        if bird.brain.decide_jump(obs):
            bird.flap()

        bird.update_physics()
        bird.distance += flap.PIPE_SPEED

        if flap.collides(bird, pipes):
            print(f"Bird crashed. Distancia: {int(bird.distance)}")
            running = False

        # render
        screen.fill(flap.GAME_BG)
        for pipe in pipes:
            pygame.draw.rect(screen, flap.PIPE_FILL, pipe.top_rect())
            pygame.draw.rect(screen, flap.PIPE_FILL, pipe.bottom_rect())
            pygame.draw.rect(screen, flap.PIPE_OUTLINE, pipe.top_rect(), 3)
            pygame.draw.rect(screen, flap.PIPE_OUTLINE, pipe.bottom_rect(), 3)

        pygame.draw.circle(screen, bird.color, (flap.BIRD_X, int(bird.y)), flap.BIRD_RADIUS)

        font = pygame.font.SysFont(None, 28)
        txt = font.render(f"Distancia: {int(bird.distance)}", True, flap.WHITE)
        screen.blit(txt, (10, 10))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run_saved()
