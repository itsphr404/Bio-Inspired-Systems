import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from concurrent.futures import ProcessPoolExecutor

# =====================================================
# 1. PARAMETERS
# =====================================================

SIZE = 60
ITERATIONS = 20
SEED = None            # set an int (e.g. 42) for reproducible runs, None = different every run
WORKERS = min(4, os.cpu_count() or 1)

# Randomness controls
RANDOM_SEEDS = 6       # extra random starting developments scattered on the map
SPONTANEOUS_RATE = 0.004   # chance per vegetation cell/iteration of random new development
NOISE = 0.04           # random jitter added to every transition probability

WATER, VEGETATION, RESIDENTIAL, COMMERCIAL, INDUSTRIAL = range(5)

NAMES = ["Water", "Vegetation", "Residential", "Commercial", "Industrial"]
COLORS = ["blue", "lightgreen", "red", "orange", "gray"]
CMAP = ListedColormap(COLORS)


# =====================================================
# 2. INITIAL GRID (with random extra seeds)
# =====================================================

def initialize_grid(rng):
    grid = np.full((SIZE, SIZE), VEGETATION, dtype=int)

    grid[:, 5:8] = WATER
    grid[12:18, 12:18] = RESIDENTIAL
    grid[38:44, 40:46] = RESIDENTIAL
    grid[25:29, 25:29] = COMMERCIAL
    grid[42:48, 10:16] = INDUSTRIAL

    # Random extra seeds (small 2x2 patches) on vegetation
    for _ in range(RANDOM_SEEDS):
        r, c = rng.integers(2, SIZE - 4, size=2)
        land = rng.choice([RESIDENTIAL, COMMERCIAL, INDUSTRIAL], p=[0.5, 0.25, 0.25])
        patch = grid[r:r + 2, c:c + 2]
        patch[patch == VEGETATION] = land

    return grid


# =====================================================
# 3. INFRASTRUCTURE
# =====================================================

def neighbor_sum(binary):
    p = np.pad(binary, 1)
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])


def create_infrastructure():
    roads = np.zeros((SIZE, SIZE), dtype=int)
    roads[30, :] = 1
    roads[:, 30] = 1
    roads[11, :] = 1
    roads[45, :] = 1
    roads[:, 11] = 1
    roads[:, 17] = 1
    roads[:, 39] = 1

    near_road = (roads == 1) | (neighbor_sum(roads) > 0)

    y, x = np.indices((SIZE, SIZE))
    dist = np.sqrt((x - SIZE / 2) ** 2 + (y - SIZE / 2) ** 2)
    center_factor = np.clip(1 - dist / 35, 0, 1)   # 1 at centre -> 0 far away

    return near_road, center_factor


def count_neighbors(grid, state):
    return neighbor_sum((grid == state).astype(int))


# =====================================================
# 4. UPDATE RULES (probabilistic)
# =====================================================

def update_chunk(args):
    (start, current, n_res, n_com, n_ind, n_wat,
     near_road, center, seed) = args

    rng = np.random.default_rng(seed)
    new = current.copy()
    veg = current == VEGETATION
    shape = current.shape

    def noise():
        return rng.uniform(-NOISE, NOISE, shape)

    road_bonus = np.where(near_road, 0.03, 0.0)

    # Probabilities grow with number of same-type neighbours (0..8)
    p_res = 0.03 * n_res + road_bonus + 0.01 * (n_wat > 0) + 0.02 * center + noise()
    p_ind = 0.03 * n_ind + road_bonus * 0.8 + 0.01 * (n_wat > 0) + noise()
    p_com = 0.03 * n_com + 0.005 * n_res + road_bonus + 0.04 * center + noise()

    # No nearby source of that land use -> no chance (except spontaneous below)
    p_res = np.where(n_res > 0, p_res, 0)
    p_ind = np.where(n_ind > 0, p_ind, 0)
    p_com = np.where(n_com > 0, p_com, 0)

    p_res, p_ind, p_com = (np.clip(p, 0, 0.9) for p in (p_res, p_ind, p_com))

    r = rng.random(shape)
    r2 = rng.random(shape)
    r3 = rng.random(shape)

    # Vegetation conversions (priority order is randomised through separate dice)
    new[veg & (r < p_res)] = RESIDENTIAL
    new[veg & (r2 < p_ind) & (new == VEGETATION)] = INDUSTRIAL
    new[veg & (r3 < p_com) & (new == VEGETATION)] = COMMERCIAL

    # Spontaneous random development (anywhere, favoured near roads)
    spont = rng.random(shape) < (SPONTANEOUS_RATE * (1 + 3 * near_road))
    kind = rng.choice([RESIDENTIAL, COMMERCIAL, INDUSTRIAL], size=shape,
                      p=[0.6, 0.2, 0.2])
    new[veg & spont & (new == VEGETATION)] = kind[veg & spont & (new == VEGETATION)]

    # Densification: residential cells in the centre may become commercial
    upgrade = (current == RESIDENTIAL) & (n_com >= 2) & \
              (rng.random(shape) < 0.01 + 0.03 * center)
    new[upgrade] = COMMERCIAL

    return start, new


# =====================================================
# 5. PARALLEL SIMULATION
# =====================================================

def simulate():
    master = np.random.default_rng(SEED)
    grid = initialize_grid(master)
    near_road, center = create_infrastructure()

    history = [grid.copy()]
    percentages = []
    changes = []

    def record(g):
        percentages.append([np.mean(g == s) * 100 for s in range(5)])

    record(grid)

    workers = min(WORKERS, SIZE)
    row_blocks = np.array_split(np.arange(SIZE), workers)

    print("\nStarting Parallel Cellular Simulation")
    print("Grid size:", SIZE, "x", SIZE)
    print("Number of workers:", workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for it in range(ITERATIONS):
            n_res = count_neighbors(grid, RESIDENTIAL)
            n_com = count_neighbors(grid, COMMERCIAL)
            n_ind = count_neighbors(grid, INDUSTRIAL)
            n_wat = count_neighbors(grid, WATER)

            tasks = []
            for rows in row_blocks:
                s, e = rows[0], rows[-1] + 1
                tasks.append((
                    s, grid[s:e].copy(),
                    n_res[s:e].copy(), n_com[s:e].copy(),
                    n_ind[s:e].copy(), n_wat[s:e].copy(),
                    near_road[s:e].copy(), center[s:e].copy(),
                    int(master.integers(0, 2**31))   # fresh seed per block per step
                ))

            results = list(executor.map(update_chunk, tasks))

            new_grid = grid.copy()
            for s, chunk in results:
                new_grid[s:s + len(chunk)] = chunk

            changed = np.count_nonzero(new_grid != grid)
            grid = new_grid

            history.append(grid.copy())
            changes.append(changed)
            record(grid)
            print(f"Iteration {it + 1:02d}: {changed} cells changed")

    return history, np.array(percentages), changes


# =====================================================
# 6. DISPLAY
# =====================================================

def show_simulation(history):
    steps = [0, 5, 10, 15, 20]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    for i, step in enumerate(steps):
        ax = axes.flat[i]
        ax.imshow(history[step], cmap=CMAP, vmin=0, vmax=4,
                  interpolation="nearest")
        ax.set_title(f"Urban Growth - Iteration {step}")
        ax.axis("off")

    axes.flat[5].axis("off")
    legend_items = [Patch(facecolor=COLORS[i], label=NAMES[i]) for i in range(5)]
    axes.flat[5].legend(handles=legend_items, loc="center",
                        title="Land-use Categories", fontsize=11)

    plt.suptitle("Parallel Cellular Urban Growth Simulation", fontsize=15)
    plt.tight_layout()
    plt.show()


def show_graph(percentages, changes):
    iterations = range(ITERATIONS + 1)

    plt.figure(figsize=(10, 6))
    for i in range(5):
        plt.plot(iterations, percentages[:, i], label=NAMES[i],
                 color=COLORS[i], linewidth=2)
    plt.xlabel("Simulation Iteration")
    plt.ylabel("Percentage of Total Area (%)")
    plt.title("Land-use Changes Over Time")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()

    # Zoomed view without vegetation/water so growth is visible
    plt.figure(figsize=(10, 6))
    for i in (2, 3, 4):
        plt.plot(iterations, percentages[:, i], label=NAMES[i],
                 color=COLORS[i], linewidth=2)
    plt.xlabel("Simulation Iteration")
    plt.ylabel("Percentage of Total Area (%)")
    plt.title("Urban Land-use Growth (zoomed)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, ITERATIONS + 1), changes, marker="o", linewidth=2)
    plt.xlabel("Simulation Iteration")
    plt.ylabel("Number of Changed Cells")
    plt.title("Cell Updates Per Iteration")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def final_report(percentages, changes):
    print("\n========== FINAL LAND-USE REPORT ==========")
    for i in range(5):
        print(f"{NAMES[i]:15s}: {percentages[-1, i]:.2f}%")
    print("\nTotal cells changed:", sum(changes))
    print("Workers used:", WORKERS)
    print("===========================================")


# =====================================================
# 7. MAIN
# =====================================================

if __name__ == "__main__":
    history, percentages, changes = simulate()
    show_simulation(history)
    show_graph(percentages, changes)
    final_report(percentages, changes)
