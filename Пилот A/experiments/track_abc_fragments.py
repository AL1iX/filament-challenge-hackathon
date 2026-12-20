"""Generate labeled image fragments without reading any course archives."""
import numpy as np
from scipy.spatial import cKDTree


SIZE = 96
FRAMES = 5
FRAME = 2
SEED = 508103
REPEATS = 8
KINDS = ("clear", "faint_arm", "dark_gap", "curved", "close_crossings", "near_touch")


def shape(kind, rng):
    u = np.linspace(-23, 23, 161)
    straight = np.column_stack((u, np.zeros_like(u)))
    angle = rng.uniform(np.deg2rad(40), np.deg2rad(78))
    second = np.column_stack((u * np.cos(angle), u * np.sin(angle)))
    if kind == "near_touch":
        return [straight, straight + [3.0, rng.uniform(-5, 5)]], u
    if kind == "close_crossings":
        separation = rng.uniform(3.0, 7.0)
        return [straight, second - [separation/2, 0], second + [separation/2, 0]], u
    if kind == "curved":
        scale = rng.uniform(2.4, 4.3)
        offset = 4.1 * np.tanh(u / scale)
        return [np.column_stack((u, offset)), np.column_stack((u, -offset))], u
    return [straight, second], u


def fragments():
    grid = np.indices((SIZE, SIZE)).reshape(2, -1).T
    for kind_index, kind in enumerate(KINDS):
        for repeat in range(REPEATS):
            seed = SEED + REPEATS * kind_index + repeat
            rng = np.random.default_rng(seed)
            axes, arc = shape(kind, rng)
            angle = rng.uniform(0, 2*np.pi)
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            center = SIZE/2 + rng.uniform(-5, 5, size=2)
            shift = rng.uniform(-0.9, 0.9, size=2)
            amplitude = rng.uniform(110, 150)
            noise = rng.uniform(9, 14)
            raw, masks, tracks = [], [], {}
            for frame in range(FRAMES):
                background = 800 + 0.15 * grid[:, 0] + 0.4 * grid[:, 1]
                image = background + rng.normal(0, noise, len(grid))
                mask = np.zeros(len(grid), dtype=bool)
                tracks[frame] = {}
                for i, axis in enumerate(axes):
                    curve = axis @ rotation + center + (frame-FRAME) * shift
                    tracks[frame][i] = curve
                    distance, nearest = cKDTree(curve).query(grid)
                    attenuation = np.ones(len(arc))
                    if kind == "faint_arm" and i == 1:
                        attenuation[arc > 1.5] = 0.10 + 0.025 * repeat
                    if kind == "dark_gap" and i == 1:
                        attenuation[(arc > 2.0) & (arc < 5.0 + 0.5 * repeat)] = 0.04
                    image += amplitude * attenuation[nearest] * np.exp(-0.5 * (distance / 1.05)**2)
                    mask |= distance <= 1.45
                raw.append(np.rint(image.reshape(SIZE, SIZE)).astype(np.uint16))
                masks.append(mask.reshape(SIZE, SIZE))
            yield f"{kind}-{repeat+1:02}", kind, seed, np.asarray(raw), np.asarray(masks), tracks
