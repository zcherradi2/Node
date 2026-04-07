import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors

# --- Configuration ---
W, H = 20, 20  # Width and Height of the boundary
RADIATION_RATE = 0.05 
GAMMA = 0.3
DOT_SIZE = 50

# 1. Create points exactly like before
points = []
for r in range(H):
    for c in range(W):
        x = c + (0.5 if r % 2 else 0)
        y = r * (np.sqrt(3) / 2)
        points.append([x, y, 0.0])

points = np.array(points)
coords = points[:, :2]
values = points[:, 2]
values[len(values) // 2] = 1.0

# 2. THE SPECIFIC CHANGE: Non-Euclidean Neighbor Search
neighbors_list = []
max_w = W
max_h = H * (np.sqrt(3) / 2)

for i in range(len(points)):
    # Calculate distance including "Wrap Around"
    dx = np.abs(coords[:, 0] - coords[i, 0])
    dy = np.abs(coords[:, 1] - coords[i, 1])
    
    # If distance is more than half the map, the "shortcut" across the edge is shorter
    dx = np.minimum(dx, max_w - dx)
    dy = np.minimum(dy, max_h - dy)
    
    dist = np.sqrt(dx**2 + dy**2)
    
    # Connect points that are close by (including across edges)
    indices = np.where((dist < 1.1) & (dist > 0))[0]
    neighbors_list.append(indices)

# 3. Build triangle triples from the triangular lattice
triangle_set = set()
for i in range(len(points)):
    neigh = neighbors_list[i]
    for a_idx in range(len(neigh)):
        for b_idx in range(a_idx + 1, len(neigh)):
            j = neigh[a_idx]
            k = neigh[b_idx]
            if k in neighbors_list[j]:
                d_ij = np.linalg.norm(coords[i] - coords[j])
                d_ik = np.linalg.norm(coords[i] - coords[k])
                d_jk = np.linalg.norm(coords[j] - coords[k])
                if (np.isclose(d_ij, d_ik, atol=1e-3) and
                    np.isclose(d_ij, d_jk, atol=1e-3)):
                    triangle_set.add(tuple(sorted((i, j, k))))

triangles = np.array(list(triangle_set), dtype=int)

fig, ax = plt.subplots(figsize=(7, 7), facecolor='black')
norm = mcolors.PowerNorm(gamma=GAMMA, vmin=0, vmax=0.05)
scat = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=DOT_SIZE, cmap='magma', norm=norm)
white_scatter = ax.scatter([], [], c='white', s=12, alpha=0.8, edgecolors='none')
plt.axis('off')

def update(frame):
    global values
    delta = np.zeros_like(values)
    for i in range(len(values)):
        if values[i] > 1e-6:
            share = (values[i] * RADIATION_RATE) / len(neighbors_list[i])
            delta[i] -= values[i] * RADIATION_RATE
            for n_idx in neighbors_list[i]:
                delta[n_idx] += share
    values += delta
    scat.set_array(values)

    # Compute weighted display points for each triangle
    weights = values[triangles]
    total_weight = np.sum(weights, axis=1)
    centroid = np.mean(coords[triangles], axis=1)
    zero_mask = total_weight == 0
    total_weight = total_weight[:, np.newaxis]
    total_weight[zero_mask, 0] = 1.0
    weighted_coords = np.sum(coords[triangles] * weights[:, :, np.newaxis], axis=1) / total_weight
    weighted_coords[zero_mask] = centroid[zero_mask]
    white_scatter.set_offsets(weighted_coords)

    return [scat, white_scatter]

ani = animation.FuncAnimation(fig, update, frames=15, interval=30, blit=True)
plt.show()