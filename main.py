import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors

# --- Configuration ---
W, H = 20, 20
RADIATION_RATE = 0.05 
GAMMA = 0.3
DOT_SIZE = 50

# 1. Create points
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

# Boundaries for wrapping
max_w = W
max_h = H * (np.sqrt(3) / 2)

# 2. Torus Neighbor Search
neighbors_list = []
for i in range(len(points)):
    dx = np.abs(coords[:, 0] - coords[i, 0])
    dy = np.abs(coords[:, 1] - coords[i, 1])
    dx = np.minimum(dx, max_w - dx)
    dy = np.minimum(dy, max_h - dy)
    dist = np.sqrt(dx**2 + dy**2)
    indices = np.where((dist < 1.1) & (dist > 0))[0]
    neighbors_list.append(indices)

# 3. Build triangle triples
triangle_set = set()
for i in range(len(points)):
    neigh = neighbors_list[i]
    for n1 in neigh:
        for n2 in neigh:
            if n1 < n2 and n1 in neighbors_list[n2]:
                triangle_set.add(tuple(sorted((i, n1, n2))))

triangles = np.array(list(triangle_set))

# --- Visualization Setup ---
fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
norm = mcolors.PowerNorm(gamma=GAMMA, vmin=0, vmax=0.05)
scat = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=DOT_SIZE, cmap='magma', norm=norm, edgecolors='none')
white_scatter = ax.scatter([], [], c='white', s=5, alpha=0.6)
plt.axis('off')
ax.set_xlim(-1, max_w + 1)
ax.set_ylim(-1, max_h + 1)

def update(frame):
    global values
    # Radiation Logic
    delta = np.zeros_like(values)
    for i in range(len(values)):
        if values[i] > 1e-6:
            outflow = values[i] * RADIATION_RATE
            delta[i] -= outflow
            delta[neighbors_list[i]] += outflow / len(neighbors_list[i])
    values += delta
    scat.set_array(values)

    # Visualization Object Logic (White Points)
    # Correcting for Torus wrapping so centroids don't snap to screen center
    t_coords = coords[triangles] # Shape (NumTri, 3, 2)
    
    # Reference point is the first vertex of each triangle
    ref = t_coords[:, 0, :][:, np.newaxis, :]
    diff = t_coords - ref
    
    # Adjust coordinates that wrap around boundaries
    diff[:, :, 0] = np.where(diff[:, :, 0] > max_w/2, diff[:, :, 0] - max_w, diff[:, :, 0])
    diff[:, :, 0] = np.where(diff[:, :, 0] < -max_w/2, diff[:, :, 0] + max_w, diff[:, :, 0])
    diff[:, :, 1] = np.where(diff[:, :, 1] > max_h/2, diff[:, :, 1] - max_h, diff[:, :, 1])
    diff[:, :, 1] = np.where(diff[:, :, 1] < -max_h/2, diff[:, :, 1] + max_h, diff[:, :, 1])

    # Weighted center calculation
    w = values[triangles][:, :, np.newaxis]
    total_w = np.sum(w, axis=1)
    # Prevent division by zero
    safe_w = np.where(total_w == 0, 1.0, total_w)
    
    local_weighted = np.sum(diff * w, axis=1) / safe_w
    final_coords = (ref[:, 0, :] + local_weighted) % [max_w, max_h]
    
    white_scatter.set_offsets(final_coords)
    return [scat, white_scatter]

ani = animation.FuncAnimation(fig, update, frames=100, interval=30, blit=True)
plt.show()