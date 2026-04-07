
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Configuration ---
POINTS_PER_ROW = 15
DIFFUSION_RATE = 0.1
FRAMES = 100

# Create coordinates for a triangular/hexagonal grid
points = []
for r in range(POINTS_PER_ROW):
    for c in range(POINTS_PER_ROW):
        # Offset every other row to create a triangular lattice
        x = c + (0.5 if r % 2 else 0)
        y = r * (np.sqrt(3) / 2)
        points.append([x, y, 0.0]) # [x, y, value]

points = np.array(points)

# Set the central point to 1.0 (the "source")
mid_idx = len(points) // 2
points[mid_idx, 2] = 1.0

# Setup Plot
fig, ax = plt.subplots(figsize=(7, 7))
scat = ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], 
                  s=300, cmap='viridis', edgecolors='white', vmin=0, vmax=0.5)

ax.set_aspect('equal')
plt.axis('off')

def get_neighbors(idx, all_points, threshold=1.1):
    """Finds indices of points within a certain distance."""
    dists = np.linalg.norm(all_points[:, :2] - all_points[idx, :2], axis=1)
    # Return indices where distance is small (neighbors) but not zero (itself)
    return np.where((dists < threshold) & (dists > 0))[0]

def update(frame):
    global points
    new_values = points[:, 2].copy()
    
    for i in range(len(points)):
        neighbor_indices = get_neighbors(i, points)
        if len(neighbor_indices) > 0:
            avg_neighbor_val = np.mean(points[neighbor_indices, 2])
            # Physics rule: change is proportional to the gradient
            new_values[i] += DIFFUSION_RATE * (avg_neighbor_val - points[i, 2])
    
    points[:, 2] = new_values
    scat.set_array(points[:, 2])
    return [scat]

ani = animation.FuncAnimation(fig, update, frames=FRAMES, interval=100, blit=True)
plt.show()