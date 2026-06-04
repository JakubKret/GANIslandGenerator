import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from torch.utils.data import Dataset, DataLoader


class ProceduralIslandDataset(Dataset):
    def __init__(self, num_islands=5000, size=64):
        print(f"Generowanie bazy {num_islands} proceduralnych wysp...")
        self.size = size
        self.num_islands = num_islands

        self.islands = self._generate_all_islands()
        print("Baza wysp gotowa!")

    def _generate_all_islands(self):
        islands = []
        x = np.linspace(-1, 1, self.size)
        y = np.linspace(-1, 1, self.size)
        X, Y = np.meshgrid(x, y)

        base_radius = np.sqrt(X ** 2 + Y ** 2)

        for _ in range(self.num_islands):
            elevation = 1.0 - base_radius

            noise = np.random.normal(0, 0.3, (self.size, self.size))

            noise_blurred = (noise + np.roll(noise, 1, axis=0) + np.roll(noise, 1, axis=1)) / 3

            elevation += noise_blurred
            elevation = np.clip(elevation, -1, 1)

            islands.append(torch.tensor(elevation, dtype=torch.float32).unsqueeze(0))

        return islands

    def __len__(self):
        return self.num_islands

    def __getitem__(self, idx):
        return self.islands[idx]

def plot_islands(islands_tensor):
    cmap = mcolors.ListedColormap(['#1E90FF', '#FFD700', '#228B22', '#808080'])
    bounds = [-1.0, -0.2, 0.1, 0.6, 1.0]  # Progi: Woda, Plaża, Trawa, Góry
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i, ax in enumerate(axes):
        img = islands_tensor[i].squeeze(0).numpy()
        ax.imshow(img, cmap=cmap, norm=norm)
        ax.axis('off')
        ax.set_title(f"Prawdziwa Wyspa #{i + 1}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    dataset = ProceduralIslandDataset(num_islands=10, size=64)
    sample_islands = [dataset[i] for i in range(5)]

    plot_islands(sample_islands)