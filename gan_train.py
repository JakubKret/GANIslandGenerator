import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

from gan_data_setup import ProceduralIslandDataset
from gan_model import IslandGenerator, IslandDiscriminator


def save_generated_islands(tensor, epoch):
    cmap = mcolors.ListedColormap(['#1E90FF', '#FFD700', '#228B22', '#808080'])
    bounds = [-1.0, -0.2, 0.1, 0.6, 1.0]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i in range(5):
        img = tensor[i].detach().cpu().squeeze(0).numpy()
        axes[i].imshow(img, cmap=cmap, norm=norm)
        axes[i].axis('off')
        axes[i].set_title(f"Epoka {epoch}")

    plt.tight_layout()
    plt.savefig(f"gan_result_epoch_{epoch}.png")
    plt.close()
    print(f"Zapisano wizualizację: gan_result_epoch_{epoch}.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Uruchamiam Ring Walki na: {device}")

    batch_size = 64
    latent_dim = 100
    epochs = 50
    save_interval=10

    os.makedirs("checkpoints", exist_ok=True)

    dataset = ProceduralIslandDataset(num_islands=2000, size=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    netG = IslandGenerator(latent_dim).to(device)
    netD = IslandDiscriminator().to(device)

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=0.0002, betas=(0.5, 0.999))

    fixed_noise = torch.randn(5, latent_dim, 1, 1, device=device)

    print("\nRozpoczynam bitwę Policjant vs Fałszerz...")
    for epoch in range(1, epochs + 1):
        for i, real_islands in enumerate(dataloader):
            current_batch_size = real_islands.size(0)
            real_islands = real_islands.to(device)

            label_real = torch.ones((current_batch_size, 1), device=device)
            label_fake = torch.zeros((current_batch_size, 1), device=device)

            netD.zero_grad()
            output_real = netD(real_islands)
            loss_D_real = criterion(output_real, label_real)

            noise = torch.randn(current_batch_size, latent_dim, 1, 1, device=device)
            fake_islands = netG(noise)

            output_fake = netD(fake_islands.detach())
            loss_D_fake = criterion(output_fake, label_fake)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            optimizerD.step()

            netG.zero_grad()

            output_fake_for_G = netD(fake_islands)
            loss_G = criterion(output_fake_for_G, label_real)

            loss_G.backward()
            optimizerG.step()

        print(f"Epoka [{epoch}/{epochs}] | Błąd Policjanta: {loss_D.item():.4f} | Błąd Fałszerza: {loss_G.item():.4f}")

        if epoch % save_interval == 0 or epoch == epochs:
            with torch.no_grad():
                generated = netG(fixed_noise)
                save_generated_islands(generated, epoch)

            checkpoint_path = f"checkpoints/island_gan_epoch_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'netG_state_dict': netG.state_dict(),
                'netD_state_dict': netD.state_dict()
            }, checkpoint_path)
            print(f"Zapisano stan obu sieci do: {checkpoint_path}")

    print("\nTrening zakończony! Sprawdź wygenerowane pliki .png w folderze projektu.")


if __name__ == "__main__":
    main()