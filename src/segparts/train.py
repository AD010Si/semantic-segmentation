"""Training loop: Adam + cosine annealing, best epoch kept by validation mean Dice."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PartsDataset
from .losses import combined_loss
from .metrics import mean_dice
from .model import UNet


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    preds, gts = [], []
    for imgs, labs, _ in loader:
        pred = model(imgs.to(device)).argmax(1).cpu().numpy()
        preds += [p.astype(np.uint8) for p in pred]
        gts += [g.astype(np.uint8) for g in labs.numpy()]
    return mean_dice(preds, gts)


def train_unet(paths, fit_ids, val_ids, device, epochs=25, batch_size=16, lr=1e-3, num_workers=2, log=print):
    train_loader = DataLoader(PartsDataset(paths, fit_ids, augment=True), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(PartsDataset(paths, val_ids), batch_size=batch_size, num_workers=num_workers)
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_dice, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for imgs, labs, _ in train_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            opt.zero_grad()
            loss = combined_loss(model(imgs), labs)
            loss.backward()
            opt.step()
            running += loss.item() * imgs.size(0)
            seen += imgs.size(0)
        sched.step()
        val_dice = evaluate(model, val_loader, device)
        log(f"epoch {epoch + 1:2d}/{epochs}  train_loss {running / max(seen, 1):.4f}  val_dice {val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_dice
