"""Paso 3 – Extracción de características con backbone congelado (OE2).

Como el bloque convolucional está congelado (transfer learning sin fine-tuning),
las características de cada corte se calculan UNA vez y se guardan. Así la
validación leave-one-out solo reentrena la cabeza clasificadora, lo que la hace
viable en una GPU de 8 GB.

La aumentación se aplica a la imagen ANTES del backbone: por cada corte se
precalculan n_aug vistas aumentadas (usadas solo al entrenar) y una vista limpia
(usada para predecir).

Salida: data/processed/features/<backbone>/<cohorte>.npz con
  clean      (N_cortes, D)          características sin aumentar
  aug        (N_cortes, n_aug, D)   características de las vistas aumentadas
  patient    (N_cortes,)            paciente al que pertenece cada corte
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .common import LOG, base_parser, get_device, load_config, out_dir, set_seed, setup_logging

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Backbone sin capas densas de clasificación + pooling global promedio."""
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        body, dim = nn.Sequential(*list(m.children())[:-1]), 2048          # hasta avgpool
    elif name == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        body, dim = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1)), 512
    else:
        raise ValueError(f"backbone desconocido: {name}")
    net = nn.Sequential(body, nn.Flatten())
    for prm in net.parameters():
        prm.requires_grad_(False)
    return net.eval(), dim


def random_augment(x: torch.Tensor, a: dict, g: torch.Generator) -> torch.Tensor:
    """Aumentación geométrica + de intensidad sobre un lote (B, 3, H, W) en [0, 1]."""
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=g)
    ang = torch.deg2rad(u(-a["rotation_deg"], a["rotation_deg"]))
    sc = u(*a["scale"])
    flip = torch.where(torch.rand(B, generator=g) < a["hflip_p"], -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, torch.zeros(B)], 1),
                         torch.stack([sin * flip, cos, torch.zeros(B)], 1)], 1)
    grid = F.affine_grid(theta.to(x), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gamma = u(*a["intensity_gamma"]).view(B, 1, 1, 1).to(x)
    return x.clamp(0, 1).pow(gamma)


@torch.no_grad()
def embed(net: nn.Module, x: torch.Tensor, device, bs: int) -> np.ndarray:
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].to(device, dtype=torch.float32)
        b = (b - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
        out.append(net(b).float().cpu())
    return torch.cat(out).numpy()


def extract_cohort(cfg: dict, backbone: str, cohort: str, net, dim: int, device) -> None:
    fcfg = cfg["features"]
    man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{cohort}.csv")
    sdir = out_dir(cfg, "slices", cohort)
    clean, aug, pids = [], [], []
    g = torch.Generator().manual_seed(cfg["seed"])
    for i, pid in enumerate(man["patient_id"]):
        if i % 10 == 0:
            LOG.info("[%s/%s] extrayendo paciente %d/%d", backbone, cohort, i + 1, len(man))
        f = sdir / f"{pid}.npz"
        if not f.exists():
            LOG.warning("[%s] sin cortes para %s (¿falló el preprocesamiento?); se omite", cohort, pid)
            continue
        x = torch.from_numpy(np.load(f)["slices"].astype(np.float32))      # (k, 3, H, W)
        clean.append(embed(net, x, device, fcfg["batch_size"]))
        views = [embed(net, random_augment(x, fcfg["augment"], g), device, fcfg["batch_size"])
                 for _ in range(fcfg["n_aug"])]
        aug.append(np.stack(views, axis=1))                                 # (k, n_aug, D)
        pids += [pid] * len(x)
    d = out_dir(cfg, "features", backbone)
    np.savez_compressed(d / f"{cohort}.npz", clean=np.concatenate(clean).astype(np.float32),
                        aug=np.concatenate(aug).astype(np.float16), patient=np.array(pids))
    LOG.info("[%s/%s] %d cortes de %d pacientes, D=%d", backbone, cohort, len(pids), len(set(pids)), dim)


def run(cfg: dict, backbones: list[str] | None = None) -> None:
    """Extrae y guarda las características de todas las cohortes para cada backbone."""
    set_seed(cfg["seed"])
    device = get_device(cfg)
    LOG.info("dispositivo: %s", device)
    for bb in (backbones or cfg["features"]["backbones"]):
        LOG.info("[%s] cargando backbone (la primera vez descarga los pesos ImageNet)", bb)
        net, dim = build_backbone(bb, cfg["features"]["pretrained"])
        net = net.to(device)
        for cohort in cfg["cohorts"]:
            extract_cohort(cfg, bb, cohort, net, dim, device)


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--backbone", default=None, help="extraer solo este backbone")
    args = p.parse_args()
    setup_logging()
    run(load_config(args.config), [args.backbone] if args.backbone else None)


if __name__ == "__main__":
    main()
