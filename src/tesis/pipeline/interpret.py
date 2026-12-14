"""Paso 6 – Interpretabilidad de los modelos multimodales (OE5).

Para cada backbone y modelo (las fusiones, con el baseline como referencia para la imagen)
repite el LOO con las mismas semillas, lo que reproduce exactamente las predicciones guardadas,
y, para el paciente excluido de cada fold, calcula con el modelo de ese fold:

  ablación de modalidad   entrada de imagen o tabular reemplazada por la media del entrenamiento
  descomposición          término de imagen y término tabular del logit (la capa de salida es lineal)
  permutación             cada variable tabular tomada de otro paciente (n_permutations veces)
  oclusión por secuencia  canal T1c / T2 / FLAIR = occlusion_value antes del backbone
  Grad-CAM                mapa sobre la última capa convolucional y fracción de su energía dentro
                          del tumor; se repite con cabezas sin entrenar (prueba de cordura)

Lo mismo con el modelo final sobre la cohorte externa. Del modelo attention se guardan además
los pesos de la compuerta del modelo final en ambas cohortes. El modelo clínico se interpreta
solo por permutación. Diseño y motivos en docs/decisiones.md (OE5).

Salidas: results/metrics/<backbone>/<modelo>/interpret/ (por paciente) y
results/metrics/interpret/ (tablas resumen).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

from .common import LOG, base_parser, get_device, load_config, out_dir, setup_logging
from .features import IMAGENET_MEAN, IMAGENET_STD, build_backbone
from .preprocess import tumor_masks
from .train_baseline import fit_ensemble, make_head
from .train_fusion import (FusionNet, _cohort_names, fit_clinical, fit_fusion, load_multimodal,
                           load_tabular, predict_clinical)

SUFFIX = {"LOO": "loo", "externa": "externa"}


# ------------------------------------------------------------------ modelos
class Ensemble:
    """Las cabezas de un fold (una por semilla) con sus estandarizaciones, en torch."""

    def __init__(self, fitted, kind: str, device):
        self.kind, self.members = kind, []
        as_t = lambda v: None if v is None else torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        for f in fitted:
            model, stats = (f[0], (f[1], f[2], None, None)) if kind == "baseline" else f
            self.members.append((model, *map(as_t, stats)))

    def _inputs(self, member, x, z, drop_img=False, drop_tab=False):
        model, mu, sd, tmu, tsd = member
        xs = torch.zeros_like(x) if drop_img else (x - mu) / sd      # 0 = media del entrenamiento
        if self.kind == "baseline":
            return model, xs, None
        zs = torch.zeros_like(z) if drop_tab else (z - tmu) / tsd
        return model, xs, zs

    def logits(self, x, z=None, drop_img=False, drop_tab=False) -> torch.Tensor:
        """x: features crudas (N, D); z: variables tabulares crudas (N, T). Devuelve (semillas, N)."""
        out = []
        for m in self.members:
            model, xs, zs = self._inputs(m, x, z, drop_img, drop_tab)
            out.append(model(xs).squeeze(1) if zs is None else model(xs, zs))
        return torch.stack(out)

    def parts(self, x, z) -> torch.Tensor:
        """Descomposición exacta del logit de una fusión: (semillas, N, 2) = [término imagen, término tabular]."""
        out = []
        for m in self.members:
            model, xs, zs = self._inputs(m, x, z)
            h_img, h_tab = model.img(xs), model.tab(zs)
            if model.gate is not None:
                h_img = h_img * torch.sigmoid(model.gate(h_tab))
            w, h = model.out.weight[0], h_img.shape[1]
            out.append(torch.stack([h_img @ w[:h], h_tab @ w[h:]], dim=1))
        return torch.stack(out)

    def gates(self, z) -> torch.Tensor:
        """Pesos de la compuerta (semillas, N, hidden) del modelo attention."""
        return torch.stack([torch.sigmoid(m.gate(m.tab((z - tmu) / tsd))) for m, _, _, tmu, tsd in self.members])

    def randomized(self, d_img: int, d_tab: int, cfg: dict, method: str, seed: int) -> "Ensemble":
        """Mismas estandarizaciones con cabezas de igual arquitectura SIN entrenar (prueba de cordura)."""
        new = copy.copy(self)
        new.members = []
        for s, (_, *stats) in enumerate(self.members):
            torch.manual_seed(seed + s)
            head = (make_head(d_img, cfg["train"]) if self.kind == "baseline"
                    else FusionNet(d_img, d_tab, cfg["train"], cfg["fusion"], method))
            new.members.append((head.to(stats[0].device).eval(), *stats))
        return new


class Backbone:
    """El mismo backbone congelado de features.py, con acceso a la capa de Grad-CAM."""

    def __init__(self, cfg: dict, name: str, device):
        self.net, self.dim = build_backbone(name, cfg["features"]["pretrained"])
        self.net = self.net.to(device)
        self.layer = self.net.get_submodule(cfg["interpretability"]["gradcam_layer"][name])
        self.device = device
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    def _x(self, slices: np.ndarray) -> torch.Tensor:
        return (torch.as_tensor(slices, dtype=torch.float32, device=self.device) - self.mean) / self.std

    @torch.no_grad()
    def embed(self, slices: np.ndarray) -> torch.Tensor:
        return self.net(self._x(slices))

    def forward_with_maps(self, slices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Features y activaciones de la capa de Grad-CAM, con grafo para derivar."""
        store = {}
        hook = self.layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
        try:
            feats = self.net(self._x(slices).requires_grad_(True))
        finally:
            hook.remove()
        return feats, store["a"]


def grad_cam(acts: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Grad-CAM (Selvaraju et al., 2017): canales ponderados por su gradiente medio, con ReLU."""
    g, = torch.autograd.grad(score.sum(), acts, retain_graph=True)
    return torch.relu((g.mean(dim=(2, 3), keepdim=True) * acts).sum(1)).detach()


def cam_in_tumor(cam: torch.Tensor, mask: np.ndarray, brain: np.ndarray) -> dict:
    """Por corte: fracción de la energía del mapa dentro del tumor y del cerebro, y fracción de área
    del tumor y del cerebro (ambas respecto del corte completo de 224 × 224)."""
    m = torch.as_tensor(mask, dtype=torch.float32, device=cam.device)
    b = torch.as_tensor(brain, dtype=torch.float32, device=cam.device)
    up = F.interpolate(cam[:, None], size=m.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    tot = up.sum((1, 2))
    nan = torch.full_like(tot, float("nan"))
    frac = lambda w: torch.where(tot > 0, (up * w).sum((1, 2)) / tot, nan).cpu().numpy()
    return {"energia_tumor": frac(m), "energia_cerebro": frac(b), "area_tumor": m.mean((1, 2)).cpu().numpy(),
            "area_cerebro": b.mean((1, 2)).cpu().numpy()}


# ------------------------------------------------------------------ análisis por paciente
def donors(tab_patient: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """(n, R, T): valor de reemplazo de cada variable del paciente i en la permutación r."""
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(len(tab_patient)) for _ in range(n_perm)])     # (R, n)
    return tab_patient[perms.T]


def permuted_rows(tab_row: np.ndarray, don: np.ndarray) -> np.ndarray:
    """(R, T, T): fila tabular con SOLO la variable v reemplazada, para cada r y v."""
    R, T = don.shape
    rows = np.repeat(tab_row[None, None], R, 0).repeat(T, 1)
    idx = np.arange(T)
    rows[:, idx, idx] = don
    return rows


def analyze_patient(ens: Ensemble, rand: Ensemble, bb: Backbone, slices: np.ndarray, clean: np.ndarray,
                    tab_row: np.ndarray, mask: np.ndarray, don: np.ndarray, cfg: dict):
    dev, k = bb.device, len(clean)
    icfg, thr = cfg["interpretability"], cfg["train"]["threshold"]
    fusion = ens.kind == "fusion"
    prob = lambda lg: float(torch.sigmoid(lg).mean())                    # promedio de semillas y de cortes
    x = torch.as_tensor(clean, dtype=torch.float32, device=dev)
    z = torch.as_tensor(np.repeat(tab_row[None], k, 0), dtype=torch.float32, device=dev)
    out, perm = {}, None
    with torch.no_grad():
        out["p_orig"] = prob(ens.logits(x, z))
        if fusion:
            out["p_sin_imagen"] = prob(ens.logits(x, z, drop_img=True))
            out["p_sin_tabular"] = prob(ens.logits(x, z, drop_tab=True))
            c = ens.parts(x, z).mean((0, 1)).cpu().numpy()
            out["logit_imagen"], out["logit_tabular"] = float(c[0]), float(c[1])
            rows = permuted_rows(tab_row, don)                           # (R, T, T)
            R, T = rows.shape[:2]
            zb = torch.as_tensor(np.repeat(rows.reshape(R * T, -1), k, 0), dtype=torch.float32, device=dev)
            lg = ens.logits(x.repeat(R * T, 1), zb)                      # (S, R*T*k), bloques de k cortes
            perm = torch.sigmoid(lg).reshape(len(ens.members), R * T, k).mean((0, 2)).reshape(R, T).cpu().numpy()
        for c, ch in enumerate(cfg["preprocess"]["channels"]):
            occ = slices.copy()
            occ[:, c] = icfg["occlusion_value"]
            out[f"p_sin_{ch}"] = prob(ens.logits(bb.embed(occ), z))

    feats, acts = bb.forward_with_maps(slices)
    lg = ens.logits(feats, z)
    out["p_recalculada"] = prob(lg.detach())                             # control: features recalculadas
    sign = 1.0 if out["p_orig"] >= thr else -1.0                         # mapa de la clase predicha
    out["clase_mapa"] = int(sign > 0)
    cam = grad_cam(acts, sign * lg.mean(0))
    cam_rand = grad_cam(acts, sign * rand.logits(feats, z).mean(0))
    met = cam_in_tumor(cam, mask, (slices > 0).any(1))
    for key, v in met.items():
        out[f"cam_{key}"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    a, b = cam.flatten(1).cpu().numpy(), cam_rand.flatten(1).cpu().numpy()
    rho = [spearmanr(u, w)[0] if u.std() > 0 and w.std() > 0 else np.nan for u, w in zip(a, b)]
    out["cam_spearman_sin_entrenar"] = float(np.nanmean(rho)) if np.isfinite(rho).any() else float("nan")
    rel = cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-12)        # se guarda relativo al máximo del corte
    return out, rel.cpu().numpy().astype(np.float16), perm


# ------------------------------------------------------------------ ejecución
def _ensure_masks(cfg: dict) -> None:
    for name in cfg["cohorts"]:
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv")
        if not all((out_dir(cfg, "masks", name) / f"{p}.npz").exists() for p in man["patient_id"]):
            LOG.info("generando máscaras de tumor alineadas con los cortes (una sola vez)")
            tumor_masks(cfg)
            return


def run(cfg: dict, backbone: str, model: str, bb: Backbone | None = None) -> None:
    """Interpretación de un modelo (`baseline`, `fusion_single_level` o `fusion_attention`) de un backbone."""
    device = get_device(cfg)
    t, icfg = cfg["train"], cfg["interpretability"]
    kind = "baseline" if model == "baseline" else "fusion"
    method = model.removeprefix("fusion_")
    bb = bb or Backbone(cfg, backbone, device)
    tr_name, ex_name = _cohort_names(cfg)
    names = {"LOO": tr_name, "externa": ex_name}
    data = {ev: load_multimodal(cfg, backbone, c) for ev, c in names.items()}
    tr = data["LOO"]
    rdir = out_dir(cfg, "results", backbone, model, "interpret")
    saved = {"LOO": f"oof_{tr_name}.csv", "externa": f"external_{ex_name}.csv"}

    def fit(train_pids: list[str], seed: int) -> tuple[Ensemble, Ensemble]:
        if kind == "baseline":
            ens = Ensemble(fit_ensemble(tr, np.isin(tr["patient"], train_pids), t, seed, device), kind, device)
        else:
            ens = Ensemble(fit_fusion(tr, train_pids, cfg, method, seed, device), kind, device)
        return ens, ens.randomized(bb.dim, tr["tab"].shape[1], cfg, method, cfg["seed"] + 77_777)

    for ev, d in data.items():
        t0 = time.time()
        don = donors(d["tab_patient"], icfg["n_permutations"], cfg["seed"])
        perm = np.full((len(d["pids"]), icfg["n_permutations"], d["tab"].shape[1]), np.nan, dtype=np.float32)
        rows, cams = [], {}
        if ev == "externa":
            ens, rand = fit(tr["pids"], cfg["seed"])                       # modelo final, como en train_*
        for i, pid in enumerate(d["pids"]):
            if ev == "LOO":
                ens, rand = fit(tr["pids"][:i] + tr["pids"][i + 1:], cfg["seed"] + 1000 * i)
            sel = d["patient"] == pid
            slices = np.load(out_dir(cfg, "slices", names[ev]) / f"{pid}.npz")["slices"].astype(np.float32)
            mask = np.load(out_dir(cfg, "masks", names[ev]) / f"{pid}.npz")["mask"]
            res, cam, p = analyze_patient(ens, rand, bb, slices, d["clean"][sel], d["tab_patient"][i], mask, don[i], cfg)
            rows.append({"patient_id": pid, "y": int(d["y_patient"][i]), **res})
            cams[pid] = cam
            if p is not None:
                perm[i] = p
            if (i + 1) % 10 == 0 or i + 1 == len(d["pids"]):
                LOG.info("[%s/%s] %s %d/%d (%.0f s)", backbone, model, ev, i + 1, len(d["pids"]), time.time() - t0)
        df = pd.DataFrame(rows)
        ref = pd.read_csv(out_dir(cfg, "results", backbone, model) / saved[ev]).set_index("patient_id")
        dif = float(np.abs(df["p_orig"].to_numpy() - ref.loc[df["patient_id"], "prob_mutant"].to_numpy()).max())
        (LOG.info if dif < 1e-3 else LOG.warning)("[%s/%s] %s: diferencia máxima con las predicciones guardadas = %.2e",
                                                  backbone, model, ev, dif)
        df.to_csv(rdir / f"pacientes_{SUFFIX[ev]}.csv", index=False)
        np.savez_compressed(rdir / f"gradcam_{SUFFIX[ev]}.npz", **cams)
        if kind == "fusion":
            np.savez_compressed(rdir / f"permutacion_{SUFFIX[ev]}.npz", probs=perm, pids=np.array(d["pids"]),
                                variables=np.array(cfg["fusion"]["tabular"]))
        if ev == "externa" and method == "attention":
            g = {}
            for e2, d2 in data.items():
                with torch.no_grad():
                    g[SUFFIX[e2]] = ens.gates(torch.as_tensor(d2["tab_patient"], device=device)).cpu().numpy()
                g[f"pids_{SUFFIX[e2]}"] = np.array(d2["pids"])
            np.savez_compressed(rdir / "compuerta.npz", **g)


def run_clinical(cfg: dict) -> None:
    """Importancia por permutación del modelo solo clínico, con el mismo protocolo (LOO + externa)."""
    icfg = cfg["interpretability"]
    tr_name, ex_name = _cohort_names(cfg)
    rdir = out_dir(cfg, "results", "clinical", "interpret")

    def cohort(name):
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv")
        pids = man["patient_id"].tolist()
        return pids, man["label"].to_numpy().astype(int), load_tabular(cfg, name, pids)

    pids, y, X = cohort(tr_name)
    final = fit_clinical(X, y, cfg)
    for ev, (pp, yy, XX) in {"LOO": (pids, y, X), "externa": cohort(ex_name)}.items():
        don = donors(XX, icfg["n_permutations"], cfg["seed"])
        perm = np.zeros((len(pp), *don.shape[1:]), dtype=np.float32)
        p0 = np.zeros(len(pp))
        for i in range(len(pp)):
            m = final if ev == "externa" else fit_clinical(np.delete(X, i, 0), np.delete(y, i), cfg)
            p0[i] = predict_clinical(m, XX[[i]])[0]
            rows = permuted_rows(XX[i], don[i])
            perm[i] = predict_clinical(m, rows.reshape(-1, XX.shape[1])).reshape(rows.shape[:2])
        pd.DataFrame({"patient_id": pp, "y": yy, "p_orig": p0}).to_csv(rdir / f"pacientes_{SUFFIX[ev]}.csv", index=False)
        np.savez_compressed(rdir / f"permutacion_{SUFFIX[ev]}.npz", probs=perm, pids=np.array(pp),
                            variables=np.array(cfg["fusion"]["tabular"]))


# ------------------------------------------------------------------ resúmenes
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC por rangos (Mann-Whitney), equivalente a roc_auc_score y mucho más rápida en el bootstrap."""
    y = np.asarray(y).astype(bool)
    r = rankdata(p)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_drop(y, p0, p1, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Caída del AUC (original − condición) con IC 95 % por bootstrap pareado estratificado."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(fast_auc(y[i], p0[i]) - fast_auc(y[i], p1[i]))
    return fast_auc(y, p0) - fast_auc(y, p1), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _models(cfg: dict) -> list[tuple[str, str]]:
    return [(bb, m) for bb in cfg["features"]["backbones"] for m in cfg["interpretability"]["models"]]


def gate_pc1(cfg: dict, backbone: str, seed_index: int = 0) -> pd.DataFrame:
    """Primera componente principal de la compuerta (ejes de UCSF-PDGM) por paciente, con sus variables."""
    g = np.load(out_dir(cfg, "results", backbone, "fusion_attention", "interpret") / "compuerta.npz")
    tr_name, ex_name = _cohort_names(cfg)
    A = g["loo"][seed_index]
    mu = A.mean(0)
    _, sv, vt = np.linalg.svd(A - mu, full_matrices=False)
    out = []
    for ev, name in (("LOO", tr_name), ("externa", ex_name)):
        pids = g[f"pids_{SUFFIX[ev]}"].tolist()
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv").set_index("patient_id")
        X = load_tabular(cfg, name, pids)
        df = pd.DataFrame(X, columns=cfg["fusion"]["tabular"]).assign(
            patient_id=pids, cohorte=ev, y=man.loc[pids, "label"].to_numpy(),
            pc1=(g[SUFFIX[ev]][seed_index] - mu) @ vt[0], var_explicada_pc1=sv[0] ** 2 / (sv ** 2).sum())
        out.append(df)
    return pd.concat(out, ignore_index=True)


def patients(cfg: dict, evaluation: str) -> dict[str, pd.DataFrame]:
    """Resultados por paciente de cada modelo interpretado, {"<backbone>/<modelo>": df}."""
    return {f"{bb}/{m}": pd.read_csv(out_dir(cfg, "results", bb, m, "interpret") / f"pacientes_{SUFFIX[evaluation]}.csv")
            for bb, m in _models(cfg)}


def gradcam_examples(cfg: dict, backbone: str, model: str, evaluation: str, pids: list[str]) -> list[dict]:
    """Cortes, mapa de Grad-CAM y máscara del tumor de los pacientes pedidos (para figuras)."""
    tr_name, ex_name = _cohort_names(cfg)
    cohort = tr_name if evaluation == "LOO" else ex_name
    rdir = out_dir(cfg, "results", backbone, model, "interpret")
    cams = np.load(rdir / f"gradcam_{SUFFIX[evaluation]}.npz")
    df = pd.read_csv(rdir / f"pacientes_{SUFFIX[evaluation]}.csv").set_index("patient_id")
    out = []
    for pid in pids:
        r = df.loc[pid]
        out.append({"slices": np.load(out_dir(cfg, "slices", cohort) / f"{pid}.npz")["slices"],
                    "mask": np.load(out_dir(cfg, "masks", cohort) / f"{pid}.npz")["mask"], "cam": cams[pid],
                    "title": f"{pid}\n{'mutante' if r['y'] == 1 else 'wildtype'} · P(mut) = {r['p_orig']:.2f}"})
    return out


def cam_per_patient_from_saved(cfg: dict, backbone: str, model: str, evaluation: str) -> pd.DataFrame:
    """Recalcula, desde los mapas guardados por `run` (gradcam_*.npz), las fracciones de energía y área
    de cada corte, sin reentrenar. Los mapas están guardados relativos al máximo de su corte, y las
    fracciones no cambian al escalar el mapa, así que el resultado es el mismo que en `analyze_patient`
    (salvo el redondeo a float16). Agrega la referencia del cerebro:

      energia_tumor_en_cerebro   de la energía que cae DENTRO del cerebro, qué fracción cae en el tumor
      area_tumor_en_cerebro      qué fracción del cerebro (en el corte) ocupa el tumor
    Por paciente: promedio de sus cortes, igual que las columnas cam_* de pacientes_*.csv.
    """
    tr_name, ex_name = _cohort_names(cfg)
    cohort = tr_name if evaluation == "LOO" else ex_name
    cams = np.load(out_dir(cfg, "results", backbone, model, "interpret") / f"gradcam_{SUFFIX[evaluation]}.npz")
    rows = []
    for pid in cams.files:
        slices = np.load(out_dir(cfg, "slices", cohort) / f"{pid}.npz")["slices"].astype(np.float32)
        mask = np.load(out_dir(cfg, "masks", cohort) / f"{pid}.npz")["mask"]
        met = cam_in_tumor(torch.as_tensor(cams[pid].astype(np.float32)), mask, (slices > 0).any(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            met["energia_tumor_en_cerebro"] = met["energia_tumor"] / met["energia_cerebro"]
            met["area_tumor_en_cerebro"] = met["area_tumor"] / met["area_cerebro"]
        rows.append({"patient_id": pid, **{k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
                                           for k, v in met.items()}})
    return pd.DataFrame(rows)


def _ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """mean(num) / mean(den) y su IC 95 % por bootstrap de pacientes (se remuestrean pacientes, no cortes).
    Estimación e IC usan los MISMOS pacientes: los que tienen ambos valores definidos (un paciente cuyo mapa
    es 0 en todos sus cortes no tiene energía definida)."""
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if len(num) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def summarize_gradcam_brain(cfg: dict) -> pd.DataFrame:
    """Complemento descriptivo de la tabla de Grad-CAM (agregado el 10/11/2026, DESPUÉS de ver los resultados;
    ver docs/decisiones.md). No reemplaza la métrica pre-especificada: agrega (a) la energía que cae fuera del
    cerebro, (b) el enriquecimiento medido dentro del cerebro y (c) IC 95 % por bootstrap de pacientes.

      enriquecimiento           = media(energía en tumor) / media(área del tumor)            [pre-especificado]
      enriquecimiento_cerebro   = media(energía en tumor / energía en cerebro)
                                  / media(área del tumor / área del cerebro)                  [nuevo]
    Ambos valen 1 si el mapa se reparte sin preferir el tumor (sobre el corte o sobre el cerebro).
    """
    n_boot, seed, thr = cfg["evaluation"]["bootstrap"], cfg["seed"], cfg["train"]["threshold"]
    out = []
    for bb, model in _models(cfg):
        rdir = out_dir(cfg, "results", bb, model, "interpret")
        for ev, suf in SUFFIX.items():
            pts = pd.read_csv(rdir / f"pacientes_{suf}.csv")
            new = cam_per_patient_from_saved(cfg, bb, model, ev)
            df = pts[["patient_id", "y", "p_orig", "cam_energia_tumor"]].merge(new, on="patient_id", validate="1:1")
            # control: lo recalculado desde el .npz debe coincidir con lo que guardó `run`
            dif = float(np.nanmax(np.abs(df["cam_energia_tumor"] - df["energia_tumor"])))
            (LOG.info if dif < 5e-3 else LOG.warning)("[%s/%s] %s: dif. máx. de energía en tumor recalculada = %.1e",
                                                     bb, model, ev, dif)
            ok = (df["p_orig"] >= thr).astype(int) == df["y"]
            for grupo, g in (("todos", df), ("aciertos", df[ok]), ("errores", df[~ok])):
                et, at = g["energia_tumor"].to_numpy(), g["area_tumor"].to_numpy()
                etb, atb = g["energia_tumor_en_cerebro"].to_numpy(), g["area_tumor_en_cerebro"].to_numpy()
                enr, lo, hi = _ratio_ci(et, at, n_boot, seed)
                enr_b, lo_b, hi_b = _ratio_ci(etb, atb, n_boot, seed)
                out.append({"modelo": f"{bb}/{model}", "evaluación": ev, "grupo": grupo, "n": len(g),
                            "n_mapa_vacío": int((~np.isfinite(et)).sum()), "dif_control": dif,
                            "energía_fuera_cerebro": 1 - g["energia_cerebro"].mean(),
                            "área_fuera_cerebro": 1 - g["area_cerebro"].mean(),
                            "enriquecimiento": enr, "ic95_inf": lo, "ic95_sup": hi,
                            "energía_tumor_en_cerebro": np.nanmean(etb), "área_tumor_en_cerebro": np.nanmean(atb),
                            "enriquecimiento_cerebro": enr_b, "ic95_inf_cerebro": lo_b, "ic95_sup_cerebro": hi_b})
    res = pd.DataFrame(out)
    res.to_csv(out_dir(cfg, "results", "interpret") / "gradcam_cerebro.csv", index=False)
    return res


def summarize(cfg: dict) -> dict[str, pd.DataFrame]:
    """Tablas resumen de OE5 a partir de lo que guardó `run` (no reentrena nada)."""
    n_boot, seed, thr = cfg["evaluation"]["bootstrap"], cfg["seed"], cfg["train"]["threshold"]
    variables = cfg["fusion"]["tabular"]
    abl, dec, cam, perm, gate = [], [], [], [], []
    for bb, model in _models(cfg):
        rdir = out_dir(cfg, "results", bb, model, "interpret")
        name = f"{bb}/{model}"
        for ev, suf in SUFFIX.items():
            df = pd.read_csv(rdir / f"pacientes_{suf}.csv")
            y, p0 = df["y"].to_numpy(), df["p_orig"].to_numpy()
            conds = [c for c in df.columns if c.startswith("p_sin_")]
            for c in conds:
                d, lo, hi = paired_drop(y, p0, df[c].to_numpy(), n_boot, seed)
                abl.append({"modelo": name, "evaluación": ev, "condición": c.removeprefix("p_"),
                            "auc_original": fast_auc(y, p0), "auc_condición": fast_auc(y, df[c].to_numpy()),
                            "caída_auc": d, "ic95_inf": lo, "ic95_sup": hi})
            if "logit_imagen" in df:
                dec.append({"modelo": name, "evaluación": ev,
                            "auc_término_imagen": fast_auc(y, df["logit_imagen"].to_numpy()),
                            "auc_término_tabular": fast_auc(y, df["logit_tabular"].to_numpy()),
                            "de_término_imagen": df["logit_imagen"].std(), "de_término_tabular": df["logit_tabular"].std()})
            ok = (p0 >= thr).astype(int) == y
            for grupo, g in (("todos", df), ("aciertos", df[ok]), ("errores", df[~ok])):
                cam.append({"modelo": name, "evaluación": ev, "grupo": grupo, "n": len(g),
                            "energía_tumor": g["cam_energia_tumor"].mean(),
                            "energía_tumor_mediana": g["cam_energia_tumor"].median(),
                            "área_tumor": g["cam_area_tumor"].mean(),
                            "enriquecimiento": g["cam_energia_tumor"].mean() / g["cam_area_tumor"].mean(),
                            "energía_cerebro": g["cam_energia_cerebro"].mean(),
                            "spearman_sin_entrenar": g["cam_spearman_sin_entrenar"].mean()})
            if model == "fusion_attention" and ev == "externa":
                g = np.load(rdir / "compuerta.npz")
                for s in range(g["loo"].shape[0]):
                    pc = gate_pc1(cfg, bb, s)
                    for ev2, h in pc.groupby("cohorte"):
                        A = g[SUFFIX[ev2]][s]
                        row = {"backbone": bb, "semilla": s, "evaluación": ev2, "peso_medio": A.mean(),
                               "variabilidad_entre_pacientes": A.std(0).mean(),
                               "var_explicada_pc1": h["var_explicada_pc1"].iloc[0],
                               # el signo de una componente principal es arbitrario: AUC sin orientación
                               "auc_pc1_clase": max(fast_auc(h["y"], h["pc1"]), fast_auc(h["y"], -h["pc1"]))}
                        row |= {f"spearman_pc1_{v}": spearmanr(h["pc1"], h[v])[0] for v in variables}
                        gate.append(row)
    for name, sub in [(f"{bb}/{m}", out_dir(cfg, "results", bb, m, "interpret"))
                      for bb, m in _models(cfg) if m != "baseline"] + [("clinical", out_dir(cfg, "results", "clinical", "interpret"))]:
        for ev, suf in SUFFIX.items():
            df = pd.read_csv(sub / f"pacientes_{suf}.csv")
            pr = np.load(sub / f"permutacion_{suf}.npz")["probs"]           # (n, R, T)
            y, a0 = df["y"].to_numpy(), fast_auc(df["y"], df["p_orig"])
            for v, var in enumerate(variables):
                drops = np.array([a0 - fast_auc(y, pr[:, r, v]) for r in range(pr.shape[1])])
                perm.append({"modelo": name, "evaluación": ev, "variable": var, "auc_original": a0,
                             "caída_auc_media": drops.mean(), "caída_auc_de": drops.std(ddof=1)})
    out = {"ablacion": pd.DataFrame(abl), "descomposicion": pd.DataFrame(dec), "gradcam": pd.DataFrame(cam),
           "permutacion": pd.DataFrame(perm), "compuerta": pd.DataFrame(gate)}
    d = out_dir(cfg, "results", "interpret")
    for k, df in out.items():
        df.to_csv(d / f"{k}.csv", index=False)
    out["gradcam_cerebro"] = summarize_gradcam_brain(cfg)        # complemento post hoc (10/11/2026)
    return out


def run_all(cfg: dict, backbones: list[str] | None = None, models: list[str] | None = None) -> dict:
    """Todo OE5: máscaras (si faltan), cada modelo de cada backbone, el clínico y los resúmenes."""
    _ensure_masks(cfg)
    device = get_device(cfg)
    for b in (backbones or cfg["features"]["backbones"]):
        bb = Backbone(cfg, b, device)
        for m in (models or cfg["interpretability"]["models"]):
            run(cfg, b, m, bb)
        del bb
        torch.cuda.empty_cache()
    run_clinical(cfg)
    return {} if (backbones or models) else summarize(cfg)      # el resumen necesita todos los modelos


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--backbone", default=None)
    p.add_argument("--model", default=None, choices=["baseline", "fusion_single_level", "fusion_attention"])
    p.add_argument("--solo-resumen", action="store_true", help="solo recalcula las tablas resumen")
    args = p.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    if args.solo_resumen:
        summarize(cfg)
    else:
        run_all(cfg, [args.backbone] if args.backbone else None, [args.model] if args.model else None)


if __name__ == "__main__":
    main()
