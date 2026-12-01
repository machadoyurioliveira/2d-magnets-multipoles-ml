"""
train_cv_cgcnn.py

Treina e avalia o CGCNN nos MESMOS folds do XGBoost (lendo cv_folds.csv),
suportando três modos de arquitetura de grafo:
  --feature-mode standard : CGCNN original (atom_init.json, 92 dims, mean pooling global)
  --feature-mode mag      : CGCNN + 4 features magnéticas no nó (96 dims, mean pooling global)
  --feature-mode mag_pool : CGCNN + 4 features magnéticas no nó (96 dims) + Magnetic-Site Dual Pooling
                            (separa MeanPool e MaxPool dos centros magnéticos do MeanPool dos ligantes,
                            impedindo que os átomos não-magnéticos diluam o sinal de superexchange!)
"""

import os
import sys
import json
import time
import copy
import random
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset


def fixar_semente(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ExtendedCIFWrapper(Dataset):
    def __init__(self, base_dataset, feature_mode="standard", mag_features_path=None):
        self.base = base_dataset
        self.feature_mode = feature_mode
        self.mag_map = {}
        self.n_extra = 0
        self._cache = {}

        if feature_mode in ("mag", "mag_pool"):
            if not mag_features_path or not os.path.exists(mag_features_path):
                raise FileNotFoundError(f"Arquivo {mag_features_path} não encontrado.")
            with open(mag_features_path, "r") as f:
                self.mag_map = json.load(f)
            primeira = next(iter(self.mag_map.values()))
            self.n_extra = len(primeira[0]) if primeira else 4

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        if idx in self._cache:
            return self._cache[idx]

        (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id = self.base[idx]
        cif_id_str = str(cif_id).strip()

        if self.feature_mode in ("mag", "mag_pool"):
            n_atoms = atom_fea.shape[0]
            site_list = self.mag_map.get(cif_id_str, None)
            if site_list is not None and len(site_list) == n_atoms:
                extra = torch.tensor(site_list, dtype=atom_fea.dtype)
            else:
                extra = torch.zeros((n_atoms, self.n_extra), dtype=atom_fea.dtype)
            atom_fea = torch.cat([atom_fea, extra], dim=1)

        item = ((atom_fea, nbr_fea, nbr_fea_idx), target, cif_id_str)
        self._cache[idx] = item
        return item


class MagneticPoolCGCNN(nn.Module):
    """
    Evolução física do CrystalGraphConvNet para materiais magnéticos 2D:
      - Usa as mesmas camadas ConvLayer do CGCNN para propagar mensagens M <-> X <-> M.
      - Antes do pooling, identifica quais átomos são centros magnéticos (is_mag == 1, coluna 92 do atom_fea_orig).
      - Aplica Magnetic-Site Dual Pooling:
          crys_fea = [MeanPool(Sítios Magnéticos) || MaxPool(Sítios Magnéticos) || MeanPool(Ligantes)]
        concatenado com as estatísticas globais de MAGMOM da célula, evitando que células com muitos
        ligantes diluam o estado acumulado nos metais de transição!
    """
    def __init__(self, ConvLayer, orig_atom_fea_len, nbr_fea_len, atom_fea_len=64, n_conv=3, h_fea_len=64, dropout=0.20):
        super().__init__()
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.convs = nn.ModuleList([
            ConvLayer(atom_fea_len=atom_fea_len, nbr_fea_len=nbr_fea_len)
            for _ in range(n_conv)
        ])
        # 3 * atom_fea_len (mag_mean + mag_max + lig_mean) + 3 (mag_stats globais)
        pool_dim = 3 * atom_fea_len + 3
        self.conv_to_fc = nn.Linear(pool_dim, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        self.bn_h = nn.BatchNorm1d(h_fea_len)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(h_fea_len, 2)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx):
        # As últimas 4 colunas de atom_fea (92..95) são: [is_mag, is_mag*mag_media, is_mag*mag_soma, frac_mag]
        is_mag_all = (atom_fea[:, -4] > 0.5)
        mag_props_all = atom_fea[:, -3:]

        h = self.embedding(atom_fea)
        for conv_func in self.convs:
            h = conv_func(h, nbr_fea, nbr_fea_idx)

        crys_list = []
        for idx_map in crystal_atom_idx:
            h_crys = h[idx_map]
            mask_mag = is_mag_all[idx_map]
            props_crys = mag_props_all[idx_map]

            if mask_mag.any():
                h_mag = h_crys[mask_mag]
                mag_mean = torch.mean(h_mag, dim=0)
                mag_max = torch.max(h_mag, dim=0)[0]
                mag_stat = torch.mean(props_crys[mask_mag], dim=0)
            else:
                mag_mean = torch.mean(h_crys, dim=0)
                mag_max = torch.max(h_crys, dim=0)[0]
                mag_stat = torch.zeros(3, device=h.device, dtype=h.dtype)

            mask_lig = ~mask_mag
            if mask_lig.any():
                lig_mean = torch.mean(h_crys[mask_lig], dim=0)
            else:
                lig_mean = torch.zeros_like(mag_mean)

            crys_vec = torch.cat([mag_mean, mag_max, lig_mean, mag_stat], dim=0)
            crys_list.append(crys_vec.unsqueeze(0))

        crys_fea = torch.cat(crys_list, dim=0)
        crys_fea = self.conv_to_fc_softplus(self.conv_to_fc(crys_fea))
        if crys_fea.size(0) > 1:
            crys_fea = self.bn_h(crys_fea)
        crys_fea_drop = self.dropout(crys_fea)
        out = self.logsoftmax(self.fc_out(crys_fea_drop))
        return out


def construir_modelo_e_extrator(CrystalGraphConvNet, ConvLayer, orig_atom_fea_len, nbr_fea_len, args, device):
    if args.feature_mode == "mag_pool":
        model = MagneticPoolCGCNN(
            ConvLayer=ConvLayer,
            orig_atom_fea_len=orig_atom_fea_len,
            nbr_fea_len=nbr_fea_len,
            atom_fea_len=args.atom_fea_len,
            n_conv=args.n_conv,
            h_fea_len=args.h_fea_len,
            dropout=0.20,
        )
    else:
        model = CrystalGraphConvNet(
            orig_atom_fea_len=orig_atom_fea_len,
            nbr_fea_len=nbr_fea_len,
            atom_fea_len=args.atom_fea_len,
            n_conv=args.n_conv,
            h_fea_len=args.h_fea_len,
            n_h=args.n_h,
            classification=True,
        )
    model.to(device)

    ultimo_embedding = {"tensor": None}

    def _hook(module, inp, out):
        ultimo_embedding["tensor"] = out.detach()

    if hasattr(model, "conv_to_fc_softplus"):
        model.conv_to_fc_softplus.register_forward_hook(_hook)
    else:
        model.conv_to_fc.register_forward_hook(_hook)

    return model, ultimo_embedding


def treinar_uma_epoca(model, loader, criterion, optimizer, device):
    model.train()
    loss_total = 0.0
    n_total = 0
    for (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx), target, _ in loader:
        atom_fea = atom_fea.to(device)
        nbr_fea = nbr_fea.to(device)
        nbr_fea_idx = nbr_fea_idx.to(device)
        crystal_atom_idx = [c.to(device) for c in crystal_atom_idx]
        target_cls = target.view(-1).long().to(device)

        optimizer.zero_grad()
        out = model(atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        loss = criterion(out, target_cls)
        loss.backward()
        optimizer.step()

        bs = target_cls.size(0)
        loss_total += float(loss.item()) * bs
        n_total += bs

    return loss_total / max(n_total, 1)


@torch.no_grad()
def avaliar_e_extrair(model, ultimo_embedding, loader, criterion, device):
    model.eval()
    loss_total = 0.0
    n_total = 0

    todos_ids, todos_y, todas_probas, todos_embs = [], [], [], []

    for (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx), target, cif_ids in loader:
        atom_fea = atom_fea.to(device)
        nbr_fea = nbr_fea.to(device)
        nbr_fea_idx = nbr_fea_idx.to(device)
        crystal_atom_idx = [c.to(device) for c in crystal_atom_idx]
        target_cls = target.view(-1).long().to(device)

        out = model(atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        loss = criterion(out, target_cls)

        probas = torch.exp(out)[:, 1].cpu().numpy()
        emb_batch = ultimo_embedding["tensor"].cpu().numpy()

        bs = target_cls.size(0)
        loss_total += float(loss.item()) * bs
        n_total += bs

        todos_ids.extend([str(x) for x in cif_ids])
        todos_y.extend(target_cls.cpu().numpy().tolist())
        todas_probas.extend(probas.tolist())
        todos_embs.append(emb_batch)

    embs_concat = np.vstack(todos_embs) if todos_embs else np.empty((0, 0))
    return (
        loss_total / max(n_total, 1),
        todos_ids,
        np.array(todos_y, dtype=int),
        np.array(todas_probas, dtype=float),
        embs_concat,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cgcnn-repo", default=os.environ.get("CGCNN_REPO", os.path.expanduser("~/cgcnn")))
    ap.add_argument("--data-root", default=os.path.expanduser("~/cgcnn_root"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/cgcnn_results"))
    ap.add_argument("--feature-mode", choices=["standard", "mag", "mag_pool"], default="standard")
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--max-reps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--atom-fea-len", type=int, default=64)
    ap.add_argument("--h-fea-len", type=int, default=64)
    ap.add_argument("--n-conv", type=int, default=3)
    ap.add_argument("--n-h", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, args.cgcnn_repo)
    from cgcnn.data import CIFData, collate_pool
    from cgcnn.model import CrystalGraphConvNet, ConvLayer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"CGCNN CV & OOF Embedding Trainer | Modo: {args.feature_mode.upper()} | Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Ativa: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    fixar_semente(args.seed)

    folds_path = os.path.join(args.data_root, "cv_folds.csv")
    df_folds = pd.read_csv(folds_path)
    df_folds["ID"] = df_folds["ID"].astype(str)
    df_folds = df_folds[df_folds["convertido"] == 1].reset_index(drop=True)

    base_dataset = CIFData(args.data_root)
    mag_json_path = os.path.join(args.data_root, "mag_features.json")
    dataset = ExtendedCIFWrapper(base_dataset, feature_mode=args.feature_mode, mag_features_path=mag_json_path)

    id_to_idx, id_to_label = {}, {}
    t0 = time.time()
    for idx in range(len(dataset)):
        _, target, cif_id = dataset[idx]
        id_to_idx[str(cif_id)] = idx
        id_to_label[str(cif_id)] = int(target.item())
    print(f"  {len(dataset)} grafos cristalinos em cache ({time.time() - t0:.1f}s).")

    (sample_atom_fea, sample_nbr_fea, _), _, _ = dataset[0]
    orig_atom_fea_len = sample_atom_fea.shape[-1]
    nbr_fea_len = sample_nbr_fea.shape[-1]

    pasta_modo = os.path.join(args.out_dir, args.feature_mode)
    os.makedirs(pasta_modo, exist_ok=True)

    reps_para_rodar = [args.rep] if args.rep is not None else list(range(args.max_reps))

    for rep in reps_para_rodar:
        col_rep = f"r{rep}"
        print("\n" + "-" * 70)
        print(f"Iniciando Repetição r{rep} (5 folds) | Modo: {args.feature_mode}")
        print("-" * 70)

        oof_registros, metricas_folds = [], []

        for fold in range(5):
            seed_fold = args.seed + rep * 100 + fold
            fixar_semente(seed_fold)

            ids_teste = df_folds[df_folds[col_rep] == fold]["ID"].tolist()
            ids_resto = df_folds[df_folds[col_rep] != fold]["ID"].tolist()

            idx_teste = [id_to_idx[i] for i in ids_teste if i in id_to_idx]
            idx_resto = np.array([id_to_idx[i] for i in ids_resto if i in id_to_idx])
            y_resto = np.array([id_to_label[i] for i in ids_resto if i in id_to_idx])

            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=seed_fold)
            tr_sub, val_sub = next(sss.split(idx_resto, y_resto))
            idx_treino = idx_resto[tr_sub].tolist()
            idx_val = idx_resto[val_sub].tolist()

            train_loader = DataLoader(Subset(dataset, idx_treino), batch_size=args.batch_size, shuffle=True, collate_fn=collate_pool)
            val_loader = DataLoader(Subset(dataset, idx_val), batch_size=args.batch_size, shuffle=False, collate_fn=collate_pool)
            test_loader = DataLoader(Subset(dataset, idx_teste), batch_size=args.batch_size, shuffle=False, collate_fn=collate_pool)

            model, ultimo_embedding = construir_modelo_e_extrator(
                CrystalGraphConvNet, ConvLayer, orig_atom_fea_len, nbr_fea_len, args, device
            )
            criterion = nn.NLLLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

            melhor_val_loss = float("inf")
            melhor_estado = copy.deepcopy(model.state_dict())
            melhor_epoca = 0

            t_fold = time.time()
            for epoca in range(1, args.epochs + 1):
                treinar_uma_epoca(model, train_loader, criterion, optimizer, device)
                val_loss, _, y_val, p_val, _ = avaliar_e_extrair(model, ultimo_embedding, val_loader, criterion, device)
                scheduler.step(val_loss)

                if val_loss < melhor_val_loss:
                    melhor_val_loss = val_loss
                    melhor_estado = copy.deepcopy(model.state_dict())
                    melhor_epoca = epoca

            model.load_state_dict(melhor_estado)
            test_loss, test_ids, y_test, p_test, emb_test = avaliar_e_extrair(model, ultimo_embedding, test_loader, criterion, device)

            y_pred = (p_test >= 0.5).astype(int)
            f1_w = float(f1_score(y_test, y_pred, average="weighted"))
            acc = float(accuracy_score(y_test, y_pred))
            auc = float(roc_auc_score(y_test, p_test))

            dt = time.time() - t_fold
            print(f"  [r{rep} | fold {fold}] F1_w = {f1_w:.4f} | ROC-AUC = {auc:.4f} | "
                  f"Acc = {acc:.4f} | best_epoch = {melhor_epoca}/{args.epochs} ({dt:.1f}s)")

            metricas_folds.append({
                "rep": rep, "fold": fold, "f1_weighted": f1_w, "roc_auc": auc,
                "accuracy": acc, "best_epoch": melhor_epoca, "n_test": len(y_test),
            })

            for i_mat, cid in enumerate(test_ids):
                reg = {
                    "ID": str(cid), "Target_GS": int(y_test[i_mat]),
                    "rep": int(rep), "fold": int(fold),
                    "cgcnn_proba_afm": float(p_test[i_mat]),
                }
                for j_emb in range(emb_test.shape[1]):
                    reg[f"cgcnn_emb_{j_emb}"] = float(emb_test[i_mat, j_emb])
                oof_registros.append(reg)

        df_oof = pd.DataFrame(oof_registros)
        caminho_oof = os.path.join(pasta_modo, f"oof_rep_r{rep}.csv")
        df_oof.to_csv(caminho_oof, sep=";", index=False)

        f1_vals = [m["f1_weighted"] for m in metricas_folds]
        with open(os.path.join(pasta_modo, f"metrics_rep_r{rep}.json"), "w") as f:
            json.dump({
                "feature_mode": args.feature_mode, "rep": rep,
                "f1_weighted_mean": float(np.mean(f1_vals)),
                "f1_weighted_std": float(np.std(f1_vals)),
                "folds": metricas_folds,
            }, f, indent=2)

        print(f">> Repetição r{rep} concluída! F1 médio = {np.mean(f1_vals):.4f} +/- {np.std(f1_vals):.4f}")


if __name__ == "__main__":
    main()
