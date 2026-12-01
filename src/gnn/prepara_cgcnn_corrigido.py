"""
prepara_cgcnn_corrigido.py

Cria /home/m.yuri/cgcnn_root_corrigido/ (via symlinks dos .cif, json e cv_folds.csv)
e gera id_prop.csv com os rotulos corrigidos de dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv,
preservando exatamente o formato original de /home/m.yuri/cgcnn_root/id_prop.csv.
"""
import os
import pandas as pd

SRC_ROOT = "/home/m.yuri/cgcnn_root"
DST_ROOT = "/home/m.yuri/cgcnn_root_corrigido"
CORR_CSV = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv"


def main():
    os.makedirs(DST_ROOT, exist_ok=True)
    df_corr = pd.read_csv(CORR_CSV, sep=";", usecols=["ID", "Target_GS"])
    df_corr["ID"] = df_corr["ID"].astype(str)
    map_y = dict(zip(df_corr["ID"], df_corr["Target_GS"].astype(int)))

    # Symlink todos os arquivos (exceto id_prop.csv)
    n_links = 0
    for fn in os.listdir(SRC_ROOT):
        if fn == "id_prop.csv":
            continue
        src = os.path.join(SRC_ROOT, fn)
        dst = os.path.join(DST_ROOT, fn)
        if not os.path.exists(dst):
            os.symlink(src, dst)
            n_links += 1

    # Atualiza id_prop.csv mantendo ordem e formato exato (ID,target sem cabecalho)
    src_id_prop = os.path.join(SRC_ROOT, "id_prop.csv")
    dst_id_prop = os.path.join(DST_ROOT, "id_prop.csv")
    df_ip = pd.read_csv(src_id_prop, header=None, names=["ID", "target"])
    df_ip["ID"] = df_ip["ID"].astype(str)
    n_changed = int((df_ip["target"].astype(int) != df_ip["ID"].map(map_y)).sum())
    df_ip["target"] = df_ip["ID"].map(map_y)
    assert not df_ip["target"].isna().any(), "IDs faltando no CSV corrigido!"
    df_ip.to_csv(dst_id_prop, header=False, index=False)

    print(f"cgcnn_root_corrigido pronto: {n_links} symlinks | {len(df_ip)} linhas em id_prop.csv | {n_changed} rotulos atualizados.")


if __name__ == "__main__":
    main()
