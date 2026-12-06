"""Загрузка фиксированных версий и построение общей выборки для пяти работ."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
ANIME = "https://github.com/NKID00/BangumiAnimeDataset/releases/download/v0.2.0/bgm_anime_dataset.json"
FILES = {
    "banking77_train.csv": (BANK + "train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    "banking77_test.csv": (BANK + "test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    "bgm_anime_dataset.json": (ANIME, "0abdc83adf10039da7927068c771a3bbb84e3349f299034cc39874d1c4c28f61"),
}


def prepare_data():
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in FILES.items():
        path = raw / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        with tempfile.NamedTemporaryFile(dir=raw, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            request = Request(url, headers={"User-Agent": "AI-Frameworks-Labs/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Контрольная сумма {name} не совпадает с версией проекта")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return raw


def load_splits():
    """В каждом словаре сначала train, затем test. Таблицы содержат столбец y."""
    raw = prepare_data()
    bank = []
    for split in ("train", "test"):
        frame = pd.read_csv(raw / f"banking77_{split}.csv")
        frame["key"] = frame.text.str.casefold().str.split().str.join(" ")
        bank.append(frame.drop_duplicates("key").copy())
    bank[0] = bank[0].loc[~bank[0].key.isin(bank[1].key)].copy()
    labels = sorted(bank[0].category.unique())
    codes = {label: i for i, label in enumerate(labels)}
    for frame in bank:
        frame["y"] = frame.category.map(codes).astype(int)

    records = json.loads((raw / "bgm_anime_dataset.json").read_bytes())
    anime = pd.DataFrame({
        "id": row["id"], "summary": row.get("summary") or "",
        "episodes": row.get("eps"), "date": row.get("air_date"),
        "y": row["rating"]["score"],
    } for row in records).drop_duplicates("id").sort_values("id")
    dates = pd.to_datetime(anime.pop("date"), format="%Y-%m-%d", errors="coerce")
    anime["year"] = dates.dt.year
    anime["month"] = dates.dt.month
    anime["episodes"] = pd.to_numeric(anime.episodes, errors="coerce").where(lambda s: s > 0)
    train, test = train_test_split(anime, test_size=0.2, random_state=SEED)
    return {
        "classification": tuple(f.reset_index(drop=True) for f in bank),
        "regression": tuple(f.reset_index(drop=True) for f in (train, test)),
    }


if __name__ == "__main__":
    for task, (train, test) in load_splits().items():
        print(f"{task}: train={len(train)}, test={len(test)}")
