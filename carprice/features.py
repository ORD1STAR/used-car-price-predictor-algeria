"""Feature engineering: age, usage intensity, region, description flags, rare models."""

import re
import unicodedata

import pandas as pd

SOUTH = {
    "Adrar", "Biskra", "Bechar", "Tamanrasset", "Ouargla", "Illizi", "Tindouf", "El Oued",
    "Ghardaia", "Timimoun", "Bordj Badji Mokhtar", "Ouled Djellal", "Beni Abbes", "In Salah",
    "In Guezzam", "Touggourt", "Djanet", "El M'Ghair", "El Meniaa",
}  # fmt: skip
HIGHLANDS = {
    "Laghouat", "Oum El Bouaghi", "Batna", "Tebessa", "Tiaret", "Djelfa", "Setif", "Saida",
    "M'Sila", "El Bayadh", "Bordj Bou Arreridj", "Tissemsilt", "Khenchela", "Souk Ahras", "Naama",
}  # fmt: skip

FLAG_PATTERNS = {
    "first_hand": (r"premiere main", r"1ere main", r"1 ere main", r"first hand", "يد اولى"),
    "imported": (r"\bimport", r"dedouan", "مستوردة"),
    "full_options": (r"full option", r"toutes options", r"\bfull\b", "كامل الخيارات"),
    "accident": (r"accident", r"\bchoc\b", r"\bsinistr", "حادث"),
    "papers_ok": (r"papiers? ok", r"carte grise", r"dossier complet", r"\bpapiers\b", "وراق"),
}
FLAGS = list(FLAG_PATTERNS)
_FLAG_RES = {k: [re.compile(p) for p in v] for k, v in FLAG_PATTERNS.items()}

RARE_MODEL_MIN = 20


def region_of(wilaya: str) -> str:
    if wilaya in SOUTH:
        return "south"
    if wilaya in HIGHLANDS:
        return "highlands"
    return "north"


def _plain(text) -> str:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return text.replace("أ", "ا").replace("إ", "ا")


def description_flags(text) -> dict[str, int]:
    plain = _plain(text)
    return {flag: int(any(r.search(plain) for r in res)) for flag, res in _FLAG_RES.items()}


def rare_models(df: pd.DataFrame, min_count: int = RARE_MODEL_MIN) -> set[str]:
    counts = df.groupby(["brand", "model"]).size()
    return {f"{b}|{m}" for (b, m), n in counts.items() if n < min_count}


def model_group(brand: str, model: str, rare: set[str], known: set[str] | None = None) -> str:
    """Model name, or "<brand> other" for rare or unseen models."""
    key = f"{brand}|{model}"
    if key in rare or (known is not None and model not in known):
        return f"{brand} other"
    return model


def engineer(
    df: pd.DataFrame,
    reference_year: int,
    rare: set[str] | None = None,
    known_models: set[str] | None = None,
) -> pd.DataFrame:
    """Add engineered columns; optional inputs (description, seller type) default sensibly."""
    rare = rare or set()
    out = df.copy()
    out["car_age"] = (reference_year - out["year"]).clip(lower=0)
    out["km_per_year"] = out["mileage"] / out["car_age"].clip(lower=1)
    out["region"] = out["wilaya"].map(region_of)
    out["model_group"] = [
        model_group(b, m, rare, known_models)
        for b, m in zip(out["brand"], out["model"], strict=True)
    ]
    if "seller_type" not in out:
        out["seller_type"] = "unknown"
    out["seller_type"] = out["seller_type"].fillna("unknown")
    text = out["title"].fillna("") + " " if "title" in out else pd.Series("", index=out.index)
    if "description" in out:
        text = text + out["description"].fillna("")
    flags = pd.DataFrame([description_flags(t) for t in text], index=out.index)
    for flag in FLAGS:
        out[flag] = flags[flag] if len(flags) else 0
    return out
