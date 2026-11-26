"""The 58 official wilayas and normalization of free-text wilaya names."""

import re
import unicodedata

# code -> (official name, Arabic name)
WILAYAS: dict[int, tuple[str, str]] = {
    1: ("Adrar", "أدرار"),
    2: ("Chlef", "الشلف"),
    3: ("Laghouat", "الأغواط"),
    4: ("Oum El Bouaghi", "أم البواقي"),
    5: ("Batna", "باتنة"),
    6: ("Bejaia", "بجاية"),
    7: ("Biskra", "بسكرة"),
    8: ("Bechar", "بشار"),
    9: ("Blida", "البليدة"),
    10: ("Bouira", "البويرة"),
    11: ("Tamanrasset", "تمنراست"),
    12: ("Tebessa", "تبسة"),
    13: ("Tlemcen", "تلمسان"),
    14: ("Tiaret", "تيارت"),
    15: ("Tizi Ouzou", "تيزي وزو"),
    16: ("Alger", "الجزائر"),
    17: ("Djelfa", "الجلفة"),
    18: ("Jijel", "جيجل"),
    19: ("Setif", "سطيف"),
    20: ("Saida", "سعيدة"),
    21: ("Skikda", "سكيكدة"),
    22: ("Sidi Bel Abbes", "سيدي بلعباس"),
    23: ("Annaba", "عنابة"),
    24: ("Guelma", "قالمة"),
    25: ("Constantine", "قسنطينة"),
    26: ("Medea", "المدية"),
    27: ("Mostaganem", "مستغانم"),
    28: ("M'Sila", "المسيلة"),
    29: ("Mascara", "معسكر"),
    30: ("Ouargla", "ورقلة"),
    31: ("Oran", "وهران"),
    32: ("El Bayadh", "البيض"),
    33: ("Illizi", "إليزي"),
    34: ("Bordj Bou Arreridj", "برج بوعريريج"),
    35: ("Boumerdes", "بومرداس"),
    36: ("El Tarf", "الطارف"),
    37: ("Tindouf", "تندوف"),
    38: ("Tissemsilt", "تيسمسيلت"),
    39: ("El Oued", "الوادي"),
    40: ("Khenchela", "خنشلة"),
    41: ("Souk Ahras", "سوق أهراس"),
    42: ("Tipaza", "تيبازة"),
    43: ("Mila", "ميلة"),
    44: ("Ain Defla", "عين الدفلى"),
    45: ("Naama", "النعامة"),
    46: ("Ain Temouchent", "عين تموشنت"),
    47: ("Ghardaia", "غرداية"),
    48: ("Relizane", "غليزان"),
    49: ("Timimoun", "تيميمون"),
    50: ("Bordj Badji Mokhtar", "برج باجي مختار"),
    51: ("Ouled Djellal", "أولاد جلال"),
    52: ("Beni Abbes", "بني عباس"),
    53: ("In Salah", "عين صالح"),
    54: ("In Guezzam", "عين قزام"),
    55: ("Touggourt", "تقرت"),
    56: ("Djanet", "جانت"),
    57: ("El M'Ghair", "المغير"),
    58: ("El Meniaa", "المنيعة"),
}

OFFICIAL_NAMES = [name for name, _ in WILAYAS.values()]

# common spellings that differ from the official name beyond accents/case
EXTRA_ALIASES = {
    "algiers": "Alger",
    "alger centre": "Alger",
    "el djazair": "Alger",
    "dzayer": "Alger",
    "wahran": "Oran",
    "bba": "Bordj Bou Arreridj",
    "bordj": "Bordj Bou Arreridj",
    "tizi": "Tizi Ouzou",
    "bel abbes": "Sidi Bel Abbes",
    "sba": "Sidi Bel Abbes",
    "bougie": "Bejaia",
    "msila": "M'Sila",
    "el mghair": "El M'Ghair",
    "temouchent": "Ain Temouchent",
    "oum el bouaghi": "Oum El Bouaghi",
}

_PREFIX_RE = re.compile(r"^(wilaya( de| d)?|ولاية)\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]")
_SPACES_RE = re.compile(r"\s+")


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.lower().replace("'", "").replace("-", " ")
    text = _NON_WORD_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()
    return _PREFIX_RE.sub("", text)


_LOOKUP: dict[str, str] = {}
for _code, (_name, _arabic) in WILAYAS.items():
    _LOOKUP[_key(_name)] = _name
    _LOOKUP[_key(_arabic)] = _name
for _alias, _name in EXTRA_ALIASES.items():
    _LOOKUP[_key(_alias)] = _name


def normalize_wilaya(value) -> str | None:
    """Official wilaya name for a free-text value or code, or None when unknown."""
    if value is None:
        return None
    text = str(value).strip()
    match = re.match(r"^(\d{1,2})(\b|$)", text)
    if match:
        code = int(match.group(1))
        return WILAYAS[code][0] if code in WILAYAS else None
    return _LOOKUP.get(_key(text))
