"""Reference lists: car catalog (typical new price in DA) and values used by the form."""

# brand -> model -> approximate new price in Algerian dinars
CATALOG: dict[str, dict[str, int]] = {
    "Renault": {"Symbol": 2_400_000, "Clio 4": 2_900_000, "Clio 5": 3_500_000, "Megane": 4_200_000},
    "Dacia": {"Logan": 2_300_000, "Sandero": 2_500_000, "Stepway": 2_900_000, "Duster": 3_600_000},
    "Peugeot": {"208": 3_200_000, "301": 3_000_000, "308": 4_300_000, "2008": 4_600_000},
    "Volkswagen": {"Polo": 3_300_000, "Golf 7": 4_800_000, "Golf 8": 6_200_000, "Caddy": 4_000_000},
    "Seat": {"Ibiza": 3_300_000, "Leon": 4_400_000},
    "Hyundai": {"Accent": 2_800_000, "i10": 2_100_000, "Tucson": 5_500_000},
    "Kia": {"Picanto": 2_100_000, "Rio": 2_700_000, "Sportage": 5_300_000},
    "Toyota": {"Yaris": 3_100_000, "Corolla": 4_500_000, "Hilux": 7_200_000},
    "Chery": {"Tiggo 2": 2_900_000, "Tiggo 4": 3_600_000},
    "Fiat": {"Tipo": 3_400_000, "Doblo": 3_800_000},
}

FUELS = ("essence", "diesel", "gpl")
GEARBOXES = ("manuelle", "automatique")


def brands() -> list[str]:
    return sorted(CATALOG)


def models_of(brand: str) -> list[str]:
    return sorted(CATALOG.get(brand, {}))
