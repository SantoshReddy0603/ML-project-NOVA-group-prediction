import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NOVA_DATA", Path.home() / "nova_data"))
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = ROOT / "models"

OFF_PARQUET_URL = (
    "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
)

RAW = DATA / "off_nova_raw.parquet"
CLEAN = DATA / "off_nova_clean.parquet"
SPLIT = DATA / "split.parquet"

SEED = 42
CLASSES = [1, 2, 3, 4]

NUTRIENTS = [
    "energy-kcal",
    "fat",
    "saturated-fat",
    "carbohydrates",
    "sugars",
    "fiber",
    "proteins",
    "salt",
    "sodium",
]

# Columns computed from the NOVA assignment itself; never used as features.
LEAKY_COLUMNS = ["nova_group", "nova_groups", "nova_groups_tags"]
LEAKY_TAG_PREFIXES = ("en:nova", "en:ultra-processed")

for p in (DATA, RESULTS, FIGURES, TABLES, MODELS):
    p.mkdir(parents=True, exist_ok=True)
