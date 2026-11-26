"""Pull every NOVA-labelled product from the Open Food Facts Parquet export.

Only the columns we use are read, so DuckDB fetches a fraction of the file.
"""
import hashlib
import json
import time
from datetime import date

import duckdb

from nova.config import DATA, NUTRIENTS, OFF_PARQUET_URL, RAW

LOCAL_DUMP = DATA / "food.parquet"


def localized(col):
    # OFF stores multilingual text as [{lang, text}]; prefer the "main" entry.
    return (
        f"coalesce(list_filter({col}, lambda x: x.lang = 'main')[1].text, {col}[1].text)"
    )


def nutrient(name):
    return f'list_filter(nutriments, lambda x: x.name = \'{name}\')[1]."100g"'


def build_query(source):
    nutrient_cols = ",\n  ".join(
        f'{nutrient(n)} AS "{n.replace("-", "_")}_100g"' for n in NUTRIENTS
    )
    return f"""
SELECT
  code,
  {localized('product_name')} AS product_name,
  {localized('ingredients_text')} AS ingredients_text,
  lang,
  brands_tags,
  categories_tags,
  countries_tags,
  labels_tags,
  packaging_tags,
  food_groups_tags,
  additives_n,
  additives_tags,
  ingredients_n,
  ingredients_tags,
  ingredients_analysis_tags,
  ingredients_from_palm_oil_n,
  known_ingredients_n,
  unknown_ingredients_n,
  json_extract_string(ingredients, '$[*].id') AS ingredients_ordered,
  regexp_extract_all(ingredients, '"processing"[[:space:]]*:[[:space:]]*"([^"]+)"', 1) AS ingredients_processing,
  with_sweeteners,
  with_non_nutritive_sweeteners,
  no_nutrition_data,
  nutrition_data_per,
  {nutrient_cols},
  nutriscore_grade,
  completeness,
  created_t,
  unique_scans_n,
  misc_tags,
  data_quality_warnings_tags,
  data_quality_info_tags,
  nova_group,
  nova_groups_tags
FROM read_parquet('{source}')
WHERE nova_group BETWEEN 1 AND 4
  AND coalesce(obsolete, false) = false
"""


def main(source=None, out=RAW):
    source = source or (str(LOCAL_DUMP) if LOCAL_DUMP.exists() else OFF_PARQUET_URL)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET threads TO 4; SET memory_limit = '2500MB'; SET preserve_insertion_order = false; SET temp_directory = '{DATA / 'duckdb_tmp'}';")
    t0 = time.time()
    con.execute(f"COPY ({build_query(source)}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    stamp = DATA / "food.parquet.downloaded"
    downloaded = stamp.read_text().strip() if stamp.exists() else date.today().isoformat()
    meta = {
        "source": source,
        "licence": "Open Database License (ODbL) 1.0; contents under Database Contents License (DbCL) 1.0",
        "download_date": downloaded,
        "rows": n,
        "sha256_extract": sha,
        "seconds": round(time.time() - t0, 1),
    }
    (DATA / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
