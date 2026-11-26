"""Clean the raw NOVA extract (DuckDB, so memory stays bounded on an 8 GB machine).

Decisions (each one is discussed in the report):
  * one row per barcode (the most recently created record wins);
  * salt is the kept sodium measure; sodium only fills gaps (salt = 2.5 x sodium);
  * nutrient values outside physical limits become NULL rather than being clipped,
    because a clipped value still looks like a real measurement. Rules apply in order:
    each macro in [0, 100] g, energy in [0, 900] kcal, saturated fat <= fat, sugars <= carbs,
    and if fat + carbs + protein + fibre + salt > 105 g the whole panel is dropped;
  * near-duplicates (same normalised name, first brand and ingredient list) keep one row;
  * products sharing an identical normalised ingredient list form one group, so a recipe
    sold under several barcodes or store brands never straddles train and test.
"""
import json
import time

import duckdb

from nova.config import CLEAN, DATA, RAW, TABLES

MACROS = ["fat_100g", "saturated_fat_100g", "carbohydrates_100g", "sugars_100g",
          "fiber_100g", "proteins_100g", "salt_100g"]
PANEL = ["fat_100g", "carbohydrates_100g", "proteins_100g", "fiber_100g", "salt_100g"]


def norm(col):
    return f"trim(regexp_replace(lower(strip_accents(coalesce({col}, ''))), '[^a-z0-9]+', ' ', 'g'))"


def count(con, sql):
    return con.execute(sql).fetchone()[0]


def main():
    con = duckdb.connect()
    con.execute(f"SET threads TO 4; SET memory_limit = '2500MB'; SET preserve_insertion_order = false; "
                f"SET temp_directory = '{DATA / 'duckdb_tmp'}';")
    t0 = time.time()
    log = {"raw_rows": count(con, f"SELECT count(*) FROM '{RAW}'")}

    con.execute(f"""
    CREATE TEMP TABLE t AS
    SELECT * REPLACE (
             coalesce(salt_100g, sodium_100g * 2.5) AS salt_100g,
             CASE WHEN length(trim(coalesce(ingredients_text, ''))) = 0 THEN NULL ELSE ingredients_text END AS ingredients_text),
           salt_100g IS NULL AND sodium_100g IS NOT NULL AS salt_filled
    FROM '{RAW}'
    QUALIFY row_number() OVER (PARTITION BY code ORDER BY created_t DESC NULLS LAST) = 1
    """)
    log["after_code_dedup"] = count(con, "SELECT count(*) FROM t")
    log["salt_filled_from_sodium"] = count(con, "SELECT count_if(salt_filled) FROM t")

    for c in MACROS:
        bad = f"NOT ({c} BETWEEN 0 AND 100)"
        log[f"invalid_{c}"] = count(con, f"SELECT count_if({bad}) FROM t")
        con.execute(f"UPDATE t SET {c} = NULL WHERE {bad}")
    bad = "NOT (energy_kcal_100g BETWEEN 0 AND 900)"
    log["invalid_energy_kcal"] = count(con, f"SELECT count_if({bad}) FROM t")
    con.execute(f"UPDATE t SET energy_kcal_100g = NULL WHERE {bad}")

    for col, parent, key in (("saturated_fat_100g", "fat_100g", "sat_fat_gt_fat"),
                             ("sugars_100g", "carbohydrates_100g", "sugars_gt_carbs")):
        bad = f"{col} > {parent} + 0.5"
        log[key] = count(con, f"SELECT count_if({bad}) FROM t")
        con.execute(f"UPDATE t SET {col} = NULL WHERE {bad}")

    bad = "(" + " + ".join(f"coalesce({c}, 0)" for c in PANEL) + ") > 105"
    log["macro_sum_gt_105"] = count(con, f"SELECT count_if({bad}) FROM t")
    con.execute("UPDATE t SET " + ", ".join(f"{c} = NULL" for c in MACROS) + f" WHERE {bad}")

    con.execute(f"""
    CREATE TEMP TABLE u AS
    SELECT * EXCLUDE (sodium_100g, salt_filled),
           coalesce(brands_tags[1], '') AS first_brand,
           {norm('product_name')} AS name_norm,
           {norm('ingredients_text')} AS ingr_norm
    FROM t
    QUALIFY name_norm = '' OR ingr_norm = ''
         OR row_number() OVER (PARTITION BY name_norm, first_brand, ingr_norm ORDER BY code) = 1""")
    con.execute("DROP TABLE t")
    log["near_duplicates_dropped"] = log["after_code_dedup"] - count(con, "SELECT count(*) FROM u")

    con.execute(f"""
    COPY (
      SELECT * EXCLUDE (name_norm, ingr_norm),
             CASE WHEN ingr_norm <> '' THEN 'i_' || md5(ingr_norm)[:16] ELSE 'c_' || code END AS group_id
      FROM u ORDER BY code
    ) TO '{CLEAN}' (FORMAT parquet, COMPRESSION zstd)""")

    log["rows"], log["groups"] = con.execute(f"SELECT count(*), count(DISTINCT group_id) FROM '{CLEAN}'").fetchone()
    log["class_counts"] = {int(k): int(v) for k, v in
                           con.execute(f"SELECT nova_group, count(*) FROM '{CLEAN}' GROUP BY 1 ORDER BY 1").fetchall()}
    log["seconds"] = round(time.time() - t0, 1)
    (TABLES / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
