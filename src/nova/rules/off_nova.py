"""Re-implementation of the Open Food Facts NOVA assignment.

Mirrors compute_nova_group() in openfoodfacts-server lib/ProductOpener/Food.pm.
Markers come from two places, both read from OFF's own source files:
  * the hand-written table $options{nova_groups_tags} in Config_off.pm;
  * "nova:en" properties in the categories, ingredients, additives and
    ingredients_processing taxonomies.

Group logic: start at 1 and walk the marker lists for groups 2, 3 and 4 in order,
raising the group whenever a marker's group is >= the current one, except that a
product already at 2 is never raised to 3. That collapses to
    4 if any group-4 marker, else 2 if any group-2 marker, else 3 if any group-3 marker, else 1.

OFF also withholds a label in some cases (no ingredients, too many unknown
ingredients, no category). assign() reports those as group None with a reason.
"""
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from nova.config import DATA

SRC = DATA / "off_src"
MARKERS_JSON = Path(__file__).with_name("off_markers.json")
TAXONOMIES = {
    "categories": "categories.txt",
    "ingredients": "ingredients.txt",
    "additives": "additives.txt",
    "ingredients_processing": "ingredients_processing.txt",
}
UNKNOWN_SHARE_TAGS = {f"en:ingredients-{p}-percent-unknown" for p in (50, 60, 70, 80, 90, 100)}


def tag_id(lang, name):
    s = unicodedata.normalize("NFKD", name.strip().lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w]+", "-", s, flags=re.UNICODE).strip("-")
    return f"{lang}:{re.sub(r'-+', '-', s)}"


def parse_taxonomy(path):
    """Return {canonical_id: nova_group} for every entry carrying a nova:en property."""
    out = {}
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8")):
        canonical, nova = None, None
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "<", "synonyms:", "stopwords:")):
                continue
            m = re.match(r"^nova:en:\s*(\d)", line)
            if m:
                nova = int(m.group(1))
                continue
            m = re.match(r"^([a-z]{2,3}|xx):\s*([^,]+)", line)
            if m and canonical is None and ":" not in m.group(2)[:3]:
                lang = "en" if m.group(1) == "xx" else m.group(1)
                canonical = tag_id(lang, m.group(2))
        if canonical and nova:
            out[canonical] = nova
    return out


def parse_config_markers(path):
    text = Path(path).read_text(encoding="utf-8")
    start = text.index("$options{nova_groups_tags} = {")
    block = text[start:text.index("};", start)]
    out = {}
    for tagtype, tagid, group in re.findall(r'^\s*"(\w+)/(en:[^"]+)"\s*=>\s*(\d)', block, re.M):
        out[f"{tagtype}/{tagid}"] = int(group)  # Perl hash: a repeated key keeps its last value
    return out


def build_markers(src=SRC, out=MARKERS_JSON):
    markers = {
        "config": parse_config_markers(src / "Config_off.pm"),
        "taxonomy": {t: parse_taxonomy(src / f) for t, f in TAXONOMIES.items()},
    }
    out.write_text(json.dumps(markers, indent=1, sort_keys=True))
    return markers


def load_markers():
    if not MARKERS_JSON.exists():
        return build_markers()
    return json.loads(MARKERS_JSON.read_text())


@dataclass
class Verdict:
    group: int | None
    markers: dict = field(default_factory=dict)  # group -> [(tagtype, tagid)]
    reason: str = ""


def _num(x):
    return 0 if x is None or x != x else x


def _seq(x):
    if x is None or isinstance(x, float):
        return ()
    return [x] if isinstance(x, str) else x


def _as_set(x):
    return set(_seq(x))


class OffNova:
    def __init__(self, markers=None):
        m = markers or load_markers()
        self.config = sorted(m["config"].items(), key=lambda kv: (kv[1], kv[0]))
        self.tax = m["taxonomy"]

    def matches(self, product):
        tags = {t: _as_set(product.get(f"{t}_tags")) for t in ("categories", "ingredients", "additives")}
        found = {2: [], 3: [], 4: []}
        for key, g in self.config:
            tagtype, tagid = key.split("/", 1)
            if tagid in tags.get(tagtype, ()):
                found[g].append((tagtype, tagid))
        for tagtype in ("categories", "ingredients", "additives"):
            props = self.tax[tagtype]
            for tagid in tags[tagtype]:
                if tagid in props:
                    found[props[tagid]].append((tagtype, tagid))
        proc = self.tax["ingredients_processing"]
        for p in _seq(product.get("ingredients_processing")):
            for one in str(p).split(","):
                if one in proc:
                    found[proc[one]].append(("ingredients_processing", one))
        return found

    def assign(self, product, gate=True):
        cats = _as_set(product.get("categories_tags"))
        if "en:non-food-products" in cats:
            return Verdict(None, reason="non_food")
        found = self.matches(product)
        group, used = 1, {}
        for g in (2, 3, 4):
            for m in found[g]:
                if g >= group and not (g == 3 and group == 2):
                    group = g
                    used.setdefault(g, [])
                    if m not in used[g]:
                        used[g].append(m)
        if not gate:
            return Verdict(group, used)

        text = product.get("ingredients_text")
        if not isinstance(text, str) or not text.strip():
            if "en:waters" in cats and not cats & {"en:flavored-waters", "en:flavoured-waters"}:
                return Verdict(1, used, "water_without_ingredients")
            if group != 2:
                return Verdict(None, used, "missing_ingredients")
        elif group != 4:
            quality = _as_set(product.get("data_quality_warnings_tags")) | _as_set(product.get("data_quality_info_tags"))
            n = _num(product.get("ingredients_n"))
            unknown = _num(product.get("unknown_ingredients_n"))
            if quality & UNKNOWN_SHARE_TAGS or unknown > n / 2:
                return Verdict(None, used, "too_many_unknown_ingredients")
            if not cats:
                return Verdict(None, used, "missing_category")
        return Verdict(group, used)


if __name__ == "__main__":
    m = build_markers()
    print("config markers:", len(m["config"]))
    for t, d in m["taxonomy"].items():
        print(f"{t}: {len(d)}", dict(sorted(d.items())[:4]))
