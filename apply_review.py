# -*- coding: utf-8 -*-
"""
一键应用人工审阅结果（支持从 CSV 表格或 HTML 审阅器导出的 JSON 合并生效）：
用法：
    python apply_review.py                          # 自动扫描 review/*.csv 与 Downloads/工程目录的 overrides JSON
    python apply_review.py path\to\edited.csv       # 指定审阅后的 CSV
    python apply_review.py path\to\elite_overrides.json --cat path\to\manual_overrides_new.json
"""

import csv
import json
import os
import subprocess
import sys

from common import OUTPUT_ROOT_DEFAULT
from taxonomy import CAT_IDS

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
ELITE_OV_PATH = os.path.join(KIT_DIR, "elite_overrides.json")
CAT_OV_PATH = os.path.join(KIT_DIR, "manual_overrides.json")
VALID_TIERS = {"S", "A", "B", "C"}
VALID_CATS = set(CAT_IDS)


def load_json(p: str) -> dict:
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json(p: str, data: dict) -> None:
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ingest_csv(csv_path: str, elite_ov: dict, cat_ov: dict) -> tuple:
    et = ec = 0
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pt = (row.get("primary_title") or "").strip()
            if not pt:
                continue
            nt = (row.get("人工_改档位(S/A/B/C)") or "").strip().upper()
            nc = (row.get("人工_改主分类(id)") or "").strip()
            note = (row.get("人工_备注") or "").strip() or "人工CSV审阅"
            if nt in VALID_TIERS and nt != (row.get("quality_tier") or "").strip().upper():
                elite_ov[pt] = {"tier": nt, "subtype": f"{nt}_人工审阅", "reason": note}
                et += 1
            if nc in VALID_CATS and nc != (row.get("category_id") or "").strip():
                prev = cat_ov.get(pt, {})
                prev["category"] = nc
                cat_ov[pt] = prev
                ec += 1
    return et, ec


def main() -> None:
    elite_ov = load_json(ELITE_OV_PATH)
    cat_ov = load_json(CAT_OV_PATH)
    added_t = added_c = 0

    args = sys.argv[1:]
    if not args:
        rev_dir = os.path.join(OUTPUT_ROOT_DEFAULT, "review")
        if os.path.isdir(rev_dir):
            for fn in sorted(os.listdir(rev_dir)):
                fp = os.path.join(rev_dir, fn)
                if fn.lower().endswith(".csv"):
                    dt, dc = ingest_csv(fp, elite_ov, cat_ov)
                    added_t += dt
                    added_c += dc
                elif fn == "elite_overrides.json":
                    d = load_json(fp)
                    elite_ov.update(d)
                    added_t += len(d)
                elif fn == "manual_overrides_new.json":
                    d = load_json(fp)
                    for k, v in d.items():
                        prev = cat_ov.get(k, {})
                        prev.update(v)
                        cat_ov[k] = prev
                    added_c += len(d)
    else:
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--cat" and i + 1 < len(args):
                d = load_json(args[i + 1])
                for k, v in d.items():
                    prev = cat_ov.get(k, {})
                    prev.update(v)
                    cat_ov[k] = prev
                added_c += len(d)
                i += 2
            elif a.lower().endswith(".csv"):
                dt, dc = ingest_csv(a, elite_ov, cat_ov)
                added_t += dt
                added_c += dc
                i += 1
            elif a.lower().endswith(".json"):
                d = load_json(a)
                elite_ov.update(d)
                added_t += len(d)
                i += 1
            else:
                i += 1

    print(f"[审阅应用] 本次读入 档位覆写={added_t} 条 (累计 {len(elite_ov)}), 分类覆写={added_c} 条 (累计 {len(cat_ov)})")
    if added_t == 0 and added_c == 0:
        print("未检测到新的修改项，未改动现有数据。")
        return

    save_json(ELITE_OV_PATH, elite_ov)
    save_json(CAT_OV_PATH, cat_ov)

    py = sys.executable
    if added_c > 0:
        print("[1/4] 检测到主分类改动，重跑 classify_novels.py 与增量目录移动...")
        subprocess.check_call([py, os.path.join(KIT_DIR, "classify_novels.py")])
        subprocess.check_call([py, os.path.join(KIT_DIR, "extract_classified.py"), "--reorganize"])
        subprocess.check_call([py, os.path.join(KIT_DIR, "generate_report.py")])
        subprocess.check_call([py, os.path.join(KIT_DIR, "match_bangumi.py")])
        subprocess.check_call([py, os.path.join(KIT_DIR, "score_and_split.py")])

    print("[刷新] 重跑 split_by_bangumi.py --build-dirs 与 compare_corpora.py...")
    subprocess.check_call([py, os.path.join(KIT_DIR, "split_by_bangumi.py"), "--build-dirs"])
    subprocess.check_call([py, os.path.join(KIT_DIR, "compare_corpora.py")])
    subprocess.check_call([py, os.path.join(KIT_DIR, "export_review_pack.py")])
    print("全部审阅修改已同步生效！")


if __name__ == "__main__":
    main()
