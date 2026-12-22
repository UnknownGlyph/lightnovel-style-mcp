# -*- coding: utf-8 -*-
"""
步骤 3：按 catalog.db 的主分类结果，将 [CORPUS_ARCHIVE].zip 无损解压归档至：
    ./data\classified\<分类文件夹>\<作品文件夹>\<分卷文件>
特性：
- 保留原始 [CORPUS_ARCHIVE].zip 不做任何修改
- 正确还原 3 处 GBK 0x5c 路径编码缺陷
- 自动处理 Windows 非法字符、超长路径 (\\?\) 与同名冲突
- 支持 --reorganize 模式：若已解压且修改了分类，直接增量移动文件夹而无需重解压
- 为每个主分类生成 _本类作品清单.csv 与 _本类索引.md，并回写 catalog.db / catalog.csv
"""

import collections
import csv
import json
import os
import shutil
import sqlite3
import sys
import time
import zipfile
from typing import Dict, List, Tuple

from common import (
    OUTPUT_ROOT_DEFAULT,
    ZIP_DEFAULT_PATH,
    decode_zip_name,
    sanitize_windows_name,
)


def win_long_path(path: str) -> str:
    """Windows 下对超长路径自动添加 \\\\?\\ 前缀。"""
    abspath = os.path.abspath(path)
    if os.name == "nt" and not abspath.startswith("\\\\?\\") and len(abspath) >= 240:
        return "\\\\?\\" + abspath
    return abspath


def safe_rel_parts(rel_path: str) -> List[str]:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p not in (".", "..")]
    out = []
    for i, p in enumerate(parts):
        if i == len(parts) - 1:
            stem, ext = os.path.splitext(p)
            clean_stem = sanitize_windows_name(stem, max_len=95)
            out.append(clean_stem + ext)
        else:
            out.append(sanitize_windows_name(p, max_len=60))
    return out or ["unnamed.txt"]


def write_category_indexes(conn: sqlite3.Connection, classified_root: str) -> None:
    """为每个主分类目录生成 _本类作品清单.csv 与 _本类索引.md。"""
    conn.row_factory = sqlite3.Row
    cats = conn.execute("SELECT * FROM categories ORDER BY folder").fetchall()
    for c in cats:
        cdir = os.path.join(classified_root, c["folder"])
        os.makedirs(cdir, exist_ok=True)
        works = conn.execute(
            """
            SELECT work_id, primary_title, secondary_category_name, confidence,
                   decision_source, demographic, pov, dialogue_ratio, avg_sentence_len,
                   txt_count, est_total_chars, length_tier, name_style, tags_text,
                   source_group, classified_rel_dir
            FROM works
            WHERE category_id = ?
            ORDER BY est_total_chars DESC, work_id ASC
            """,
            (c["category_id"],),
        ).fetchall()

        # CSV 清单
        csv_p = os.path.join(cdir, "_本类作品清单.csv")
        cols = [
            "work_id", "primary_title", "txt_count", "est_total_chars", "length_tier",
            "secondary_category_name", "confidence", "demographic", "pov",
            "dialogue_ratio", "avg_sentence_len", "name_style", "tags_text",
            "source_group", "classified_rel_dir",
        ]
        with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for wk in works:
                w.writerow([wk[col] for col in cols])

        # Markdown 索引
        kws = [k for k, _ in json.loads(c["top_keywords_json"])[:20]]
        md_p = os.path.join(cdir, "_本类索引.md")
        lines = [
            f"# {c['folder']}",
            "",
            f"- **分类说明**：{c['description']}",
            f"- **写作语言特征**：{c['style_note']}",
            f"- **作品总数**：{c['work_count']} 部（TXT 文件 {c['txt_file_count']} 个，估算总字数 {c['total_est_chars']/1e8:.3f} 亿字）",
            f"- **文体均值**：对话占比 {c['avg_dialogue_ratio']*100:.1f}% ｜ 第一人称占比 {c['first_person_ratio']*100:.1f}% ｜ 平均句长 {c['avg_sentence_len']:.1f} 字 ｜ 短段占比 {c['avg_short_para_ratio']*100:.1f}%",
            f"- **高区分度特征词**：{'、'.join(kws)}",
            "",
            "## 体量 Top 30 代表作品",
            "",
            "| 序号 | 作品名 | 卷/文件数 | 估算万字 | 次分类 | 视角 | 对话率 | 置信度 | 副标签 |",
            "|---:|---|---:|---:|---|---|---:|---:|---|",
        ]
        for idx, wk in enumerate(works[:30], 1):
            tags_short = " / ".join(wk["tags_text"].split(" | ")[:4]) if wk["tags_text"] else "-"
            lines.append(
                f"| {idx} | {wk['primary_title'].replace('|', '｜')} | {wk['txt_count']} | "
                f"{wk['est_total_chars']/1e4:.1f} | {wk['secondary_category_name']} | "
                f"{wk['pov']} | {wk['dialogue_ratio']*100:.0f}% | {wk['confidence']:.2f} | {tags_short} |"
            )
        lines.append("")
        lines.append(f"> 完整 {len(works)} 部作品请查看同目录 `_本类作品清单.csv` 或总库 `metadata/catalog.db`。")
        with open(md_p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def sync_catalog_csv(conn: sqlite3.Connection, meta_dir: str) -> None:
    """将更新后的 classified_rel_dir 回写到 catalog.csv。"""
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM works ORDER BY work_id").fetchall()
    csv_path = os.path.join(meta_dir, "catalog.csv")
    cols = [
        "work_id", "category_folder", "category_name", "secondary_category_name",
        "confidence", "decision_source", "needs_review", "primary_title", "aliases",
        "source_group", "txt_count", "non_txt_count", "est_total_chars", "length_tier",
        "demographic", "pov", "dialogue_ratio", "avg_sentence_len", "short_para_ratio",
        "excl_per_k", "name_style", "tags", "encoding", "classified_rel_dir", "raw_title",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({
                "work_id": r["work_id"],
                "category_folder": r["category_folder"],
                "category_name": r["category_name"],
                "secondary_category_name": r["secondary_category_name"],
                "confidence": r["confidence"],
                "decision_source": r["decision_source"],
                "needs_review": r["needs_review"],
                "primary_title": r["primary_title"],
                "aliases": " / ".join(json.loads(r["aliases_json"])),
                "source_group": r["source_group"],
                "txt_count": r["txt_count"],
                "non_txt_count": r["non_txt_count"],
                "est_total_chars": r["est_total_chars"],
                "length_tier": r["length_tier"],
                "demographic": r["demographic"],
                "pov": r["pov"],
                "dialogue_ratio": r["dialogue_ratio"],
                "avg_sentence_len": r["avg_sentence_len"],
                "short_para_ratio": r["short_para_ratio"],
                "excl_per_k": r["excl_per_k"],
                "name_style": r["name_style"],
                "tags": r["tags_text"],
                "encoding": r["encoding"],
                "classified_rel_dir": r["classified_rel_dir"],
                "raw_title": r["raw_title"],
            })


def main() -> None:
    reorg = "--reorganize" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    zip_path = args[0] if len(args) > 0 else ZIP_DEFAULT_PATH
    out_root = args[1] if len(args) > 1 else OUTPUT_ROOT_DEFAULT

    meta_dir = os.path.join(out_root, "metadata")
    catalog_db = os.path.join(meta_dir, "catalog.db")
    classified_root = os.path.join(out_root, "classified")

    t0 = time.time()
    conn = sqlite3.connect(catalog_db)
    conn.row_factory = sqlite3.Row

    works = conn.execute(
        "SELECT work_id, primary_title, raw_title, category_folder, source_group, classified_rel_dir FROM works ORDER BY work_id"
    ).fetchall()
    files = conn.execute(
        "SELECT file_id, work_id, zip_raw_filename, rel_path, file_size FROM work_files ORDER BY work_id, sort_order"
    ).fetchall()

    # 为每部作品分配唯一目标目录名（避免同一分类内重名覆盖）
    used_dirs: Dict[str, set] = collections.defaultdict(set)
    work_target_rel: Dict[int, str] = {}
    for w in works:
        folder = w["category_folder"]
        base_name = sanitize_windows_name(w["primary_title"], max_len=80)
        if w["source_group"] == "copyright_ongoing":
            cand = base_name
        else:
            cand = base_name
        low_cand = cand.lower()
        if low_cand in used_dirs[folder]:
            cand = f"{base_name}_id{w['work_id']}"
            low_cand = cand.lower()
        used_dirs[folder].add(low_cand)
        work_target_rel[w["work_id"]] = f"{folder}/{cand}"

    if reorg and os.path.exists(classified_root):
        # 增量移动模式：查找旧目录 manifest 映射
        manifest_path = os.path.join(meta_dir, "extract_manifest.json")
        if not os.path.exists(manifest_path):
            print("[错误] 找不到 extract_manifest.json，无法执行增量重组，请直接运行完整解压。")
            sys.exit(1)
        with open(manifest_path, "r", encoding="utf-8") as f:
            old_map = {int(k): v for k, v in json.load(f).items()}
        moved = 0
        for wid, new_rel in work_target_rel.items():
            old_rel = old_map.get(wid)
            if old_rel and old_rel != new_rel:
                src = win_long_path(os.path.join(classified_root, *old_rel.split("/")))
                dst = win_long_path(os.path.join(classified_root, *new_rel.split("/")))
                if os.path.exists(src):
                    os.makedirs(win_long_path(os.path.dirname(dst)), exist_ok=True)
                    shutil.move(src, dst)
                    moved += 1
        print(f"[重组] 已增量移动 {moved} 部作品。")
    else:
        os.makedirs(classified_root, exist_ok=True)
        # 预先建立所有分类目录
        for w in works:
            os.makedirs(os.path.join(classified_root, w["category_folder"]), exist_ok=True)

        # 建立 zip_raw_filename -> (file_id, work_id, dst_rel_path)
        file_map: Dict[str, Tuple[int, int, str]] = {}
        seen_dst_per_work: Dict[int, set] = collections.defaultdict(set)
        for fr in files:
            wid = fr["work_id"]
            wrel = work_target_rel[wid]
            rparts = safe_rel_parts(fr["rel_path"])
            dst_sub = "/".join(rparts)
            if dst_sub.lower() in seen_dst_per_work[wid]:
                stem, ext = os.path.splitext(rparts[-1])
                rparts[-1] = f"{stem}_{fr['file_id']}{ext}"
                dst_sub = "/".join(rparts)
            seen_dst_per_work[wid].add(dst_sub.lower())
            file_map[fr["zip_raw_filename"]] = (fr["file_id"], wid, f"{wrel}/{dst_sub}")

        print(f"[1/3] 开始从 {zip_path} 无损解压归档至 {classified_root} (共 {len(file_map)} 个作品文件)...")
        extracted_files = 0
        skipped_existing = 0
        extracted_bytes = 0
        errors = []
        wf_updates = []

        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            for info in infos:
                if info.is_dir():
                    continue
                if info.filename in file_map:
                    fid, wid, dst_rel = file_map[info.filename]
                    dst_abs = win_long_path(os.path.join(classified_root, *dst_rel.split("/")))
                    try:
                        # 若目标已存在且字节数完全一致，跳过（支持断点续传）
                        if os.path.exists(dst_abs) and os.path.getsize(dst_abs) == info.file_size:
                            skipped_existing += 1
                        else:
                            os.makedirs(win_long_path(os.path.dirname(dst_abs)), exist_ok=True)
                            with zf.open(info, "r") as src_f, open(dst_abs, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=262144)
                            extracted_files += 1
                        extracted_bytes += info.file_size
                        wf_updates.append((dst_rel, fid))
                    except Exception as e:
                        errors.append((dst_rel, str(e)))
                else:
                    # 辅助说明文件放入 _元信息与说明
                    decoded = decode_zip_name(info)
                    if decoded.startswith(("!!!说明/", "被版权内容/")):
                        sub_parts = safe_rel_parts(decoded.replace("!!!", ""))
                        aux_abs = win_long_path(os.path.join(classified_root, "_元信息与说明", *sub_parts))
                        os.makedirs(win_long_path(os.path.dirname(aux_abs)), exist_ok=True)
                        with zf.open(info, "r") as src_f, open(aux_abs, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f, length=65536)

                done_cnt = extracted_files + skipped_existing
                if done_cnt > 0 and done_cnt % 2500 == 0:
                    print(f"    进度: {done_cnt}/{len(file_map)} ({extracted_bytes/(1024**3):.2f} GB, {time.time()-t0:.1f}s)")

        print(f"    解压完成: 新写入 {extracted_files} 个，已存在跳过 {skipped_existing} 个，总计 {extracted_bytes/(1024**3):.3f} GB，失败 {len(errors)} 个")
        if errors:
            for e in errors[:20]:
                print("    [ERR]", e)

        conn.executemany("UPDATE work_files SET extracted_rel_path = ? WHERE file_id = ?", wf_updates)

    print("[2/3] 回写 catalog.db / catalog.csv 与 extract_manifest.json...")
    conn.executemany(
        "UPDATE works SET classified_rel_dir = ? WHERE work_id = ?",
        [(rel, wid) for wid, rel in work_target_rel.items()],
    )
    conn.commit()
    sync_catalog_csv(conn, meta_dir)
    # 同步回写 classified_rel_dir 到 catalog.jsonl
    jsonl_path = os.path.join(meta_dir, "catalog.jsonl")
    if os.path.exists(jsonl_path):
        tmp_path = jsonl_path + ".tmp"
        with open(jsonl_path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
            for line in fin:
                obj = json.loads(line)
                obj["classified_rel_dir"] = work_target_rel.get(obj["work_id"], "")
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(tmp_path, jsonl_path)

    with open(os.path.join(meta_dir, "extract_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in work_target_rel.items()}, f, ensure_ascii=False, indent=2)

    print("[3/3] 生成各主分类 _本类作品清单.csv 与 _本类索引.md...")
    write_category_indexes(conn, classified_root)
    conn.close()
    print(f"全部归档完成！总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
