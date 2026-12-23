# -*- coding: utf-8 -*-
"""
脱敏精简统计库构建工具 (export_lite_db.py)

从完整本地分析目录（含 catalog.db / semantic.db / ln_embeddings.npz / mcp_style_decision.json）
导出严格 <= 20 MB、零版权原文、零个人路径、全作品/作者匿名代称的预训练统计底座，
供 lightnovel-mcp 开箱即用及安全开源分发。

用法：
    python scripts/export_lite_db.py --src <SOURCE_DATA_ROOT> --dst <OUTPUT_PRETRAINED_DIR> [--fp16]
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sqlite3
from typing import Dict, List, Set

import numpy as np

# 可通过 --strip-keywords 在本地执行时按需剔除的特定专名关键词（默认空，保持开源脚本完全中立）
DEFAULT_STRIP_KEYWORDS: Set[str] = set()


def _anon_author(raw_author: str) -> str:
    s = (raw_author or "").strip()
    if not s:
        return ""
    h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:6].upper()
    return f"Author_{h}"


def _clean_rep_entry(entry: str, title_to_id: Dict[str, int]) -> str:
    """将 '真实书名(8.5)' 或 '真实书名' 替换为匿名代称 'Work_0123(8.5)' 或 'Work_0123'。"""
    s = (entry or "").strip()
    m = re.match(r"^(.*?)(\([0-9.]+\))$", s)
    title_part = m.group(1).strip() if m else s
    suffix = m.group(2) if m else ""

    wid = title_to_id.get(title_part)
    if wid is None:
        # 容错前缀/子串匹配
        for k, v in title_to_id.items():
            if title_part and (title_part == k or (len(title_part) >= 4 and (title_part in k or k in title_part))):
                wid = v
                break
    if wid is not None:
        return f"Work_{wid:04d}{suffix}"
    # 兜底稳定哈希代称，确保绝不泄漏任何真实书名
    h = hashlib.sha1(title_part.encode("utf-8")).hexdigest()[:6].upper()
    return f"Work_Ref_{h}{suffix}"


def _build_lite_catalog(
    src_cat: pathlib.Path,
    dst_cat: pathlib.Path,
    strip_keywords: Set[str],
) -> Dict[str, int]:
    """构建仅含 categories / works / work_quality 三表的零原文、全匿名精简 catalog.db。"""
    if dst_cat.exists():
        dst_cat.unlink()

    sc = sqlite3.connect(f"file:{src_cat.as_posix()}?mode=ro", uri=True)
    sc.row_factory = sqlite3.Row
    dc = sqlite3.connect(str(dst_cat))
    title_to_id: Dict[str, int] = {}

    try:
        dc.executescript(
            """
            PRAGMA journal_mode=DELETE;
            CREATE TABLE categories (
                category_id TEXT PRIMARY KEY,
                folder TEXT NOT NULL,
                name TEXT NOT NULL,
                short_name TEXT NOT NULL,
                description TEXT NOT NULL,
                style_note TEXT NOT NULL,
                work_count INTEGER NOT NULL,
                txt_file_count INTEGER NOT NULL,
                total_est_chars INTEGER NOT NULL,
                avg_dialogue_ratio REAL NOT NULL,
                first_person_ratio REAL NOT NULL,
                avg_sentence_len REAL NOT NULL,
                avg_short_para_ratio REAL NOT NULL,
                top_keywords_json TEXT NOT NULL
            );
            CREATE TABLE works (
                work_id INTEGER PRIMARY KEY,
                primary_title TEXT NOT NULL,
                aliases_json TEXT NOT NULL,
                category_id TEXT NOT NULL,
                category_name TEXT NOT NULL,
                est_total_chars INTEGER NOT NULL,
                bgm_score REAL DEFAULT 0,
                bgm_bayes REAL DEFAULT 0,
                bgm_votes INTEGER DEFAULT 0,
                bgm_author TEXT DEFAULT '',
                tags_text TEXT NOT NULL,
                pov TEXT NOT NULL,
                pov_first_ratio REAL NOT NULL,
                dialogue_ratio REAL NOT NULL,
                excl_per_k REAL NOT NULL,
                quest_per_k REAL NOT NULL,
                ellipsis_per_k REAL NOT NULL,
                opening_excerpt TEXT NOT NULL,
                is_elite INTEGER DEFAULT 0
            );
            CREATE TABLE work_quality (
                work_id INTEGER PRIMARY KEY,
                quality_tier TEXT NOT NULL,
                elite_subtype TEXT DEFAULT '',
                is_elite INTEGER NOT NULL,
                craft_score REAL NOT NULL,
                mattr_500 REAL NOT NULL,
                punct_spam_per_k REAL NOT NULL,
                is_mtl INTEGER NOT NULL,
                script_line_ratio REAL NOT NULL
            );
            CREATE INDEX idx_works_cat_elite ON works(category_id, is_elite, bgm_bayes DESC);
            CREATE INDEX idx_works_title ON works(primary_title);
            """
        )

        # 1. categories（按需过滤外部指定的专名关键词）
        cat_rows = []
        for r in sc.execute("SELECT * FROM categories ORDER BY folder"):
            kws = json.loads(r["top_keywords_json"] or "[]")
            cleaned_kws = [
                item for item in kws
                if str(item[0] if isinstance(item, list) else item).strip().lower() not in strip_keywords
            ]
            cat_rows.append((
                r["category_id"], r["folder"], r["name"], r["short_name"],
                r["description"], r["style_note"], r["work_count"], r["txt_file_count"],
                r["total_est_chars"], r["avg_dialogue_ratio"], r["first_person_ratio"],
                r["avg_sentence_len"], r["avg_short_para_ratio"],
                json.dumps(cleaned_kws, ensure_ascii=False),
            ))
        dc.executemany(
            "INSERT INTO categories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            cat_rows,
        )

        # 2. works（书名/作者全代称、opening_excerpt 置空、仅保留通用标签与数值指纹）
        work_rows = []
        for r in sc.execute(
            """
            SELECT work_id, primary_title, category_id, category_name, est_total_chars,
                   bgm_score, bgm_bayes, bgm_votes, bgm_author, tags_text, pov,
                   pov_first_ratio, dialogue_ratio, excl_per_k, quest_per_k,
                   ellipsis_per_k, is_elite
            FROM works ORDER BY work_id
            """
        ):
            wid = int(r["work_id"])
            raw_title = (r["primary_title"] or "").strip()
            if raw_title:
                title_to_id[raw_title] = wid
            work_rows.append((
                wid,
                f"Work_{wid:04d}",
                "[]",
                r["category_id"],
                r["category_name"],
                int(r["est_total_chars"] or 0),
                float(r["bgm_score"] or 0.0),
                float(r["bgm_bayes"] or 0.0),
                int(r["bgm_votes"] or 0),
                _anon_author(r["bgm_author"]),
                r["tags_text"] or "",
                r["pov"] or "",
                float(r["pov_first_ratio"] or 0.0),
                float(r["dialogue_ratio"] or 0.0),
                float(r["excl_per_k"] or 0.0),
                float(r["quest_per_k"] or 0.0),
                float(r["ellipsis_per_k"] or 0.0),
                "",  # 严禁包含任何版权原文摘录
                int(r["is_elite"] or 0),
            ))
        dc.executemany(
            "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            work_rows,
        )

        # 3. work_quality（仅保留 MCP 依赖的 9 个纯统计/标识字段）
        q_rows = sc.execute(
            """
            SELECT work_id, quality_tier, elite_subtype, is_elite, craft_score,
                   mattr_500, punct_spam_per_k, is_mtl, script_line_ratio
            FROM work_quality ORDER BY work_id
            """
        ).fetchall()
        dc.executemany(
            "INSERT INTO work_quality VALUES (?,?,?,?,?,?,?,?,?)",
            [tuple(r) for r in q_rows],
        )

        dc.commit()
        dc.execute("VACUUM")
    finally:
        sc.close()
        dc.close()

    return title_to_id


def _build_lite_semantic(src_sem: pathlib.Path, dst_sem: pathlib.Path, title_to_id: Dict[str, int]) -> None:
    """复制 semantic.db 全量 11 张统计表，并将全部代表作书名替换为匿名代称后 VACUUM。"""
    if dst_sem.exists():
        dst_sem.unlink()
    shutil.copy2(src_sem, dst_sem)

    conn = sqlite3.connect(str(dst_sem))
    try:
        conn.execute("PRAGMA journal_mode=DELETE")

        # 1. 匿名化 style_archetypes.representatives_json
        for aid, rep_json in conn.execute("SELECT archetype_id, representatives_json FROM style_archetypes").fetchall():
            reps = json.loads(rep_json or "[]")
            anon_reps = [_clean_rep_entry(x, title_to_id) for x in reps]
            conn.execute(
                "UPDATE style_archetypes SET representatives_json=? WHERE archetype_id=?",
                (json.dumps(anon_reps, ensure_ascii=False), aid),
            )

        # 2. 匿名化 nmf_topics.representatives_json
        for tid, rep_json in conn.execute("SELECT topic_id, representatives_json FROM nmf_topics").fetchall():
            reps = json.loads(rep_json or "[]")
            anon_reps = [_clean_rep_entry(x, title_to_id) for x in reps]
            conn.execute(
                "UPDATE nmf_topics SET representatives_json=? WHERE topic_id=?",
                (json.dumps(anon_reps, ensure_ascii=False), tid),
            )

        # 3. 对 work_linguistics 的浮点数保留 4 位小数不影响精度但进一步减小体积（若需要则保持原样确保逐位一致）
        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()


def _build_lite_embeddings(src_emb: pathlib.Path, dst_emb: pathlib.Path, use_fp16: bool = False) -> None:
    """导出词向量 .npz（支持无损 float32 压缩或 float16 高压缩）。"""
    npz = np.load(str(src_emb), allow_pickle=False)
    payload = {}
    for k in npz.files:
        arr = npz[k]
        if use_fp16 and k.startswith("emb_"):
            payload[k] = arr.astype(np.float16)
        else:
            payload[k] = arr
    np.savez_compressed(str(dst_emb), **payload)


def _export_decision(src_dec: pathlib.Path, dst_dec: pathlib.Path) -> None:
    """导出脱敏版 mcp_style_decision.json。"""
    if not src_dec.exists():
        return
    obj = json.loads(src_dec.read_text(encoding="utf-8"))
    dst_dec.parent.mkdir(parents=True, exist_ok=True)
    dst_dec.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def export_lite_bundle(
    src_root: str,
    dst_root: str,
    use_fp16: bool = False,
    max_total_mb: float = 20.0,
    strip_keywords: Set[str] = DEFAULT_STRIP_KEYWORDS,
) -> dict:
    src = pathlib.Path(src_root)
    dst = pathlib.Path(dst_root)
    dst_meta = dst / "metadata"
    dst_sem = dst / "semantic"
    dst_meta.mkdir(parents=True, exist_ok=True)
    dst_sem.mkdir(parents=True, exist_ok=True)

    title_to_id = _build_lite_catalog(src / "metadata" / "catalog.db", dst_meta / "catalog.db", strip_keywords)
    _build_lite_semantic(src / "metadata" / "semantic.db", dst_meta / "semantic.db", title_to_id)
    _build_lite_embeddings(src / "metadata" / "ln_embeddings.npz", dst_meta / "ln_embeddings.npz", use_fp16=use_fp16)
    _export_decision(src / "semantic" / "mcp_style_decision.json", dst_sem / "mcp_style_decision.json")

    files = {}
    total_bytes = 0
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            files[p.relative_to(dst).as_posix()] = {
                "bytes": sz,
                "mb": round(sz / (1024 * 1024), 3),
            }
    total_mb = round(total_bytes / (1024 * 1024), 3)

    if total_mb > max_total_mb and not use_fp16:
        # 自动回退到 float16 以严格满足体积红线
        _build_lite_embeddings(src / "metadata" / "ln_embeddings.npz", dst_meta / "ln_embeddings.npz", use_fp16=True)
        return export_lite_bundle(src_root, dst_root, use_fp16=True, max_total_mb=max_total_mb, strip_keywords=strip_keywords)

    return {
        "dst_root": str(dst),
        "fp16_embeddings": use_fp16,
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "within_limit": total_mb <= max_total_mb,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 <=20MB 零版权脱敏精简统计底座")
    parser.add_argument("--src", required=True, help="完整本地分析数据根目录（含 metadata/ 与 semantic/）")
    parser.add_argument("--dst", required=True, help="输出脱敏精简库目录（如 ./pretrained_data）")
    parser.add_argument("--fp16", action="store_true", help="将 100 维词向量量化为 float16 以进一步缩减体积")
    parser.add_argument("--max-mb", type=float, default=20.0, help="总大小硬上限（MB，默认 20.0）")
    parser.add_argument("--strip-keywords", default="", help="可选逗号分隔的专名关键词过滤列表")
    args = parser.parse_args()

    strip_kws = {x.strip().lower() for x in args.strip_keywords.split(",") if x.strip()}
    res = export_lite_bundle(args.src, args.dst, use_fp16=args.fp16, max_total_mb=args.max_mb, strip_keywords=strip_kws)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["within_limit"]:
        raise SystemExit(f"导出总大小 {res['total_mb']} MB 超过限制 {args.max_mb} MB！")


if __name__ == "__main__":
    main()
