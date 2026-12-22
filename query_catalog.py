# -*- coding: utf-8 -*-
"""
轻小说索引库检索 CLI（后续词义分析与 MCP 服务可直接复用此查询逻辑）。
示例：
    python query_catalog.py --stats
    python query_catalog.py --category romcom --tag "傲娇/毒舌" --pov 第一人称 --min-dlg 0.45 --limit 20
    python query_catalog.py --tag "恶役千金/退婚" --limit 15
    python query_catalog.py --search "地下城"
    python query_catalog.py --work "[SAMPLE_WORK_B]"
"""

import argparse
import json
import os
import sqlite3
import sys
from typing import List, Optional

DEFAULT_DB = r"./data\metadata\catalog.db"


def query_works(
    db_path: str = DEFAULT_DB,
    category: Optional[str] = None,
    subset: Optional[str] = None,
    tier: Optional[str] = None,
    subtype: Optional[str] = None,
    min_bgm: Optional[float] = None,
    min_votes: Optional[int] = None,
    author: Optional[str] = None,
    tag: Optional[str] = None,
    tags_all: Optional[List[str]] = None,
    pov: Optional[str] = None,
    demo: Optional[str] = None,
    min_dlg: Optional[float] = None,
    max_dlg: Optional[float] = None,
    min_chars: Optional[int] = None,
    search: Optional[str] = None,
    sort_by: str = "chars",
    limit: int = 20,
) -> List[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    where = []
    params: list = []

    if category:
        where.append("(w.category_id = ? OR w.category_name LIKE ? OR w.category_folder LIKE ?)")
        params.extend([category, f"%{category}%", f"%{category}%"])
    if subset == "elite":
        where.append("w.is_elite = 1")
    elif subset == "rest":
        where.append("w.is_elite = 0")
    if tier:
        where.append("w.quality_tier = ?")
        params.append(tier.upper())
    if subtype:
        where.append("w.elite_subtype LIKE ?")
        params.append(f"%{subtype}%")
    if min_bgm is not None:
        where.append("w.bgm_score >= ?")
        params.append(min_bgm)
    if min_votes is not None:
        where.append("w.bgm_votes >= ?")
        params.append(min_votes)
    if author:
        where.append("w.bgm_author LIKE ?")
        params.append(f"%{author}%")
    if pov:
        where.append("w.pov = ?")
        params.append(pov)
    if demo:
        where.append("w.demographic = ?")
        params.append(demo)
    if min_dlg is not None:
        where.append("w.dialogue_ratio >= ?")
        params.append(min_dlg)
    if max_dlg is not None:
        where.append("w.dialogue_ratio <= ?")
        params.append(max_dlg)
    if min_chars is not None:
        where.append("w.est_total_chars >= ?")
        params.append(min_chars)
    if tag:
        where.append("EXISTS (SELECT 1 FROM work_tags wt WHERE wt.work_id = w.work_id AND wt.tag LIKE ?)")
        params.append(f"%{tag}%")
    if tags_all:
        for tg in tags_all:
            where.append("EXISTS (SELECT 1 FROM work_tags wt WHERE wt.work_id = w.work_id AND wt.tag = ?)")
            params.append(tg)
    if search:
        where.append("(w.primary_title LIKE ? OR w.aliases_json LIKE ? OR w.tags_text LIKE ? OR w.opening_excerpt LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like, like, like])

    order_map = {
        "chars": "w.est_total_chars DESC",
        "bgm": "w.bgm_bayes DESC, w.bgm_votes DESC",
        "votes": "w.bgm_votes DESC",
        "rank": "CASE WHEN w.bgm_rank > 0 THEN w.bgm_rank ELSE 999999 END ASC",
        "quality": "w.quality_score DESC",
        "craft": "w.craft_score DESC",
        "conf": "w.confidence DESC",
        "dlg": "w.dialogue_ratio DESC",
        "vols": "w.txt_count DESC",
        "sent": "w.avg_sentence_len ASC",
    }
    order_sql = order_map.get(sort_by, "w.est_total_chars DESC")
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    sql = f"""
        SELECT w.work_id, w.primary_title, w.category_id, w.category_name, w.secondary_category_name,
               w.quality_tier, w.elite_subtype, w.is_elite, w.quality_score, w.craft_score,
               w.bgm_id, w.bgm_score, w.bgm_bayes, w.bgm_votes, w.bgm_rank, w.bgm_drop_rate, w.bgm_author,
               w.confidence, w.demographic, w.pov, w.dialogue_ratio, w.avg_sentence_len,
               w.txt_count, w.est_total_chars, w.length_tier, w.name_style, w.tags_text,
               w.classified_rel_dir
        FROM works w
        {where_sql}
        ORDER BY {order_sql}
        LIMIT ?
    """
    params.append(limit)
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    conn.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="轻小说多维索引库查询工具")
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--stats", action="store_true", help="输出 12 个主分类统计")
    parser.add_argument("--category", help="按主分类 ID 或名称筛选")
    parser.add_argument("--subset", choices=["elite", "rest", "all"], help="按三套对照子集筛选 (elite/rest/all)")
    parser.add_argument("--tier", choices=["S", "A", "B", "C"], help="按质量档位筛选 (S/A/B/C)")
    parser.add_argument("--subtype", help="按五通道子类型筛选，如 S_殿堂 / A1 / A2_争议高赞 / A3_名家 / A4_文笔")
    parser.add_argument("--min-bgm", type=float, help="最低 Bangumi 评分")
    parser.add_argument("--min-votes", type=int, help="最低 Bangumi 投票人数")
    parser.add_argument("--author", help="按 Bangumi 作者模糊筛选")
    parser.add_argument("--tag", help="按副标签关键字筛选")
    parser.add_argument("--pov", choices=["第一人称", "第三人称", "混合视角"], help="按叙事视角筛选")
    parser.add_argument("--demo", choices=["男性向", "女性向", "全年龄/中性"], help="按受众倾向筛选")
    parser.add_argument("--min-dlg", type=float, help="最低对话占比 (0~1)")
    parser.add_argument("--max-dlg", type=float, help="最高对话占比 (0~1)")
    parser.add_argument("--min-chars", type=int, help="最低估算字数")
    parser.add_argument("--search", help="书名/别名/标签/开头模糊搜索")
    parser.add_argument("--work", help="查看单部作品完整分类证据")
    parser.add_argument("--sort", default="bgm", choices=["bgm", "votes", "rank", "chars", "quality", "craft", "conf", "dlg", "vols", "sent"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        print(f"索引库不存在: {args.db}", file=sys.stderr)
        sys.exit(1)

    if args.stats:
        conn = sqlite3.connect(args.db)
        conn.row_factory = sqlite3.Row
        cats = conn.execute("SELECT * FROM categories ORDER BY folder").fetchall()
        print(f"{'分类文件夹':<26} {'作品':>6} {'文件':>6} {'亿字':>6} {'对话率':>6} {'第一人称':>7} {'均句长':>6}")
        for c in cats:
            print(
                f"{c['folder']:<24} {c['work_count']:>6} {c['txt_file_count']:>6} "
                f"{c['total_est_chars']/1e8:>6.2f} {c['avg_dialogue_ratio']*100:>5.1f}% "
                f"{c['first_person_ratio']*100:>6.1f}% {c['avg_sentence_len']:>6.1f}"
            )
        conn.close()
        return

    if args.work:
        conn = sqlite3.connect(args.db)
        conn.row_factory = sqlite3.Row
        r = conn.execute(
            "SELECT * FROM works WHERE primary_title LIKE ? OR raw_title LIKE ? ORDER BY est_total_chars DESC LIMIT 1",
            (f"%{args.work}%", f"%{args.work}%"),
        ).fetchone()
        conn.close()
        if not r:
            print("未找到匹配作品。")
            return
        d = dict(r)
        d["aliases"] = json.loads(d.pop("aliases_json"))
        d["evidence"] = json.loads(d.pop("evidence_json"))
        d.pop("volume_names_json", None)
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return

    res = query_works(
        db_path=args.db,
        category=args.category,
        subset=args.subset,
        tier=args.tier,
        subtype=args.subtype,
        min_bgm=args.min_bgm,
        min_votes=args.min_votes,
        author=args.author,
        tag=args.tag,
        pov=args.pov,
        demo=args.demo,
        min_dlg=args.min_dlg,
        max_dlg=args.max_dlg,
        min_chars=args.min_chars,
        search=args.search,
        sort_by=args.sort,
        limit=args.limit,
    )
    if args.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    print(f"匹配返回 {len(res)} 部：")
    for i, r in enumerate(res, 1):
        bgm_str = f"BGM {r['bgm_score']:.1f}({r['bgm_votes']}票,#{r['bgm_rank'] or '-'})" if r["bgm_votes"] else "BGM未评"
        auth = f" | 作者:{r['bgm_author']}" if r["bgm_author"] else ""
        st_lbl = r["elite_subtype"] or r["quality_tier"]
        print(
            f"{i:>2}. [{st_lbl}|{bgm_str}] [{r['category_name']}] {r['primary_title']}{auth} | "
            f"{r['est_total_chars']/1e4:.1f}万字 {r['pov']} 对话{r['dialogue_ratio']*100:.0f}%"
        )


if __name__ == "__main__":
    main()
