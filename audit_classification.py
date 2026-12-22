# -*- coding: utf-8 -*-
"""
分类结果质量审计脚本：
输出：
1. 体量 Top 45 长篇作品分类核查
2. 规则 vs ML 强冲突样本 Top 40
3. 置信度最低样本 Top 35
4. 每个主分类随机抽样 8 部（共 96 部）盲检列表
5. 补充归档组 98 部未命中锚点的作品核查
"""

import json
import random
import sqlite3
import sys

DB_PATH = sys.argv[1] if len(sys.argv) > 1 else r"./data\metadata\catalog.db"


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    print("=== 1. 体量 Top 45 作品核查 (非锚点加 * 号) ===")
    top45 = conn.execute(
        """
        SELECT work_id, primary_title, category_id, secondary_category_id, confidence,
               decision_source, txt_count, est_total_chars, tags_text
        FROM works ORDER BY est_total_chars DESC LIMIT 45
        """
    ).fetchall()
    for r in top45:
        mark = " " if r["decision_source"] in ("anchor", "manual_override") else "*"
        print(
            f" {mark}[{r['category_id']:<18}] (sec:{r['secondary_category_id']:<18}) "
            f"c={r['confidence']:.2f} {r['txt_count']:>2}v {r['est_total_chars']/1e4:>6.0f}w | "
            f"{r['primary_title']} | {r['tags_text'][:40]}"
        )

    print("\n=== 2. 补充归档目录中未命中锚点的作品 ===")
    cp = conn.execute(
        """
        SELECT work_id, primary_title, raw_title, category_id, secondary_category_id, confidence, decision_source
        FROM works
        WHERE source_group != 'normal' AND decision_source NOT IN ('anchor', 'manual_override')
        ORDER BY est_total_chars DESC
        """
    ).fetchall()
    print(f"未命中锚点补充归档数: {len(cp)}")
    for r in cp:
        print(f"  [{r['category_id']:<18}] sec={r['secondary_category_id']:<18} c={r['confidence']:.2f} | {r['primary_title']} (raw={r['raw_title']})")

    print("\n=== 3. 规则 vs ML 强冲突 Top 35 ===")
    rows = conn.execute(
        "SELECT work_id, primary_title, category_id, secondary_category_id, confidence, decision_source, est_total_chars, evidence_json, opening_excerpt FROM works WHERE needs_review=1"
    ).fetchall()
    conf_list = []
    for r in rows:
        ev = json.loads(r["evidence_json"])
        if ev["rule_top1"] != ev["ml_top1"] and ev["rule_margin"] >= 4.0:
            conf_list.append((r["est_total_chars"], r, ev))
    conf_list.sort(key=lambda x: x[0], reverse=True)
    print(f"强冲突总数: {len(conf_list)}")
    for _, r, ev in conf_list[:35]:
        print(
            f"  wid={r['work_id']:<4} final={r['category_id']:<17} rule={ev['rule_top1']:<17}(m={ev['rule_margin']:>4.1f}) "
            f"ml={ev['ml_top1']:<17} {r['est_total_chars']/1e4:>5.0f}w | {r['primary_title']}"
        )

    print("\n=== 4. 最低置信度 Top 30 ===")
    lows = conn.execute(
        """
        SELECT work_id, primary_title, category_id, secondary_category_id, confidence, est_total_chars, opening_excerpt
        FROM works WHERE decision_source NOT IN ('anchor','manual_override')
        ORDER BY confidence ASC LIMIT 30
        """
    ).fetchall()
    for r in lows:
        print(
            f"  wid={r['work_id']:<4} c={r['confidence']:.2f} [{r['category_id']:<17} / {r['secondary_category_id']:<17}] "
            f"{r['est_total_chars']/1e4:>5.0f}w | {r['primary_title']} :: {r['opening_excerpt'][:45]}"
        )

    print("\n=== 5. 每类随机抽样 8 部 (共 96 部, seed=2026) ===")
    random.seed(2026)
    cats = conn.execute("SELECT category_id, folder FROM categories ORDER BY folder").fetchall()
    for c in cats:
        pool = conn.execute(
            """
            SELECT work_id, primary_title, secondary_category_id, confidence, decision_source, tags_text, opening_excerpt
            FROM works WHERE category_id=? AND decision_source NOT IN ('anchor','manual_override')
            """,
            (c["category_id"],),
        ).fetchall()
        picks = random.sample(pool, min(8, len(pool)))
        print(f"\n--- {c['folder']} (非锚点池 {len(pool)} 部) ---")
        for r in picks:
            print(
                f"  c={r['confidence']:.2f} ({r['decision_source']:<11}, sec={r['secondary_category_id']:<16}) "
                f"| {r['primary_title']} | [{r['tags_text'][:32]}]"
            )

    conn.close()


if __name__ == "__main__":
    main()
