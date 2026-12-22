# -*- coding: utf-8 -*-
"""
基于 Bangumi 官方数据的【面向文风学习 · 零循环偏差】五通道精华切分脚本。

核心理念：
- 目标是学习“写作水平与文风”，而非单看“剧情/三观/党争平均分”。
- 选拔过程【完全不使用】MATTR、感官、水词、句长等任何文本统计指标（零循环偏差），
  仅排除非小说格式噪声（机翻 / 纯剧本拆包体 / 超短试读残篇）。
- 五条纯外部客观 Bangumi 入选通道：
  1. S_殿堂共识 : 高分 + 高票（v>=50 & s>=7.70，或 v>=30 & s>=7.90，或 rank<=1200 & v>=30 & s>=7.55）
  2. A1_稳定高分 : 均分优良（v>=25 & s>=7.05，或 rank<=4200 & v>=20 & s>=7.00）
  3. A2_争议高赞 : 专捞《[SAMPLE_WORK_A]》《Sample_A1》《Sample_A2》《Sample_A3》等
                   因人设/三观/党争/结局炎上拉低均分、但拥有大批 8-10 分高赞核心读者的佳作：
                   - 两极分化型: v>=45 & std>=1.48 & (high_ratio>=0.22 或 high_cnt>=45) & no_hate_score>=7.00
                   - 强炎上大作: v>=180 & std>=1.70 & high_cnt>=45
                   - 高赞比例型: v>=40 & high_ratio>=0.30 & s>=6.50
                   - 大热高赞型: v>=150 & high_cnt>=50 & s>=6.50
  4. A3_名家同作者: 在 Bangumi 上已有至少 1 部 S 级殿堂作品的同一真实作者名下其他作品
                   （v>=20 & s>=5.80，或 v>=10 & s>=6.50；写作功底随作者迁移！）
  5. A4_文笔奖项标: Bangumi 读者标签直接含“文笔好/文笔/文风/这本轻小说真厉害/各大文学小说赏”
                   （v>=30 & (s>=6.0 或 high_ratio>=0.18)）
  (+ 小赛道保底: 单个主分类若不足 12 部，按 bgm_bayes 从 v>=15 & s>=6.35 补齐)

- 在 catalog.db 中保存细分子类 elite_subtype (S_殿堂 / A1_高分 / A2_争议高赞 / A3_名家作者 / A4_文笔奖项 / A5_赛道保底 / B / C)，
  以及 score_std、no_hate_score (剔除1-3分极端票后的均分)、high_count (8-10分人数)。
"""

import collections
import csv
import json
import math
import os
import re
import sqlite3
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np

from common import OUTPUT_ROOT_DEFAULT
from score_and_split import build_hardlink_subsets

# 读者标签中明确指向文笔/权威奖项的关键词（排除泛称“轻文学”/“火葬场文学”以免过宽）
CRAFT_AWARD_TAG_RE = re.compile(
    r"(?:文笔好|文笔|文筆|文风|文風|这本轻小说真厉害|這本輕小說真厲害|"
    r"电击小说大赏|電擊小說大賞|电击大赏|小学馆轻小说大赏|GA文库大赏|MF文库J|"
    r"芥川赏|芥川賞|直木赏|直木賞|星云赏|星雲賞|梅菲斯特赏|梅菲斯特賞|"
    r"日本SF大赏|日本SF大賞|本屋大赏|本屋大賞|书店大赏|山本周五郎赏|推理作家协会赏|"
    r"京都动画大赏|GAGAGA大赏)",
    re.I,
)
# 多人合集/非单一作者排除词
GENERIC_AUTHOR_RE = re.compile(r"アンソロジー|合集|多人|制作委员会|製作委員会|編集部|编辑部|公式|官方|佚名|不详", re.I)


def norm_author(a: str) -> str:
    """标准化 Bangumi 作者名，合并空格与括号别名，如 '西尾 維新' == '西尾維新'，'唐辺葉介 = 瀬戸口廉也' -> '唐辺葉介'。"""
    s = (a or "").strip()
    if not s or GENERIC_AUTHOR_RE.search(s):
        return ""
    # 取主作者名（去掉括号注释、卷次说明、等号别名后缀）
    s = re.split(r"[（(＝=/／、,，&＆×+]", s)[0].strip()
    s = re.sub(r"[\s　·・]+", "", s)
    if len(s) < 2:
        return ""
    return s.lower()


def extract_author_keys(a: str) -> List[str]:
    """提取作者主名与括号/等号内马甲名，支持 '唐辺葉介 (瀬戸口廉也)' 与 '唐辺葉介 = 瀬戸口廉也' 互通。"""
    s = (a or "").strip()
    if not s or GENERIC_AUTHOR_RE.search(s):
        return []
    keys = []
    # 主名
    main = norm_author(s)
    if main:
        keys.append(main)
    # 括号/等号马甲（排除含数字卷号如 '1-20卷'）
    for m in re.findall(r"[（(]([^）)]{2,18})[）)]", s):
        if not re.search(r"\d|卷|著|作|原|绘", m):
            k = re.sub(r"[\s　·・]+", "", m).lower()
            if len(k) >= 2 and k not in keys:
                keys.append(k)
    if "=" in s or "＝" in s:
        for p in re.split(r"[=＝]", s)[1:]:
            p = re.split(r"[（(/／、,，]", p)[0].strip()
            k = re.sub(r"[\s　·・]+", "", p).lower()
            if len(k) >= 2 and not re.search(r"\d", k) and k not in keys:
                keys.append(k)
    return keys


def analyze_score_dist(sd_json: str) -> Tuple[float, float, int, int]:
    """返回 (score_std, no_hate_score_4_to_10, high_cnt_8_10, nine_ten_cnt)。"""
    sd = json.loads(sd_json or "{}")
    counts = {k: int(sd.get(str(k), 0)) for k in range(1, 11)}
    tot = sum(counts.values())
    if tot == 0:
        return 0.0, 0.0, 0, 0
    mean = sum(k * c for k, c in counts.items()) / tot
    var = sum(((k - mean) ** 2) * c for k, c in counts.items()) / tot
    std = math.sqrt(var)
    nh_tot = sum(counts[k] for k in range(4, 11))
    no_hate = (sum(k * counts[k] for k in range(4, 11)) / nh_tot) if nh_tot > 0 else mean
    high_cnt = counts[8] + counts[9] + counts[10]
    nt_cnt = counts[9] + counts[10]
    return round(std, 4), round(no_hate, 4), high_cnt, nt_cnt


def export_bgm_csv(path: str, rows: List[dict]) -> None:
    cols = [
        "work_id", "quality_tier", "elite_subtype", "is_elite", "selection_reason",
        "bgm_id", "bgm_url", "bgm_score", "bgm_no_hate_score", "bgm_bayes",
        "bgm_votes", "bgm_high_count", "bgm_high_ratio", "bgm_low_ratio",
        "bgm_score_std", "bgm_rank", "bgm_drop_rate", "bgm_fav_total",
        "bgm_author", "bgm_imprint", "bgm_date", "match_level",
        "category_folder", "category_name", "primary_title",
        "source_group", "txt_count", "est_volumes", "est_total_chars",
        "official_edition", "web_fan_tl", "is_mtl", "script_line_ratio",
        "craft_score", "mattr_500", "idiom_per_k", "sent_len_cv",
        "sensory_per_k", "abstract_emo_per_k", "show_tell_ratio",
        "bloat_per_k", "said_per_k", "tr_ese_per_k", "punct_spam_per_k",
        "pov", "dialogue_ratio", "avg_sentence_len", "tags_text",
        "bgm_top_tags", "classified_rel_dir",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def main() -> None:
    build_dirs = "--build-dirs" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_root = args[0] if args else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    cat_db = os.path.join(meta_dir, "catalog.db")
    ov_path = os.path.join(os.path.dirname(__file__), "elite_overrides.json")

    overrides = {}
    if os.path.exists(ov_path):
        with open(ov_path, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        print(f"[信息] 已加载人工覆写表: {len(overrides)} 条")

    t0 = time.time()
    conn = sqlite3.connect(cat_db)
    conn.row_factory = sqlite3.Row

    sql = """
        SELECT w.work_id, w.primary_title, w.raw_title, w.source_group,
               w.category_id, w.category_folder, w.category_name,
               w.txt_count, w.est_total_chars, w.pov, w.dialogue_ratio,
               w.avg_sentence_len, w.confidence, w.tags_text, w.classified_rel_dir,
               w.excl_per_k, w.ellipsis_per_k, w.short_para_ratio,
               q.est_volumes, q.official_edition, q.has_proofread, q.web_fan_tl,
               q.is_mtl, q.script_line_ratio, q.edition_score, q.integrity_score,
               q.craft_score, q.mattr_500, q.idiom_per_k, q.sent_len_cv,
               q.sensory_per_k, q.abstract_emo_per_k, q.show_tell_ratio,
               q.bloat_per_k, q.said_per_k, q.para_start_rep, q.dlg_narr_switch,
               q.tr_ese_per_k, q.punct_spam_per_k, q.canon_grade, q.canon_reason,
               COALESCE(m.subject_id, 0) AS bgm_id,
               COALESCE(m.bgm_url, '') AS bgm_url,
               COALESCE(m.match_level, '') AS match_level,
               COALESCE(m.bgm_name_cn, '') AS bgm_name_cn,
               COALESCE(m.bgm_score, 0.0) AS bgm_score,
               COALESCE(m.bgm_bayes, 0.0) AS bgm_bayes,
               COALESCE(m.bgm_votes, 0) AS bgm_votes,
               COALESCE(m.bgm_rank, 0) AS bgm_rank,
               COALESCE(m.bgm_high_ratio, 0.0) AS bgm_high_ratio,
               COALESCE(m.bgm_low_ratio, 0.0) AS bgm_low_ratio,
               COALESCE(m.bgm_drop_rate, 0.0) AS bgm_drop_rate,
               COALESCE(m.bgm_fav_total, 0) AS bgm_fav_total,
               COALESCE(m.bgm_author, '') AS bgm_author,
               COALESCE(m.bgm_imprint, '') AS bgm_imprint,
               COALESCE(m.bgm_date, '') AS bgm_date,
               COALESCE(m.bgm_score_details_json, '{}') AS bgm_score_details_json,
               COALESCE(m.bgm_tags_json, '[]') AS bgm_tags_json
        FROM works w
        JOIN work_quality q ON w.work_id = q.work_id
        LEFT JOIN bgm_matches m ON w.work_id = m.work_id
        ORDER BY w.work_id
    """
    rows = [dict(r) for r in conn.execute(sql).fetchall()]
    n = len(rows)

    for r in rows:
        std, nh, hcnt, nt = analyze_score_dist(r["bgm_score_details_json"])
        r["bgm_score_std"] = std
        r["bgm_no_hate_score"] = nh
        r["bgm_high_count"] = hcnt
        r["bgm_nine_ten_count"] = nt
        tgs = json.loads(r["bgm_tags_json"])
        r["bgm_tag_names"] = [t[0] for t in tgs]
        r["bgm_top_tags"] = " | ".join(f"{t[0]}({t[1]})" for t in tgs[:6])
        r["author_keys"] = extract_author_keys(r["bgm_author"])
        r["quality_tier"] = ""
        r["elite_subtype"] = ""
        r["is_elite"] = 0
        r["selection_reason"] = ""

    def format_bad(r: dict) -> str:
        if r["is_mtl"]:
            return "排除:标注机翻"
        if r["script_line_ratio"] >= 0.22:
            return f"排除:剧本/拆包体({r['script_line_ratio']*100:.0f}%)"
        if r["est_total_chars"] < 30_000 and r["bgm_votes"] < 50:
            return "排除:超短篇(<3万字)"
        return ""

    # 0) 人工覆写
    for r in rows:
        ov = overrides.get(r["primary_title"]) or overrides.get(r["raw_title"])
        if ov and ov.get("tier") in ("S", "A", "B", "C"):
            r["quality_tier"] = ov["tier"]
            r["elite_subtype"] = ov.get("subtype", f"{ov['tier']}_人工覆写")
            r["is_elite"] = 1 if ov["tier"] in ("S", "A") else 0
            r["selection_reason"] = ov.get("reason", "人工覆写")

    # 1) 硬格式拦截（仅排除机翻/拆包剧本/超短残篇）
    for r in rows:
        if r["quality_tier"]:
            continue
        bad = format_bad(r)
        if bad:
            r["quality_tier"] = "C"
            r["elite_subtype"] = "C_格式排除"
            r["is_elite"] = 0
            r["selection_reason"] = bad

    # 2) 通道 1: S 殿堂共识（高分 + 高票）
    s_author_keys: Set[str] = set()
    for r in rows:
        if r["quality_tier"]:
            continue
        sc, vt, rk = r["bgm_score"], r["bgm_votes"], r["bgm_rank"]
        if (vt >= 50 and sc >= 7.70) or (vt >= 30 and sc >= 7.90) or (0 < rk <= 1200 and vt >= 30 and sc >= 7.55):
            r["quality_tier"] = "S"
            r["elite_subtype"] = "S_殿堂共识"
            r["is_elite"] = 1
            r["selection_reason"] = f"S殿堂(s={sc:.1f},v={vt},rk={rk or '-'})"
            if vt >= 45:
                s_author_keys.update(r["author_keys"])

    # 3) 通道 2: A1 稳定高分（不因党争/慢热抛弃率误杀）
    for r in rows:
        if r["quality_tier"]:
            continue
        sc, vt, rk = r["bgm_score"], r["bgm_votes"], r["bgm_rank"]
        if (vt >= 25 and sc >= 7.05) or (0 < rk <= 4200 and vt >= 20 and sc >= 7.00):
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A1_稳定高分"
            r["is_elite"] = 1
            r["selection_reason"] = f"A1高分(s={sc:.1f},v={vt},rk={rk or '-'})"

    # 4) 通道 3: A2 争议高赞 / 两极分化 / 党争炎上名作（专捞《高争议高赞样本》《Sample_A1》《Sample_A2》《Sample_A3》等！）
    for r in rows:
        if r["quality_tier"]:
            continue
        sc = r["bgm_score"]
        vt = r["bgm_votes"]
        std = r["bgm_score_std"]
        nh = r["bgm_no_hate_score"]
        hr = r["bgm_high_ratio"]
        hc = r["bgm_high_count"]

        if vt >= 45 and std >= 1.48 and (hr >= 0.22 or hc >= 45) and nh >= 7.00:
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A2_争议高赞"
            r["is_elite"] = 1
            r["selection_reason"] = f"A2两极高赞(s={sc:.1f},去低={nh:.2f},std={std:.2f},8-10={hr*100:.0f}%/{hc}人)"
        elif vt >= 180 and std >= 1.70 and hc >= 45:
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A2_争议高赞"
            r["is_elite"] = 1
            r["selection_reason"] = f"A2炎上争议(s={sc:.1f},去低={nh:.2f},std={std:.2f},8-10={hc}人)"
        elif vt >= 40 and hr >= 0.30 and sc >= 6.50:
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A2_争议高赞"
            r["is_elite"] = 1
            r["selection_reason"] = f"A2高赞比例(s={sc:.1f},8-10={hr*100:.0f}%/{hc}人,v={vt})"
        elif vt >= 150 and hc >= 50 and sc >= 6.45:
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A2_争议高赞"
            r["is_elite"] = 1
            r["selection_reason"] = f"A2大热高赞(s={sc:.1f},8-10={hc}人,v={vt})"

    # 5) 通道 4: A3 S级殿堂作者同作者其他作品（文风功底随作者迁移！）
    for r in rows:
        if r["quality_tier"]:
            continue
        sc, vt = r["bgm_score"], r["bgm_votes"]
        hit_ak = [ak for ak in r["author_keys"] if ak in s_author_keys]
        if hit_ak and ((vt >= 20 and sc >= 5.80) or (vt >= 10 and sc >= 6.45)):
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A3_名家作者"
            r["is_elite"] = 1
            r["selection_reason"] = f"A3名家同作者({r['bgm_author'][:12]},s={sc:.1f},v={vt})"

    # 6) 通道 5: A4 Bangumi 读者“文笔好/权威奖项”标签认证
    for r in rows:
        if r["quality_tier"]:
            continue
        sc, vt, hr = r["bgm_score"], r["bgm_votes"], r["bgm_high_ratio"]
        award_tags = [t for t in r["bgm_tag_names"] if CRAFT_AWARD_TAG_RE.search(t)]
        if award_tags and vt >= 30 and (sc >= 6.00 or hr >= 0.18):
            r["quality_tier"] = "A"
            r["elite_subtype"] = "A4_文笔奖项"
            r["is_elite"] = 1
            r["selection_reason"] = f"A4标签[{award_tags[0]}](s={sc:.1f},v={vt})"

    # 7) 小赛道保底（若某分类不足 12 部，按 bgm_bayes 从 v>=15 & s>=6.35 补足）
    by_cat: Dict[str, List[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category_id"]].append(r)
    for cid, grp in by_cat.items():
        cur_e = sum(1 for r in grp if r["is_elite"] == 1)
        if cur_e < 12:
            need = 12 - cur_e
            cands = [
                r for r in grp
                if not r["quality_tier"] and r["bgm_votes"] >= 15 and r["bgm_score"] >= 6.35
            ]
            cands.sort(key=lambda x: (x["bgm_high_ratio"], x["bgm_bayes"]), reverse=True)
            for r in cands[:need]:
                r["quality_tier"] = "A"
                r["elite_subtype"] = "A5_赛道保底"
                r["is_elite"] = 1
                r["selection_reason"] = f"A5赛道保底(s={r['bgm_score']:.1f},v={r['bgm_votes']})"

    # 8) 其余切分为 B（普通中坚）与 C（真正平庸低分无高赞 / 极冷门 / 粗糙）
    for r in rows:
        if r["quality_tier"]:
            continue
        sc, vt, dr = r["bgm_score"], r["bgm_votes"], r["bgm_drop_rate"]
        if vt >= 10 and sc < 6.0:
            r["quality_tier"] = "C"
            r["elite_subtype"] = "C_低口碑平庸"
            r["selection_reason"] = f"C低分无高赞(s={sc:.1f},v={vt},8-10={r['bgm_high_ratio']*100:.0f}%)"
        elif vt >= 20 and dr >= 0.32 and sc < 6.7:
            r["quality_tier"] = "C"
            r["elite_subtype"] = "C_高抛弃"
            r["selection_reason"] = f"C高抛弃(drop={dr*100:.0f}%,s={sc:.1f})"
        elif vt >= 10 and sc >= 6.0:
            r["quality_tier"] = "B"
            r["elite_subtype"] = "B_中等口碑"
            r["selection_reason"] = f"B中等口碑(s={sc:.1f},v={vt})"
        elif 1 <= vt < 10 and sc >= 6.6:
            r["quality_tier"] = "B"
            r["elite_subtype"] = "B_小众低票"
            r["selection_reason"] = f"B小众低票(s={sc:.1f},v={vt})"
        elif r["bgm_id"] > 0 and vt >= 1:
            r["quality_tier"] = "C"
            r["elite_subtype"] = "C_冷门低分"
            r["selection_reason"] = f"C冷门低分(s={sc:.1f},v={vt})"
        elif r["official_edition"] == 1 and r["est_volumes"] >= 2.0:
            r["quality_tier"] = "B"
            r["elite_subtype"] = "B_未匹配台版多卷"
            r["selection_reason"] = "B未匹配BGM台版多卷"
        else:
            r["quality_tier"] = "C"
            r["elite_subtype"] = "C_未匹配冷门"
            r["selection_reason"] = "C未匹配BGM/冷门单卷"

    # 更新综合排序分（纯 Bangumi 维度：兼顾去低分均分、高赞率与投票数）
    for r in rows:
        if r["bgm_votes"] > 0 and r["bgm_score"] > 0:
            eff_sc = 0.65 * r["bgm_bayes"] + 0.35 * (
                (r["bgm_votes"] * r["bgm_no_hate_score"] + 25.0 * 6.85) / (r["bgm_votes"] + 25.0)
            )
            b_part = max(0.0, min(80.0, (eff_sc - 4.0) * 16.5))
            v_part = min(14.0, 2.1 * float(np.log1p(r["bgm_votes"])))
            h_part = min(6.0, r["bgm_high_ratio"] * 12.0)
            r["quality_score"] = round(max(1.0, min(100.0, b_part + v_part + h_part)), 2)
            r["fame_score"] = round(min(35.0, 4.8 * float(np.log1p(r["bgm_votes"]))), 2)
        else:
            r["quality_score"] = round(18.0 + (6.0 if r["official_edition"] else 0.0) + min(8.0, r["est_volumes"]), 2)
            r["fame_score"] = 0.0

    # 写库（新增 elite_subtype / bgm_score_std / bgm_no_hate_score / bgm_high_count）
    q_cols = {c[1] for c in conn.execute("PRAGMA table_info(work_quality)").fetchall()}
    for col, cdef in [
        ("elite_subtype", "TEXT DEFAULT ''"),
        ("bgm_score_std", "REAL DEFAULT 0"),
        ("bgm_no_hate_score", "REAL DEFAULT 0"),
        ("bgm_high_count", "INTEGER DEFAULT 0"),
    ]:
        if col not in q_cols:
            conn.execute(f"ALTER TABLE work_quality ADD COLUMN {col} {cdef}")

    w_cols = {c[1] for c in conn.execute("PRAGMA table_info(works)").fetchall()}
    if "elite_subtype" not in w_cols:
        conn.execute("ALTER TABLE works ADD COLUMN elite_subtype TEXT DEFAULT ''")

    conn.executemany(
        """
        UPDATE work_quality
        SET quality_tier=?, elite_subtype=?, is_elite=?, quality_score=?, fame_score=?,
            selection_reason=?, scoring_basis='bangumi_style_5ch',
            bgm_score_std=?, bgm_no_hate_score=?, bgm_high_count=?
        WHERE work_id=?
        """,
        [
            (
                r["quality_tier"], r["elite_subtype"], r["is_elite"], r["quality_score"],
                r["fame_score"], r["selection_reason"],
                r["bgm_score_std"], r["bgm_no_hate_score"], r["bgm_high_count"], r["work_id"],
            )
            for r in rows
        ],
    )
    conn.executemany(
        """
        UPDATE works
        SET quality_tier=?, elite_subtype=?, is_elite=?, quality_score=?, fame_score=?
        WHERE work_id=?
        """,
        [(r["quality_tier"], r["elite_subtype"], r["is_elite"], r["quality_score"], r["fame_score"], r["work_id"]) for r in rows],
    )
    conn.commit()

    # 导出三套 CSV 清单
    sub_ord = {
        "S_殿堂共识": 0, "A1_稳定高分": 1, "A2_争议高赞": 2, "A3_名家作者": 3,
        "A4_文笔奖项": 4, "A5_赛道保底": 5,
    }
    s_all = sorted(
        rows,
        key=lambda x: (
            sub_ord.get(x["elite_subtype"], 9 if x["quality_tier"] == "B" else 10),
            -x["quality_score"], -x["bgm_votes"], -x["est_total_chars"],
        ),
    )
    s_elite = [r for r in s_all if r["is_elite"] == 1]
    s_rest = [r for r in s_all if r["is_elite"] == 0]
    export_bgm_csv(os.path.join(meta_dir, "all_catalog.csv"), s_all)
    export_bgm_csv(os.path.join(meta_dir, "elite_catalog.csv"), s_elite)
    export_bgm_csv(os.path.join(meta_dir, "rest_catalog.csv"), s_rest)

    if build_dirs:
        tb = time.time()
        ef, rf = build_hardlink_subsets(out_root, conn)
        print(f"[硬链接] 已重建 subsets/: elite={ef} 文件, rest={rf} 文件 ({time.time()-tb:.1f}s)")

    conn.close()

    # 汇总打印
    stc = collections.Counter(r["elite_subtype"] for r in rows)
    ec = sum(r["est_total_chars"] for r in s_elite)
    rc = sum(r["est_total_chars"] for r in s_rest)
    ac = ec + rc
    print("\n================ Bangumi 五通道「文风精华」分层总览 ================")
    for k in ("S_殿堂共识", "A1_稳定高分", "A2_争议高赞", "A3_名家作者", "A4_文笔奖项", "A5_赛道保底"):
        print(f"  {k:<14}: {stc[k]:>4} 部")
    print(f"  ----------------------------------------")
    print(f"  精华 (elite)  : {len(s_elite):>4} 部 ({len(s_elite)*100/n:.1f}%), {ec/1e8:.2f} 亿字 ({ec*100/ac:.1f}%)")
    print(f"  去精华 (rest) : {len(s_rest):>4} 部 ({len(s_rest)*100/n:.1f}%), {rc/1e8:.2f} 亿字 ({rc*100/ac:.1f}%)")
    print(f"  整体 (all)    : {n:>4} 部 (100.0%), {ac/1e8:.2f} 亿字 (100.0%)")

    print("\n--- rest 构成明细 ---")
    for k, v in sorted(stc.items()):
        if k.startswith(("B_", "C_")):
            print(f"  {k:<18}: {v:>4} 部")

    print(f"\n{'分类目录':<26} {'总数':>5} {'S':>4} {'A1':>4} {'A2':>4} {'A3':>4} {'A4/5':>4} {'精华':>5} {'精华%':>6} {'字数%':>6}")
    for cf in sorted({r["category_folder"] for r in rows}):
        sub = [r for r in rows if r["category_folder"] == cf]
        c_s = sum(1 for r in sub if r["elite_subtype"] == "S_殿堂共识")
        c_a1 = sum(1 for r in sub if r["elite_subtype"] == "A1_稳定高分")
        c_a2 = sum(1 for r in sub if r["elite_subtype"] == "A2_争议高赞")
        c_a3 = sum(1 for r in sub if r["elite_subtype"] == "A3_名家作者")
        c_a45 = sum(1 for r in sub if r["elite_subtype"] in ("A4_文笔奖项", "A5_赛道保底"))
        en = sum(1 for r in sub if r["is_elite"] == 1)
        ct = sum(r["est_total_chars"] for r in sub)
        ce = sum(r["est_total_chars"] for r in sub if r["is_elite"] == 1)
        print(f"{cf:<24} {len(sub):>5} {c_s:>4} {c_a1:>4} {c_a2:>4} {c_a3:>4} {c_a45:>4} {en:>5} {en*100/len(sub):>5.1f}% {ce*100/max(ct,1):>5.1f}%")

    print("\n=== 【科学验证】A2争议高赞(高争议口碑样本) & A3名家作者 的纯文本计算文笔 vs 真平庸低分作 ===")
    print(f"{'分组':<16} {'部数':>5} {'BGM分':>6} {'去低分':>6} {'8-10%':>6} {'std':>5} {'MATTR':>7} {'文笔分':>6} {'感官/k':>6} {'水词/k':>6} {'感叹/k':>6}")
    check_groups = [
        ("S_殿堂共识", [r for r in rows if r["elite_subtype"] == "S_殿堂共识"]),
        ("A1_稳定高分", [r for r in rows if r["elite_subtype"] == "A1_稳定高分"]),
        ("A2_争议高赞", [r for r in rows if r["elite_subtype"] == "A2_争议高赞"]),
        ("A3_名家作者", [r for r in rows if r["elite_subtype"] == "A3_名家作者"]),
        ("A4_文笔奖项", [r for r in rows if r["elite_subtype"] == "A4_文笔奖项"]),
        ("精华合计(elite)", s_elite),
        ("去精华(rest)", s_rest),
        ("真平庸低分C", [r for r in rows if r["elite_subtype"] == "C_低口碑平庸"]),
    ]
    for gname, gs in check_groups:
        if not gs:
            continue
        sv = [r["bgm_score"] for r in gs if r["bgm_votes"] > 0]
        nhv = [r["bgm_no_hate_score"] for r in gs if r["bgm_votes"] > 0]
        hrv = [r["bgm_high_ratio"] for r in gs if r["bgm_votes"] > 0]
        stdv = [r["bgm_score_std"] for r in gs if r["bgm_votes"] > 0]
        print(
            f"{gname:<14} {len(gs):>5} "
            f"{(np.mean(sv) if sv else 0):>6.2f} "
            f"{(np.mean(nhv) if nhv else 0):>6.2f} "
            f"{(np.mean(hrv)*100 if hrv else 0):>5.1f}% "
            f"{(np.mean(stdv) if stdv else 0):>5.2f} "
            f"{np.mean([r['mattr_500'] for r in gs]):>7.4f} "
            f"{np.mean([r['craft_score'] for r in gs]):>6.2f} "
            f"{np.mean([r['sensory_per_k'] for r in gs]):>6.2f} "
            f"{np.mean([r['bloat_per_k'] for r in gs]):>6.2f} "
            f"{np.mean([r['excl_per_k'] for r in gs]):>6.2f}"
        )

    print("\n=== 新增捞回 A2_争议高赞 代表作 (Top 25 by 8-10分人数) ===")
    a2s = sorted([r for r in rows if r["elite_subtype"] == "A2_争议高赞"], key=lambda x: x["bgm_high_count"], reverse=True)
    for r in a2s[:25]:
        print(f"  s={r['bgm_score']:.1f}->去低{r['bgm_no_hate_score']:.2f} std={r['bgm_score_std']:.2f} 8-10={r['bgm_high_count']:>3}({r['bgm_high_ratio']*100:>4.1f}%) | {r['primary_title']} [{r['bgm_author'][:10]}]")

    print("\n=== 新增捞回 A3_名家作者 代表作 (Top 15 by 票数) ===")
    a3s = sorted([r for r in rows if r["elite_subtype"] == "A3_名家作者"], key=lambda x: x["bgm_votes"], reverse=True)
    for r in a3s[:15]:
        print(f"  s={r['bgm_score']:.1f} v={r['bgm_votes']:>4} craft={r['craft_score']:>4.1f} [{r['bgm_author'][:10]}] | {r['primary_title']}")

    print("\n=== 新增捞回 A4_文笔奖项 全部 ===")
    a4s = sorted([r for r in rows if r["elite_subtype"] == "A4_文笔奖项"], key=lambda x: x["bgm_votes"], reverse=True)
    for r in a4s[:20]:
        print(f"  s={r['bgm_score']:.1f} v={r['bgm_votes']:>4} craft={r['craft_score']:>4.1f} | {r['primary_title']} | {r['selection_reason']}")

    print(f"\n耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
