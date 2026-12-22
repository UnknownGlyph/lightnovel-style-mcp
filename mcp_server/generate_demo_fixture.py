# -*- coding: utf-8 -*-
"""
零版权合成演示数据集生成器 (generate_demo_fixture.py)

用于在无任何第三方版权文本的情况下，快速生成一套完整 Schema 的合成数据集
（catalog.db / semantic.db / samples.db / ln_embeddings.npz / mcp_style_decision.json），
使仓库克隆者能够直接运行 MCP Server、CLI 与全套端到端单元测试。
"""

import json
import os
import sqlite3
import sys
from typing import List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from taxonomy import CATEGORIES

DEMO_ARCHETYPES = [
    (0, "高密辩论/寓言连环对白流", "对话段(+1.16σ)、连环纯对话(+1.11σ)", 6.75, 15.2, 0.40, 0.38, 22.4, 0.69, 4.2, 4.9, 0.488, 0.751, 0.08, 0.35, 0.50, 0.44, 0.03, 0.02, 0.01),
    (1, "第一人称心理内省/文学轻小说流", "心理独白段(+1.21σ)、第一人称(+0.62σ)", 7.01, 30.3, 0.23, 0.62, 23.3, 0.65, 2.3, 3.4, 0.492, 0.771, 0.12, 0.30, 0.33, 0.56, 0.08, 0.03, 0.01),
    (2, "高能吐槽/喜剧演艺张力流", "拟声词(+1.52σ)、感叹号(+1.25σ)", 6.61, 10.9, 0.37, 0.45, 21.0, 0.72, 8.7, 9.5, 0.483, 0.745, 0.03, 0.42, 0.40, 0.55, 0.03, 0.02, 0.01),
    (3, "长句精密叙事/史诗设定流", "设定说明段(+1.72σ)、句长(+1.42σ)", 7.04, 20.5, 0.24, 0.28, 28.5, 0.65, 2.3, 2.8, 0.499, 0.757, 0.16, 0.28, 0.31, 0.58, 0.05, 0.03, 0.04),
    (4, "极速短句白描/轻快推进流", "动名比(+0.69σ)、超短段(+0.67σ)", 6.44, 13.0, 0.32, 0.59, 19.7, 0.67, 4.9, 7.5, 0.476, 0.735, 0.04, 0.41, 0.37, 0.57, 0.04, 0.02, 0.00),
    (5, "纯叙述独白/文学散文流", "对话占比(-2.32σ)、心理独白段(+0.98σ)", 7.20, 24.6, 0.04, 0.62, 24.3, 0.69, 3.7, 2.7, 0.486, 0.736, 0.12, 0.30, 0.03, 0.85, 0.07, 0.03, 0.02),
    (6, "高密实词均衡/群像叙事流", "实词占比(+0.64σ)、景物氛围段(+0.45σ)", 6.93, 16.4, 0.27, 0.25, 22.3, 0.64, 3.5, 4.5, 0.496, 0.758, 0.06, 0.39, 0.32, 0.62, 0.02, 0.03, 0.01),
]

DEMO_EXCERPT = (
    "放学后的走廊留着粉笔灰与微凉的风。我站在窗框边望向操场被拉长的影子，"
    "心想有些沉默或许本就不需要急着打破。\n"
    "橘红色的光线穿过百叶窗，在木地板上切出明暗交替的条纹，尘埃在光柱里缓慢浮沉。\n"
    "「还不走吗？」站在门口的同伴把书包换到左手，语气平静，听不出催促。\n"
    "「等雨停一点再说。」我随口答了一句，目光仍停在远处低垂的云层上。"
)


def generate_demo_fixture(out_root: str) -> str:
    """在指定目录构建零版权合成演示数据集并返回根目录路径。"""
    meta_dir = os.path.join(out_root, "metadata")
    sem_dir = os.path.join(out_root, "semantic")
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(sem_dir, exist_ok=True)

    rng = np.random.default_rng(42)

    cat_db = os.path.join(meta_dir, "catalog.db")
    sem_db = os.path.join(meta_dir, "semantic.db")
    smp_db = os.path.join(meta_dir, "samples.db")
    for p in (cat_db, sem_db, smp_db):
        if os.path.exists(p):
            os.remove(p)

    # 1. 创建 catalog.db
    cc = sqlite3.connect(cat_db)
    cc.executescript(
        """
        CREATE TABLE categories (
            category_id TEXT PRIMARY KEY, folder TEXT, name TEXT, short_name TEXT,
            description TEXT, style_note TEXT, work_count INTEGER, txt_file_count INTEGER,
            total_est_chars INTEGER, avg_dialogue_ratio REAL, first_person_ratio REAL,
            avg_sentence_len REAL, avg_short_para_ratio REAL, top_keywords_json TEXT
        );
        CREATE TABLE works (
            work_id INTEGER PRIMARY KEY, primary_title TEXT, aliases_json TEXT,
            category_id TEXT, category_name TEXT, est_total_chars INTEGER,
            bgm_score REAL, bgm_bayes REAL, bgm_votes INTEGER, bgm_author TEXT,
            tags_text TEXT, pov TEXT, pov_first_ratio REAL, dialogue_ratio REAL,
            excl_per_k REAL, quest_per_k REAL, ellipsis_per_k REAL, opening_excerpt TEXT,
            is_elite INTEGER
        );
        CREATE TABLE work_quality (
            work_id INTEGER PRIMARY KEY, quality_tier TEXT, elite_subtype TEXT,
            is_elite INTEGER, craft_score REAL, mattr_500 REAL, punct_spam_per_k REAL,
            is_mtl INTEGER, script_line_ratio REAL
        );
        """
    )

    for c in CATEGORIES:
        cc.execute(
            "INSERT INTO categories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (c["id"], c["folder"], c["name"], c["short"], c["desc"], c["style_note"], 7, 14, 1500000, 0.28, 0.45, 22.5, 0.36, "[]"),
        )

    # 2. 创建 semantic.db 与 samples.db
    sc = sqlite3.connect(sem_db)
    sc.executescript(
        """
        CREATE TABLE metric_cross_validation (
            metric_key TEXT PRIMARY KEY, label TEXT, metric_group TEXT,
            elite_mean REAL, rest_mean REAL, all_mean REAL, rel_pct REAL,
            global_d REAL, meta_d_within_genre REAL, wins_of_12 TEXT, same_dir_cats INTEGER,
            d_bgm_77_vs_62 REAL, d_a2_vs_c REAL, p_value REAL, verdict TEXT, sub_means_json TEXT
        );
        CREATE TABLE style_archetypes (
            archetype_id INTEGER PRIMARY KEY, name TEXT, feature_signature TEXT,
            work_count INTEGER, elite_count INTEGER, elite_rate_pct REAL, avg_bgm_score_v15 REAL,
            top_categories_json TEXT, representatives_json TEXT, key_means_json TEXT, z_profile_json TEXT
        );
        CREATE TABLE work_archetypes (
            work_id INTEGER PRIMARY KEY, archetype_id INTEGER, archetype_name TEXT,
            dominant_nmf_topic INTEGER, dominant_nmf_weight REAL
        );
        CREATE TABLE work_linguistics (
            work_id INTEGER PRIMARY KEY, zlib_ratio REAL, sent_mean REAL, sent_p50 REAL, sent_p90 REAL,
            sent_cv REAL, lag1_autocorr REAL, rhythm_snap_rate REAL, clauses_per_sent REAL,
            para_tiny_share REAL, para_short_share REAL, para_mid_share REAL, para_long_share REAL,
            para_xlong_share REAL, avg_dlg_len REAL, short_dlg_share REAL, long_dlg_share REAL,
            dlg_bare_ratio REAL, dlg_action_ratio REAL, dlg_tag_ratio REAL, dlg_inline_ratio REAL,
            simile_per_k REAL, paren_aside_per_k REAL, dash_cut_per_k REAL, rhet_q_per_k REAL,
            hedging_per_k REAL, neg_contrast_per_k REAL, state_D REAL, state_A REAL, state_I REAL,
            state_S REAL, state_E REAL, opening_hook TEXT, pos_n REAL, pos_v REAL, pos_a REAL,
            pos_d REAL, pos_r REAL, pos_c REAL, pos_u REAL, pos_o REAL, pos_e REAL, pos_il REAL,
            pos_t REAL, pos_sf REAL, v_n_ratio REAL, a_v_ratio REAL, d_v_ratio REAL, content_ratio REAL,
            trans_json TEXT
        );
        CREATE TABLE archetype_inner_contrast (
            archetype_id INTEGER PRIMARY KEY, name TEXT, elite_n INTEGER, rest_n INTEGER, metrics_json TEXT
        );
        CREATE TABLE pos_lexicon_contrast (
            scope TEXT, slot TEXT, direction TEXT, rank INTEGER, word TEXT,
            z_score REAL, rate_a_10k REAL, rate_b_10k REAL, df_a INTEGER, df_b INTEGER
        );
        CREATE TABLE collocation_contrast (
            scope TEXT, col_type TEXT, direction TEXT, rank INTEGER, phrase TEXT,
            z_score REAL, rate_a_10k REAL, rate_b_10k REAL, df_a INTEGER, df_b INTEGER
        );
        CREATE TABLE discourse_markov (scope TEXT, subset TEXT, matrix_json TEXT);
        CREATE TABLE opening_hooks (
            hook TEXT PRIMARY KEY, all_cnt INTEGER, all_pct REAL, elite_cnt INTEGER,
            elite_pct REAL, rest_pct REAL, elite_rate_pct REAL, avg_bgm_score_v15 REAL, scored_v15_cnt INTEGER
        );
        """
    )

    smp = sqlite3.connect(smp_db)
    smp.execute("CREATE TABLE works_raw (work_id INTEGER PRIMARY KEY, sample_text TEXT)")

    # 生成 84 部全代称虚拟作品（覆盖 12 赛道 × 7 原型，每组含精华与去精华）
    wid = 1
    for ci, cat in enumerate(CATEGORIES):
        for a in DEMO_ARCHETYPES:
            aid, aname, _, abgm, _, adlg, apov, asent, acv, aex, ael, az, amattr, along, ashort, asd, asa, asi, ass, ase = a
            is_el = 1 if (wid % 2 == 1) else 0
            title = f"Demo_Work_{cat['id']}_A{aid}"
            score = round(abgm + (0.6 if is_el else -0.8), 1)
            subtype = "S_殿堂共识" if (is_el and wid % 4 == 1) else ("A2_争议高赞" if is_el else "C_低口碑平庸")
            cc.execute(
                "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (wid, title, "[]", cat["id"], cat["name"], 350000, score, score, 120 if is_el else 25,
                 f"Demo_Author_{(wid % 9) + 1}", "校园/群像", "第一人称" if apov > 0.5 else "第三人称",
                 apov, adlg, aex, 4.5, ael, DEMO_EXCERPT, is_el),
            )
            cc.execute(
                "INSERT INTO work_quality VALUES (?,?,?,?,?,?,?,?,?)",
                (wid, "S" if is_el else "C", subtype, is_el, 22.0 if is_el else 14.0, amattr + (0.01 if is_el else -0.01),
                 0.2 if is_el else 0.9, 0, 0.05),
            )
            sc.execute("INSERT INTO work_archetypes VALUES (?,?,?,?,?)", (wid, aid, aname, 0, 0.5))
            sc.execute(
                "INSERT INTO work_linguistics VALUES (" + ",".join(["?"] * 50) + ")",
                (wid, az + rng.normal(0, 0.004), asent + rng.normal(0, 1.0), asent - 2, asent + 16,
                 acv + rng.normal(0, 0.02), 0.13, 0.07, 2.0, 0.25, ashort, 0.25, along, 0.02,
                 18.0, 0.36, 0.09, 0.18, 0.56, 0.09, 0.14, 1.7, 0.5, 2.0, 0.9, 1.9, 4.6,
                 asd, asa, asi, ass, ase, "独白/内省切入" if is_el else "对话直入",
                 0.22, 0.23, 0.045, 0.086, 0.094, 0.044, 0.07, 0.0015, 0.005, 0.02, 0.013, 0.028,
                 1.05, 0.20, 0.37, 0.56, "[[10,10,1,1,0],[5,15,2,1,0],[1,4,1,0,0],[1,3,1,1,0],[0,2,1,0,1]]"),
            )
            smp.execute("INSERT INTO works_raw VALUES (?,?)", (wid, f"【{title} 合成演示例文】\n" + DEMO_EXCERPT))
            wid += 1

    # 填充 7 大无监督原型与内部对照
    for a in DEMO_ARCHETYPES:
        aid, aname, sig, abgm, erate, adlg, apov, asent, acv, aex, ael, az, amattr, along, ashort, asd, asa, asi, ass, ase = a
        z_prof = {
            "dialogue_ratio": round((adlg - 0.29) / 0.10, 2),
            "pov_first_ratio": round((apov - 0.43) / 0.25, 2),
            "sent_mean": round((asent - 22.5) / 3.0, 2),
            "excl_per_k": round((aex - 4.2) / 2.5, 2),
            "state_I": round((asi - 0.04) / 0.03, 2),
            "state_S": round((ass - 0.024) / 0.012, 2),
            "state_E": round((ase - 0.012) / 0.015, 2),
            "para_long_share": round((along - 0.07) / 0.05, 2),
        }
        sc.execute(
            "INSERT INTO style_archetypes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (aid, aname, sig, 12, 6, erate, abgm, json.dumps([["校园恋爱与青春喜剧", 4]], ensure_ascii=False),
             json.dumps([f"Demo_Work_romcom_A{aid}({abgm})"], ensure_ascii=False),
             json.dumps({"dialogue_pct": round(adlg * 100, 1), "pov1_pct": round(apov * 100, 1)}, ensure_ascii=False),
             json.dumps(z_prof, ensure_ascii=False)),
        )
        sc.execute(
            "INSERT INTO archetype_inner_contrast VALUES (?,?,?,?,?)",
            (aid, aname, 6, 6, json.dumps([
                {"key": "para_long_share", "label": "长段占比(%)", "elite": round(along * 100 + 1.5, 1), "rest": round(along * 100, 1), "d": 0.38},
                {"key": "excl_per_k", "label": "感叹号(/千字)", "elite": round(aex * 0.85, 2), "rest": round(aex * 1.15, 2), "d": -0.30},
            ], ensure_ascii=False)),
        )

    # 填充代表性交叉验证指标、开篇钩子、马尔可夫矩阵与词性词库
    sc.execute(
        "INSERT INTO metric_cross_validation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("excl_per_k", "感叹号密度(/千字)", "标点张力", 3.19, 4.46, 4.24, -28.5, -0.36, -0.31, "0+/12-", 12, -0.49, -0.15, 0.0, "UNIVERSAL_铁律",
         json.dumps({"S_殿堂共识": 2.6, "A2_争议高赞": 3.5, "C_低口碑平庸": 4.8}, ensure_ascii=False)),
    )
    for hk, ep, rp, er, bgm in [
        ("独白/内省切入", 9.0, 4.5, 29.9, 7.08),
        ("动作/事件直入", 67.2, 66.6, 17.8, 6.81),
        ("景物/氛围切入", 12.2, 12.3, 17.5, 6.88),
        ("对话直入", 10.8, 14.2, 14.0, 6.54),
        ("设定/背景切入", 0.8, 2.4, 6.4, 6.95),
    ]:
        sc.execute("INSERT INTO opening_hooks VALUES (?,?,?,?,?,?,?,?,?)", (hk, 20, 20.0, 10, ep, rp, er, bgm, 15))

    mat_e = [[0.47, 0.48, 0.03, 0.017, 0.003], [0.28, 0.63, 0.048, 0.028, 0.014],
             [0.24, 0.62, 0.10, 0.025, 0.015], [0.24, 0.59, 0.046, 0.113, 0.011], [0.17, 0.66, 0.055, 0.029, 0.086]]
    mat_r = [[0.46, 0.49, 0.024, 0.015, 0.004], [0.31, 0.62, 0.035, 0.025, 0.012],
             [0.29, 0.60, 0.077, 0.021, 0.010], [0.26, 0.60, 0.031, 0.103, 0.012], [0.19, 0.66, 0.039, 0.023, 0.087]]
    sc.execute("INSERT INTO discourse_markov VALUES (?,?,?)", ("global", "elite", json.dumps(mat_e)))
    sc.execute("INSERT INTO discourse_markov VALUES (?,?,?)", ("global", "rest", json.dumps(mat_r)))

    demo_dc_e = ["或是", "终究", "或许", "并非", "毫不", "即使", "再也", "同样", "偶尔", "顶多"]
    demo_dc_r = ["急忙", "此时", "果然", "不仅", "顿时", "再次", "快点", "不禁", "而且", "突然"]
    for idx, w in enumerate(demo_dc_e, 1):
        sc.execute("INSERT INTO pos_lexicon_contrast VALUES (?,?,?,?,?,?,?,?,?,?)", ("within_genre_meta", "dc", "elite", idx, w, 6.0 - idx * 0.2, 8.0, 5.0, 10, 50))
    for idx, w in enumerate(demo_dc_r, 1):
        sc.execute("INSERT INTO pos_lexicon_contrast VALUES (?,?,?,?,?,?,?,?,?,?)", ("within_genre_meta", "dc", "rest", idx, w, -6.0 + idx * 0.2, 4.0, 9.0, 10, 120))
    for idx, ph in enumerate(["非常+抱歉", "失去+意识", "眯起+眼睛", "轻轻+摇头", "完成+任务"], 1):
        sc.execute("INSERT INTO collocation_contrast VALUES (?,?,?,?,?,?,?,?,?,?)", ("within_genre_meta", "adv", "rest", idx, ph, -5.0 + idx * 0.3, 1.0, 4.0, 8, 90))

    cc.commit(); cc.close()
    sc.commit(); sc.close()
    smp.commit(); smp.close()

    # 3. 合成轻量 32 维词向量（包含测试所需全部核心概念及精华/去精分化近邻）
    el_words: List[str] = ["愤怒", "情绪", "内心", "压抑", "绝望", "不满", "沉默", "开口", "尴尬", "回应",
                           "微笑", "笑容", "眼神", "神情", "光芒", "月光", "夜空", "光线", "朦胧",
                           "黑暗", "漆黑", "微弱", "视野", "魔法", "魔术", "精灵", "施展", "凝视", "注视", "奔跑", "温柔", "恐惧", "悲伤", "记忆", "孤独", "战斗", "秘密"]
    re_words: List[str] = ["愤怒", "怒火", "怒气", "发泄", "焦躁", "憎恶", "沉默", "小声", "低声", "不知所措",
                           "微笑", "笑脸", "微微一笑", "腼腆", "嘴角", "光芒", "闪耀着", "耀眼", "青白色",
                           "黑暗", "笼罩", "黑夜", "魔法", "魔导", "属性", "技能", "强化", "凝视", "紧盯", "奔跑", "温柔", "恐惧", "悲伤", "记忆", "孤独", "战斗", "秘密"]

    def _synth_emb(vocab: List[str], seed: int) -> np.ndarray:
        g = np.random.default_rng(seed)
        E = g.normal(0, 1, size=(len(vocab), 32)).astype(np.float32)
        # 让语义同组词在向量空间靠近
        groups = [(0, 6), (6, 10), (10, 14), (14, 19), (19, 23), (23, 27)]
        for a, b in groups:
            if b <= len(vocab):
                base = g.normal(0, 1, size=(32,)).astype(np.float32)
                for j in range(a, b):
                    E[j] = base * 2.5 + g.normal(0, 0.35, size=(32,)).astype(np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        return E

    e_el = _synth_emb(el_words, 101)
    e_re = _synth_emb(re_words, 202)
    all_words = list(dict.fromkeys(el_words + re_words))
    e_all = _synth_emb(all_words, 303)
    np.savez_compressed(
        os.path.join(meta_dir, "ln_embeddings.npz"),
        vocab_all=np.array(all_words), emb_all=e_all,
        vocab_elite=np.array(el_words), emb_elite=e_el,
        vocab_rest=np.array(re_words), emb_rest=e_re,
    )

    # 4. 拷贝示范裁决配置
    ex_dec = os.path.join(_ROOT, "config_examples", "mcp_style_decision.example.json")
    with open(ex_dec, encoding="utf-8") as f:
        dec_obj = json.load(f)
    with open(os.path.join(sem_dir, "mcp_style_decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec_obj, f, ensure_ascii=False, indent=2)

    return out_root


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_ROOT, "demo_data")
    res = generate_demo_fixture(target)
    print(f"已生成零版权合成演示数据集: {res}")
