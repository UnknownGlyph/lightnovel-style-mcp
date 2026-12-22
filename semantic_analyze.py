# -*- coding: utf-8 -*-
"""
多维度语义分析阶段 2：多视角防循环论证语义分析引擎 (semantic_analyze.py)

四个正交分析视角（杜绝单一标签与词典自证循环）：
- 视角 1：外部锚点宏观三套对照（Bangumi 五通道精华 665 vs 去精华 3,112 vs 整体 3,777）
- 视角 2：控制题材变量后的【同赛道内 Stratified Meta-d】+ 12 赛道同向胜出检验
          自动区分「普适黄金铁律 (UNIVERSAL)」「风格分叉项 (STYLE-FORK)」「题材混淆假象 (CONFOUNDED)」
- 视角 3：完全无监督（零 Bangumi 参与）的 24 维 NMF 语义场 + 100 维 PPMI-SVD 轻小说双语料词向量
          + 纯语言形式无监督 K-Means 文风原型聚类 (Style Archetypes)
- 视角 4：分 6 词性槽 (v/a/n/dc/oe/il) 与 3 类句法强搭配 (v+n / a/d+v / a+n) 的跨书 Log-Odds 词库，
          及话语 5 态 5x5 马尔可夫转移矩阵与开篇前 800 字钩子分析

输出：
- ./data\metadata\semantic.db (完整多维语义库，供下一阶段 MCP 直接毫秒级查询)
- ./data\metadata\ln_embeddings.npz (100 维轻小说专属词向量：全库 + 精华 + 去精华)
- ./data\semantic\semantic_summary.json (完整结构化汇总，供裁决台与报告使用)
"""

import collections
import json
import math
import os
import pickle
import sqlite3
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy import sparse, stats
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler

from common import OUTPUT_ROOT_DEFAULT

STATES = ("D", "A", "I", "S", "E")

# 词向量对照的 16 个高频核心写作概念词
PROBE_CONCEPTS = [
    "微笑", "愤怒", "恐惧", "开心", "悲伤", "凝视", "奔跑", "光芒",
    "黑暗", "沉默", "魔法", "记忆", "孤独", "温柔", "战斗", "秘密",
]

# 50+ 项纯语言学指标定义: (field, label, group, scale)
METRIC_SPECS: List[Tuple[str, str, str, float]] = [
    # 信息密度与复杂度
    ("zlib_ratio", "等长6000字zlib物理信息熵", "信息与词汇", 100.0),
    ("mattr_500", "MATTR 500词词汇丰富度", "信息与词汇", 1.0),
    ("content_ratio", "实词占比(n+v+a+t+sf+il)", "词性结构", 100.0),
    ("v_n_ratio", "动名比 V/N (动态推进感)", "词性结构", 1.0),
    ("a_v_ratio", "形动比 A/V (修饰华丽度)", "词性结构", 1.0),
    ("d_v_ratio", "副动比 D/V (副词负担度)", "词性结构", 1.0),
    ("pos_n", "名词占比 (n)", "词性结构", 100.0),
    ("pos_v", "动词占比 (v)", "词性结构", 100.0),
    ("pos_a", "形容词占比 (a)", "词性结构", 100.0),
    ("pos_d", "副词占比 (d)", "词性结构", 100.0),
    ("pos_r", "代词占比 (r)", "词性结构", 100.0),
    ("pos_c", "连词占比 (c)", "词性结构", 100.0),
    ("pos_o", "拟声词占比 (o)", "词性结构", 100.0),
    ("pos_e", "叹词占比 (e)", "词性结构", 100.0),
    ("pos_il", "成语/习语占比 (i/l)", "词性结构", 100.0),
    ("pos_t", "时间词占比 (t)", "词性结构", 100.0),
    ("pos_sf", "处所方位词占比 (s/f)", "词性结构", 100.0),
    # 句法与节奏动态
    ("sent_mean", "平均句长(字)", "句法节奏", 1.0),
    ("sent_p50", "句长中位数 P50(字)", "句法节奏", 1.0),
    ("sent_p90", "长句尾端 P90(字)", "句法节奏", 1.0),
    ("sent_cv", "句长变异系数 CV", "句法节奏", 1.0),
    ("lag1_autocorr", "相邻句长一阶自相关 Lag1", "句法节奏", 1.0),
    ("rhythm_snap_rate", "长短句骤切率(≥32↔≤10字)", "句法节奏", 100.0),
    ("clauses_per_sent", "每句平均分句数", "句法节奏", 1.0),
    ("para_tiny_share", "超短段(≤15字)占比", "段落结构", 100.0),
    ("para_short_share", "短段(16-35字)占比", "段落结构", 100.0),
    ("para_mid_share", "中段(36-80字)占比", "段落结构", 100.0),
    ("para_long_share", "长段(81-160字)占比", "段落结构", 100.0),
    ("para_xlong_share", "超长段(>160字)占比", "段落结构", 100.0),
    # 对话、引导与标点克制度
    ("dialogue_ratio", "对话字符总占比", "对话与引导", 100.0),
    ("avg_dlg_len", "平均单句台词长度(字)", "对话与引导", 1.0),
    ("short_dlg_share", "超短台词(≤8字)占比", "对话与引导", 100.0),
    ("long_dlg_share", "长台词(≥45字)占比", "对话与引导", 100.0),
    ("dlg_bare_ratio", "纯连环对话(零穿插)占比", "对话与引导", 100.0),
    ("dlg_action_ratio", "无标签动作带对话占比", "对话与引导", 100.0),
    ("dlg_tag_ratio", "显式标签(说道等)对话占比", "对话与引导", 100.0),
    ("dlg_inline_ratio", "段内动作混合对话占比", "对话与引导", 100.0),
    ("pov_first_ratio", "叙述第一人称代词比", "叙事视角", 100.0),
    ("excl_per_k", "感叹号密度(/千字)", "标点张力", 1.0),
    ("quest_per_k", "问号密度(/千字)", "标点张力", 1.0),
    ("ellipsis_per_k", "省略号密度(/千字)", "标点张力", 1.0),
    ("dash_cut_per_k", "破折号截断密度(/千字)", "标点张力", 1.0),
    ("punct_spam_per_k", "连续情绪标点刷屏(/千字)", "标点张力", 1.0),
    # 修辞构式
    ("simile_per_k", "明喻/比喻构式(/千字叙述)", "修辞构式", 1.0),
    ("paren_aside_per_k", "括号心理吐槽(/千字)", "修辞构式", 1.0),
    ("rhet_q_per_k", "旁白反问/吐槽构式(/千字)", "修辞构式", 1.0),
    ("hedging_per_k", "模糊/弱化语气(/千字叙述)", "修辞构式", 1.0),
    ("neg_contrast_per_k", "转折让步逻辑张力(/千字)", "修辞构式", 1.0),
    # 话语 5 态
    ("state_D", "话语态 D: 对话段占比", "话语功能5态", 100.0),
    ("state_A", "话语态 A: 动作推进段占比", "话语功能5态", 100.0),
    ("state_I", "话语态 I: 心理内省段占比", "话语功能5态", 100.0),
    ("state_S", "话语态 S: 景物氛围段占比", "话语功能5态", 100.0),
    ("state_E", "话语态 E: 设定说明段占比", "话语功能5态", 100.0),
    # 转移特征（动态派生）
    ("p_D_to_D", "转移 P(对话→连续对话)", "话语转移节奏", 100.0),
    ("p_D_to_A", "转移 P(对话→动作打断)", "话语转移节奏", 100.0),
    ("p_D_to_I", "转移 P(对话→内心反应)", "话语转移节奏", 100.0),
    ("p_A_to_I", "转移 P(动作→心理内省)", "话语转移节奏", 100.0),
    ("p_I_to_D", "转移 P(心理→切入对话)", "话语转移节奏", 100.0),
]

# 无监督文风原型聚类的纯形式特征（零题材词、零 Bangumi 分数！）
ARCHETYPE_FEATURES = [
    "zlib_ratio", "mattr_500", "v_n_ratio", "a_v_ratio", "d_v_ratio", "content_ratio",
    "pos_o", "pos_e", "pos_il", "sent_mean", "sent_cv", "lag1_autocorr",
    "rhythm_snap_rate", "clauses_per_sent", "para_tiny_share", "para_mid_share",
    "para_long_share", "dialogue_ratio", "avg_dlg_len", "dlg_bare_ratio",
    "dlg_action_ratio", "dlg_tag_ratio", "pov_first_ratio", "excl_per_k",
    "ellipsis_per_k", "dash_cut_per_k", "simile_per_k", "rhet_q_per_k",
    "hedging_per_k", "neg_contrast_per_k", "state_D", "state_A", "state_I", "state_S", "state_E",
]


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 1e-9 else 0.0


def log_odds_z(
    c_a: Dict[str, float],
    c_b: Dict[str, float],
    c_bg: Dict[str, float],
    df_a: Dict[str, int],
    df_b: Dict[str, int],
    min_df_a: int,
    min_df_b: int,
    prior_scale: float = 0.025,
) -> Tuple[List[tuple], List[tuple]]:
    na = sum(c_a.values())
    nb = sum(c_b.values())
    nbg = sum(c_bg.values())
    if na < 50 or nb < 50 or nbg < 50:
        return [], []
    ascale = max(1.0, (na + nb) * prior_scale) / nbg
    alpha0 = sum(v * ascale for v in c_bg.values())
    pos, neg = [], []
    for w in set(c_a.keys()) | set(c_b.keys()):
        da, db = df_a.get(w, 0), df_b.get(w, 0)
        if da < min_df_a and db < min_df_b:
            continue
        ya, yb = c_a.get(w, 0.0), c_b.get(w, 0.0)
        aw = max(0.05, c_bg.get(w, 0.0) * ascale)
        num_a = ya + aw
        den_a = max(1e-6, na + alpha0 - num_a)
        num_b = yb + aw
        den_b = max(1e-6, nb + alpha0 - num_b)
        delta = math.log(num_a / den_a) - math.log(num_b / den_b)
        z = delta / math.sqrt(1.0 / num_a + 1.0 / num_b)
        ra = ya * 10000.0 / na
        rb = yb * 10000.0 / nb
        if z > 0 and da >= min_df_a:
            pos.append((w, round(z, 3), round(ra, 3), round(rb, 3), da, db))
        elif z < 0 and db >= min_df_b:
            neg.append((w, round(z, 3), round(ra, 3), round(rb, 3), da, db))
    pos.sort(key=lambda x: x[1], reverse=True)
    neg.sort(key=lambda x: x[1])
    return pos, neg


def train_ppmi_svd_embeddings(
    streams: List[List[str]],
    min_count: int = 40,
    max_vocab: int = 8000,
    window: int = 5,
    dim: int = 100,
) -> Tuple[List[str], np.ndarray]:
    """训练轻量中文轻小说 PPMI + TruncatedSVD 词向量 (L2 归一化)。"""
    wc = collections.Counter()
    for st in streams:
        wc.update(st)
    vocab = [w for w, c in wc.most_common(max_vocab) if c >= min_count]
    v2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    if V < 200:
        return vocab, np.zeros((V, min(dim, max(V - 1, 1))), dtype=np.float32)

    cooc: Dict[Tuple[int, int], float] = collections.defaultdict(float)
    for st in streams:
        ids = [v2i[w] for w in st if w in v2i]
        L = len(ids)
        for i in range(L):
            wi = ids[i]
            end = min(L, i + window + 1)
            for j in range(i + 1, end):
                wj = ids[j]
                if wi == wj:
                    continue
                wt = 1.0 / (j - i)
                cooc[(wi, wj)] += wt
                cooc[(wj, wi)] += wt

    rows_i, cols_j, vals = [], [], []
    row_sum = np.zeros(V, dtype=np.float64)
    total = 0.0
    for (i, j), v in cooc.items():
        row_sum[i] += v
        total += v
    if total <= 0:
        return vocab, np.zeros((V, dim), dtype=np.float32)

    shift = math.log(1.4)
    for (i, j), v in cooc.items():
        pmi = math.log((v * total) / (row_sum[i] * row_sum[j] + 1e-12)) - shift
        if pmi > 0.0:
            rows_i.append(i)
            cols_j.append(j)
            vals.append(pmi)

    M = sparse.csr_matrix((vals, (rows_i, cols_j)), shape=(V, V), dtype=np.float32)
    actual_dim = min(dim, V - 2)
    svd = TruncatedSVD(n_components=actual_dim, random_state=42)
    emb = svd.fit_transform(M).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)
    return vocab, emb


def nearest_neighbors(word: str, vocab: List[str], v2i: Dict[str, int], emb: np.ndarray, topk: int = 10) -> List[Tuple[str, float]]:
    if word not in v2i or emb.shape[0] == 0:
        return []
    idx = v2i[word]
    sims = emb @ emb[idx]
    sims[idx] = -2.0
    top_ids = np.argpartition(sims, -topk)[-topk:]
    top_ids = top_ids[np.argsort(sims[top_ids])[::-1]]
    return [(vocab[i], round(float(sims[i]), 3)) for i in top_ids]


def auto_name_archetype(center_z: Dict[str, float]) -> Tuple[str, str]:
    """根据聚类质心的标准化语言学特征自动生成无歧义可读中文原型名与特征指纹（零主观先验）。"""
    d_rat = center_z.get("dialogue_ratio", 0)
    pov1 = center_z.get("pov_first_ratio", 0)
    sent_m = center_z.get("sent_mean", 0)
    excl = center_z.get("excl_per_k", 0)
    pos_o = center_z.get("pos_o", 0)
    st_i = center_z.get("state_I", 0)
    st_s = center_z.get("state_S", 0)
    st_e = center_z.get("state_E", 0)
    st_d = center_z.get("state_D", 0)
    vn = center_z.get("v_n_ratio", 0)
    z_ent = center_z.get("zlib_ratio", 0)
    dl_bare = center_z.get("dlg_bare_ratio", 0)
    cnt_r = center_z.get("content_ratio", 0)
    p_long = center_z.get("para_long_share", 0)

    ranked = sorted(center_z.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

    if d_rat <= -1.5 and st_d <= -1.5:
        name = "纯叙述独白/文学散文流"
    elif st_e >= 1.0 or (sent_m >= 1.0 and p_long >= 1.0):
        name = "长句精密叙事/史诗设定流"
    elif st_i >= 0.8 and pov1 >= 0.4 and excl <= -0.2:
        name = "第一人称心理内省/文学轻小说流"
    elif pos_o >= 0.9 and excl >= 0.9:
        name = "高能吐槽/喜剧演艺张力流"
    elif st_d >= 0.8 and dl_bare >= 0.8:
        name = "高密辩论/寓言连环对白流"
    elif vn >= 0.5 and sent_m <= -0.4 and z_ent <= -0.4:
        name = "极速短句白描/轻快推进流"
    elif cnt_r >= 0.4 and pov1 <= -0.3:
        name = "高密实词均衡/群像叙事流"
    elif st_s >= 0.6:
        name = "意象景物抒情流"
    else:
        name = "均衡综合标准流"

    feat_cn = {
        "dialogue_ratio": "对话占比", "pov_first_ratio": "第一人称", "sent_mean": "句长",
        "excl_per_k": "感叹号", "ellipsis_per_k": "省略号", "rhet_q_per_k": "旁白反问吐槽",
        "state_I": "心理独白段", "state_S": "景物氛围段", "state_E": "设定说明段",
        "state_A": "动作推进段", "state_D": "对话段", "zlib_ratio": "信息熵",
        "mattr_500": "词汇丰富度", "v_n_ratio": "动名比", "a_v_ratio": "形动比",
        "d_v_ratio": "副动比", "simile_per_k": "比喻构式", "dlg_bare_ratio": "连环纯对话",
        "dlg_action_ratio": "动作带对话", "dlg_tag_ratio": "显式对话标签",
        "para_tiny_share": "超短段", "para_long_share": "长段", "rhythm_snap_rate": "长短骤切",
        "clauses_per_sent": "分句复杂度", "hedging_per_k": "模糊语气", "neg_contrast_per_k": "转折张力",
        "dash_cut_per_k": "破折号截断", "avg_dlg_len": "台词长度", "pos_o": "拟声词", "pos_e": "叹词",
        "pos_il": "四字习语", "content_ratio": "实词占比", "sent_cv": "句长起伏", "lag1_autocorr": "句长惯性",
    }
    desc = "、".join(f"{feat_cn.get(k, k)}({'高' if v > 0 else '低'}{v:+.2f}σ)" for k, v in ranked)
    return name, desc


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    sem_dir = os.path.join(out_root, "semantic")
    os.makedirs(sem_dir, exist_ok=True)

    cat_db = os.path.join(meta_dir, "catalog.db")
    sem_db = os.path.join(meta_dir, "semantic.db")
    raw_pkl = os.path.join(meta_dir, "semantic_raw.pkl")

    t0 = time.time()
    print("[1/6] 加载 catalog.db 与 semantic_raw.pkl...")
    cconn = sqlite3.connect(cat_db)
    cconn.row_factory = sqlite3.Row
    cat_rows = cconn.execute(
        """
        SELECT w.work_id, w.primary_title, w.category_id, w.category_name, w.category_folder,
               w.est_total_chars, w.pov, w.pov_first_ratio, w.dialogue_ratio,
               w.excl_per_k, w.quest_per_k, w.ellipsis_per_k, w.short_para_ratio,
               w.bgm_id, w.bgm_score, w.bgm_bayes, w.bgm_votes, w.bgm_rank,
               w.bgm_drop_rate, w.bgm_author, w.tags_text,
               q.quality_tier, q.elite_subtype, q.is_elite, q.craft_score,
               q.mattr_500, q.bloat_per_k, q.sensory_per_k, q.punct_spam_per_k,
               q.bgm_no_hate_score, q.bgm_score_std, q.bgm_high_count,
               q.is_mtl, q.script_line_ratio, q.official_edition
        FROM works w
        JOIN work_quality q ON w.work_id = q.work_id
        ORDER BY w.work_id
        """
    ).fetchall()
    cats_meta = [dict(r) for r in cconn.execute("SELECT category_id, folder, name, short_name FROM categories ORDER BY folder").fetchall()]
    cconn.close()

    with open(raw_pkl, "rb") as f:
        raw_list = pickle.load(f)
    assert len(raw_list) == len(cat_rows), "作品数量不匹配"
    n = len(cat_rows)

    # 合并每部作品的完整字段字典 + 派生关键马尔可夫转移概率
    records: List[dict] = []
    trans_all = np.zeros((n, 5, 5), dtype=np.int32)
    for i, (cr, rr) in enumerate(zip(cat_rows, raw_list)):
        d = dict(cr)
        d.update(rr["metrics"])
        tm = rr["trans"]
        trans_all[i] = tm
        # 派生单个作品的 5 个关键转移条件概率
        d_row = tm[0].sum()
        a_row = tm[1].sum()
        i_row = tm[2].sum()
        d["p_D_to_D"] = (tm[0, 0] / d_row) if d_row >= 5 else d["state_D"]
        d["p_D_to_A"] = (tm[0, 1] / d_row) if d_row >= 5 else d["state_A"]
        d["p_D_to_I"] = (tm[0, 2] / d_row) if d_row >= 5 else d["state_I"]
        d["p_A_to_I"] = (tm[1, 2] / a_row) if a_row >= 5 else d["state_I"]
        d["p_I_to_D"] = (tm[2, 0] / i_row) if i_row >= 5 else d["state_D"]
        records.append(d)

    elite_mask = np.array([r["is_elite"] == 1 for r in records])
    rest_mask = ~elite_mask
    cat_arr = np.array([r["category_id"] for r in records])
    sub_arr = np.array([r["elite_subtype"] for r in records])
    clean_mask = np.array([r["is_mtl"] == 0 and r["script_line_ratio"] < 0.22 for r in records])
    hi77_mask = clean_mask & np.array([r["bgm_votes"] >= 30 and r["bgm_score"] >= 7.7 for r in records])
    lo62_mask = clean_mask & np.array([r["bgm_votes"] >= 15 and 0 < r["bgm_score"] < 6.2 for r in records])
    a2_mask = (sub_arr == "A2_争议高赞")
    c_low_mask = (sub_arr == "C_低口碑平庸")

    # =====================================================================
    # 视角 1 & 2：全指标宏观三套对照 + 12 赛道内控制变量 Stratified Meta-d 交叉验证
    # =====================================================================
    print("[2/6] 视角 1 & 2：计算 58 项语言学指标的宏观对照 + 12 赛道控制变量 Meta-d 交叉验证...")
    metric_cv_rows = []
    per_cat_ling = {c["category_id"]: {} for c in cats_meta}

    for key, label, grp, scale in METRIC_SPECS:
        vals = np.array([float(r[key]) * scale for r in records], dtype=np.float64)
        ve, vr, va = vals[elite_mask], vals[rest_mask], vals
        me, mr, ma = float(np.mean(ve)), float(np.mean(vr)), float(np.mean(va))
        rel_pct = ((me - mr) / mr * 100.0) if abs(mr) > 1e-6 else 0.0
        global_d = cohens_d(ve, vr)
        _, pval = stats.ttest_ind(ve, vr, equal_var=False)

        # 关键对照视角：12 赛道内部 Stratified Meta-d（彻底剔除题材比例混淆！）
        cat_ds = []
        cat_ws = []
        pos_cats = 0
        neg_cats = 0
        for cm in cats_meta:
            cid = cm["category_id"]
            cmask = (cat_arr == cid)
            c_e = vals[cmask & elite_mask]
            c_r = vals[cmask & rest_mask]
            if len(c_e) >= 5 and len(c_r) >= 5:
                cd = cohens_d(c_e, c_r)
                w_n = (len(c_e) * len(c_r)) / (len(c_e) + len(c_r))
                cat_ds.append(cd)
                cat_ws.append(w_n)
                if cd > 0.01:
                    pos_cats += 1
                elif cd < -0.01:
                    neg_cats += 1
                if key in ("zlib_ratio", "mattr_500", "v_n_ratio", "a_v_ratio", "sent_mean", "sent_cv",
                           "rhythm_snap_rate", "dialogue_ratio", "avg_dlg_len", "dlg_action_ratio",
                           "excl_per_k", "ellipsis_per_k", "simile_per_k", "rhet_q_per_k",
                           "state_D", "state_A", "state_I", "state_S", "state_E", "p_D_to_D"):
                    per_cat_ling[cid][key] = {
                        "elite": round(float(np.mean(c_e)), 3),
                        "rest": round(float(np.mean(c_r)), 3),
                        "all": round(float(np.mean(vals[cmask])), 3),
                        "d": round(cd, 3),
                    }
        meta_d = float(np.average(cat_ds, weights=cat_ws)) if cat_ws else 0.0
        same_dir_cats = max(pos_cats, neg_cats)
        meta_sign = 1 if meta_d >= 0 else -1

        # 两个补充独立对照：BGM≥7.7 vs <6.2；A2争议高赞(高争议高赞样本) vs 真平庸低分C
        d_bgm_ext = cohens_d(vals[hi77_mask], vals[lo62_mask])
        d_a2_vs_c = cohens_d(vals[a2_mask], vals[c_low_mask])

        # 自动五级防循环定性判决（联合 4 组独立视角：全局、12 赛道 Meta-d、BGM≥7.7 vs <6.2、A2 争议高赞 vs C 低分）
        b_sign = 1 if d_bgm_ext >= 0 else -1
        if abs(meta_d) >= 0.12 and same_dir_cats >= 9 and (d_bgm_ext * meta_sign > 0.08) and (d_a2_vs_c * meta_sign > 0.05):
            verdict = "UNIVERSAL_铁律"
        elif (abs(global_d) >= 0.12 and abs(meta_d) < abs(global_d) * 0.65) or (abs(global_d - meta_d) >= 0.09 and abs(meta_d) < abs(global_d)):
            verdict = "CONFOUNDED_题材混淆"
        elif (abs(meta_d) >= 0.09 and (d_bgm_ext * meta_sign < -0.05 or d_a2_vs_c * meta_sign < -0.05)) or (abs(d_bgm_ext) >= 0.18 and d_a2_vs_c * b_sign < -0.08):
            verdict = "STYLE_FORK_风格分叉"
        elif abs(d_bgm_ext) >= 0.18 and (d_a2_vs_c * b_sign >= 0.10):
            verdict = "TOP_TIER_顶尖进阶"
        elif abs(meta_d) >= 0.08 and same_dir_cats >= 8:
            verdict = "MODERATE_温和相关"
        else:
            verdict = "NEUTRAL_中性自由项"

        sub_means = {
            st: round(float(np.mean(vals[sub_arr == st])), 3) if np.any(sub_arr == st) else 0.0
            for st in ("S_殿堂共识", "A1_稳定高分", "A2_争议高赞", "A3_名家作者", "B_中等口碑", "C_低口碑平庸")
        }
        metric_cv_rows.append({
            "key": key, "label": label, "group": grp,
            "elite": round(me, 3), "rest": round(mr, 3), "all": round(ma, 3),
            "rel_pct": round(rel_pct, 2),
            "global_d": round(global_d, 3),
            "meta_d_within_genre": round(meta_d, 3),
            "wins_of_12": f"{pos_cats}+/{neg_cats}-",
            "same_dir_cats": same_dir_cats,
            "d_bgm_77_vs_62": round(d_bgm_ext, 3),
            "d_a2_vs_c": round(d_a2_vs_c, 3),
            "p_value": float(pval),
            "verdict": verdict,
            "sub_means": sub_means,
        })

    # 汇总全局与分赛道 5x5 马尔可夫转移概率矩阵
    def norm_markov(mats: np.ndarray) -> List[List[float]]:
        s = mats.sum(axis=0).astype(np.float64)
        rs = np.maximum(s.sum(axis=1, keepdims=True), 1.0)
        return np.round(s / rs, 4).tolist()

    markov_summary = {
        "global": {
            "elite": norm_markov(trans_all[elite_mask]),
            "rest": norm_markov(trans_all[rest_mask]),
            "all": norm_markov(trans_all),
            "A2_争议高赞": norm_markov(trans_all[a2_mask]),
            "S_殿堂共识": norm_markov(trans_all[sub_arr == "S_殿堂共识"]),
        },
        "per_category": {},
    }
    for cm in cats_meta:
        cid = cm["category_id"]
        cmask = (cat_arr == cid)
        markov_summary["per_category"][cid] = {
            "elite": norm_markov(trans_all[cmask & elite_mask]),
            "rest": norm_markov(trans_all[cmask & rest_mask]),
            "all": norm_markov(trans_all[cmask]),
        }

    # 开篇前 800 字黄金钩子分析
    hook_types = sorted({r["opening_hook"] for r in records})
    opening_summary = []
    for ht in hook_types:
        hmask = np.array([r["opening_hook"] == ht for r in records])
        n_all = int(np.sum(hmask))
        n_el = int(np.sum(hmask & elite_mask))
        n_re = int(np.sum(hmask & rest_mask))
        sc_valid = [records[i]["bgm_score"] for i in np.where(hmask)[0] if records[i]["bgm_votes"] >= 15]
        opening_summary.append({
            "hook": ht,
            "all_cnt": n_all,
            "all_pct": round(n_all * 100.0 / n, 2),
            "elite_cnt": n_el,
            "elite_pct": round(n_el * 100.0 / int(np.sum(elite_mask)), 2),
            "rest_pct": round(n_re * 100.0 / int(np.sum(rest_mask)), 2),
            "elite_rate_pct": round(n_el * 100.0 / max(n_all, 1), 2),
            "avg_bgm_score_v15": round(float(np.mean(sc_valid)), 3) if sc_valid else 0.0,
            "scored_v15_cnt": len(sc_valid),
        })
    opening_summary.sort(key=lambda x: x["elite_rate_pct"], reverse=True)

    # =====================================================================
    # 视角 4：分 6 词性槽 (v/a/n/dc/oe/il) & 3 句法搭配 (vn/adv/an) 词义对比
    #         同时计算「全局三套」与「同赛道控制汇总 / 各赛道内部」
    # =====================================================================
    print("[3/6] 挖掘 6 大词性分槽词库与 3 类句法强搭配 (全局 + 12 赛道)...")
    t_lex = time.time()
    slot_names = ("v", "a", "n", "dc", "oe", "il")
    col_names = ("vn", "adv", "an")

    def compute_slot_contrast(kind_key: str, sub_names: Tuple[str, ...], min_a_g: int, min_b_g: int) -> dict:
        out = {
            "global": {},
            "within_genre_meta": {},
            "bgm_77_vs_62": {},
            "per_category": {c["category_id"]: {} for c in cats_meta},
        }
        for sn in sub_names:
            ga, gb, gbg = collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float)
            gdfa, gdfb = collections.defaultdict(int), collections.defaultdict(int)
            ha, hb, hbg = collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float)
            hdfa, hdfb = collections.defaultdict(int), collections.defaultdict(int)
            ca_m = collections.defaultdict(lambda: collections.defaultdict(float))
            cb_m = collections.defaultdict(lambda: collections.defaultdict(float))
            cbg_m = collections.defaultdict(lambda: collections.defaultdict(float))
            cdfa_m = collections.defaultdict(lambda: collections.defaultdict(int))
            cdfb_m = collections.defaultdict(lambda: collections.defaultdict(int))

            for i, rr in enumerate(raw_list):
                dmap = rr[kind_key][sn]
                cid = records[i]["category_id"]
                is_e = elite_mask[i]
                is_hi = hi77_mask[i]
                is_lo = lo62_mask[i]
                for w, cnt in dmap.items():
                    v = float(cnt)
                    gbg[w] += v
                    cbg_m[cid][w] += v
                    if is_e:
                        ga[w] += v; gdfa[w] += 1
                        ca_m[cid][w] += v; cdfa_m[cid][w] += 1
                    else:
                        gb[w] += v; gdfb[w] += 1
                        cb_m[cid][w] += v; cdfb_m[cid][w] += 1
                    if is_hi:
                        ha[w] += v; hbg[w] += v; hdfa[w] += 1
                    elif is_lo:
                        hb[w] += v; hbg[w] += v; hdfb[w] += 1

            gp, gn = log_odds_z(ga, gb, gbg, gdfa, gdfb, min_a_g, min_b_g)
            hp, hn = log_odds_z(ha, hb, hbg, hdfa, hdfb, max(6, min_a_g // 2), max(8, min_b_g // 4))
            out["global"][sn] = {"elite": gp[:40], "rest": gn[:40]}
            out["bgm_77_vs_62"][sn] = {"elite": hp[:30], "rest": hn[:30]}

            # 12 赛道内部独立 Log-Odds + 跨赛道控制题材后的 Stouffer Meta-Z（彻底剔除题材比例混淆！）
            stouffer_num = collections.defaultdict(float)
            stouffer_w2 = collections.defaultdict(float)
            pos_cat_cnt = collections.defaultdict(int)
            neg_cat_cnt = collections.defaultdict(int)

            for cm in cats_meta:
                cid = cm["category_id"]
                en = int(np.sum((cat_arr == cid) & elite_mask))
                rn = int(np.sum((cat_arr == cid) & rest_mask))
                ma_c = max(3, int(en * (0.12 if kind_key == "slots" else 0.08)))
                mb_c = max(5, int(rn * (0.06 if kind_key == "slots" else 0.03)))
                cp, cn = log_odds_z(ca_m[cid], cb_m[cid], cbg_m[cid], cdfa_m[cid], cdfb_m[cid], ma_c, mb_c)
                out["per_category"][cid][sn] = {"elite": cp[:15], "rest": cn[:15]}

                # 全词汇总入跨赛道 Meta-Z（降一点单赛道 min_df 让泛化词能在多赛道累积）
                cp_m, cn_m = log_odds_z(ca_m[cid], cb_m[cid], cbg_m[cid], cdfa_m[cid], cdfb_m[cid], 2, 3)
                wt = math.sqrt((en * rn) / max(en + rn, 1))
                for w, z, _, _, _, _ in cp_m:
                    stouffer_num[w] += wt * z
                    stouffer_w2[w] += wt * wt
                    if z > 0.25:
                        pos_cat_cnt[w] += 1
                for w, z, _, _, _, _ in cn_m:
                    stouffer_num[w] += wt * z
                    stouffer_w2[w] += wt * wt
                    if z < -0.25:
                        neg_cat_cnt[w] += 1

            meta_pos, meta_neg = [], []
            na_g = max(sum(ga.values()), 1.0)
            nb_g = max(sum(gb.values()), 1.0)
            min_cats_req = 4 if kind_key == "slots" else 3
            for w, w2 in stouffer_w2.items():
                if w2 <= 1e-6:
                    continue
                mz = stouffer_num[w] / math.sqrt(w2)
                ra = ga.get(w, 0.0) * 10000.0 / na_g
                rb = gb.get(w, 0.0) * 10000.0 / nb_g
                if mz > 0 and pos_cat_cnt[w] >= min_cats_req and gdfa.get(w, 0) >= max(8, min_a_g // 2):
                    # 第 5/6 字段保留 (同向赛道数, 总精华覆盖书数)
                    meta_pos.append((w, round(mz, 3), round(ra, 3), round(rb, 3), pos_cat_cnt[w], gdfa.get(w, 0)))
                elif mz < 0 and neg_cat_cnt[w] >= min_cats_req and gdfb.get(w, 0) >= max(15, min_b_g // 2):
                    meta_neg.append((w, round(mz, 3), round(ra, 3), round(rb, 3), neg_cat_cnt[w], gdfb.get(w, 0)))
            meta_pos.sort(key=lambda x: x[1], reverse=True)
            meta_neg.sort(key=lambda x: x[1])
            out["within_genre_meta"][sn] = {"elite": meta_pos[:40], "rest": meta_neg[:40]}
        return out

    pos_lex_out = compute_slot_contrast("slots", slot_names, min_a_g=20, min_b_g=55)
    col_out = compute_slot_contrast("collocations", col_names, min_a_g=10, min_b_g=25)
    print(f"    词性与强搭配 Log-Odds 完成 ({time.time()-t_lex:.1f}s)")

    # =====================================================================
    # 视角 3A：完全无监督 24 维 NMF 语义场发现（零词典、零 Bangumi 参与！）
    # =====================================================================
    print("[4/6] 视角 3A：运行完全无监督 24 维 NMF 语义场分解...")
    t_nmf = time.time()
    stream_docs = [" ".join(rr["content_stream"]) for rr in raw_list]
    tf_vec = TfidfVectorizer(
        token_pattern=r"(?u)\b\S+\b",
        min_df=15,
        max_df=0.62,
        max_features=12000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tf = tf_vec.fit_transform(stream_docs)
    tf_vocab = np.array(tf_vec.get_feature_names_out())
    N_TOPICS = 24
    nmf = NMF(n_components=N_TOPICS, init="nndsvda", max_iter=600, random_state=42)
    W_nmf = nmf.fit_transform(X_tf)  # (n, 24)
    H_nmf = nmf.components_          # (24, V)
    # 归一化每部作品的语义场分布
    W_norm = W_nmf / np.maximum(W_nmf.sum(axis=1, keepdims=True), 1e-8)

    nmf_topics = []
    for ti in range(N_TOPICS):
        top_w_ids = np.argsort(H_nmf[ti])[::-1][:16]
        top_words = [str(tf_vocab[j]) for j in top_w_ids]
        col = W_norm[:, ti]
        m_e = float(np.mean(col[elite_mask]))
        m_r = float(np.mean(col[rest_mask]))
        m_a = float(np.mean(col))
        rel = ((m_e - m_r) / max(m_r, 1e-6)) * 100.0
        # 该语义场主导(top 150 部)的 Bangumi 均分与代表作
        dom_ids = np.argsort(col)[::-1][:150]
        dom_scores = [records[idx]["bgm_score"] for idx in dom_ids if records[idx]["bgm_votes"] >= 15]
        dom_elite_rate = float(np.mean([1.0 if elite_mask[idx] else 0.0 for idx in dom_ids]))
        reps = [records[idx]["primary_title"] for idx in dom_ids[:6]]
        nmf_topics.append({
            "topic_id": ti,
            "top_words": top_words,
            "elite_weight": round(m_e, 4),
            "rest_weight": round(m_r, 4),
            "all_weight": round(m_a, 4),
            "elite_lift_pct": round(rel, 1),
            "dom_avg_bgm": round(float(np.mean(dom_scores)), 3) if dom_scores else 0.0,
            "dom_elite_rate_pct": round(dom_elite_rate * 100.0, 1),
            "representatives": reps,
        })
    nmf_topics.sort(key=lambda x: x["elite_lift_pct"], reverse=True)
    print(f"    24 维 NMF 语义场完成 ({time.time()-t_nmf:.1f}s)")

    # =====================================================================
    # 视角 3B：100 维 PPMI-SVD 中文轻小说专属词向量（全库 / 精华 / 去精华）
    # =====================================================================
    print("[5/6] 视角 3B：训练全库/精华/去精华三套 100 维 PPMI-SVD 轻小说词向量...")
    t_emb = time.time()
    all_streams = [rr["content_stream"] for rr in raw_list]
    elite_streams = [rr["content_stream"] for i, rr in enumerate(raw_list) if elite_mask[i]]
    rest_streams = [rr["content_stream"] for i, rr in enumerate(raw_list) if rest_mask[i]]

    v_all, e_all = train_ppmi_svd_embeddings(all_streams, min_count=45, max_vocab=8500, window=5, dim=100)
    v_el, e_el = train_ppmi_svd_embeddings(elite_streams, min_count=12, max_vocab=6000, window=5, dim=100)
    v_re, e_re = train_ppmi_svd_embeddings(rest_streams, min_count=35, max_vocab=7500, window=5, dim=100)

    v2i_all = {w: i for i, w in enumerate(v_all)}
    v2i_el = {w: i for i, w in enumerate(v_el)}
    v2i_re = {w: i for i, w in enumerate(v_re)}

    probe_neighbors = {}
    for pc in PROBE_CONCEPTS:
        probe_neighbors[pc] = {
            "elite": nearest_neighbors(pc, v_el, v2i_el, e_el, topk=10),
            "rest": nearest_neighbors(pc, v_re, v2i_re, e_re, topk=10),
            "all": nearest_neighbors(pc, v_all, v2i_all, e_all, topk=10),
        }

    np.savez_compressed(
        os.path.join(meta_dir, "ln_embeddings.npz"),
        vocab_all=np.array(v_all), emb_all=e_all,
        vocab_elite=np.array(v_el), emb_elite=e_el,
        vocab_rest=np.array(v_re), emb_rest=e_re,
    )
    print(f"    词向量训练与保存完成: all={len(v_all)}, elite={len(v_el)}, rest={len(v_re)} ({time.time()-t_emb:.1f}s)")

    # =====================================================================
    # 视角 3C：完全无监督纯语言形式「文风原型聚类」(Style Archetypes, 零 Bangumi/零题材词!)
    # =====================================================================
    print("[6/6] 视角 3C：运行无监督纯形式文风原型聚类 (Style Archetypes) 并写入 semantic.db...")
    t_cl = time.time()
    X_style = np.array([[float(r[f]) for f in ARCHETYPE_FEATURES] for r in records], dtype=np.float64)
    scaler = RobustScaler()
    X_scaled = np.clip(scaler.fit_transform(X_style), -4.0, 4.0)
    pca = PCA(n_components=12, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # 扫描 k=6,7,8 检查 Silhouette 并选用 k=7（可解释性与均衡度最佳平衡）
    sil_scan = {}
    best_k = 7
    best_km = None
    for k_cand in (6, 7, 8):
        km = KMeans(n_clusters=k_cand, n_init=25, random_state=42)
        lbs = km.fit_predict(X_pca)
        sil = float(silhouette_score(X_pca, lbs, sample_size=2000, random_state=42))
        sil_scan[k_cand] = round(sil, 4)
        if k_cand == best_k:
            best_km = km
    labels = best_km.labels_
    print(f"    PCA 12维累计解释方差={pca.explained_variance_ratio_.sum()*100:.1f}% | Silhouette扫描={sil_scan} | 采用 k={best_k}")

    # 计算每个原型的标准化特征画像 + 外部映射(Bangumi评分/精华率/题材分布/代表作)
    global_mu = X_style.mean(axis=0)
    global_sd = np.maximum(X_style.std(axis=0), 1e-6)
    archetypes = []
    used_names = collections.Counter()

    for aid in range(best_k):
        amask = (labels == aid)
        idxs = np.where(amask)[0]
        cnt = len(idxs)
        sub_mean = X_style[amask].mean(axis=0)
        z_dict = {f: round(float((sub_mean[fi] - global_mu[fi]) / global_sd[fi]), 3) for fi, f in enumerate(ARCHETYPE_FEATURES)}
        base_name, desc = auto_name_archetype(z_dict)
        used_names[base_name] += 1
        final_name = base_name if used_names[base_name] == 1 else f"{base_name}·变体{used_names[base_name]}"

        # 外部验证投射（完全未参与聚类！）
        e_rate = float(np.mean(elite_mask[amask])) * 100.0
        sc_v15 = [records[i]["bgm_score"] for i in idxs if records[i]["bgm_votes"] >= 15]
        a2_n = int(np.sum(amask & a2_mask))
        s_n = int(np.sum(amask & (sub_arr == "S_殿堂共识")))
        top_cats = collections.Counter(records[i]["category_name"] for i in idxs).most_common(3)
        # 挑该原型中 Bangumi 最知名的 8 部代表作
        rep_idxs = sorted(idxs, key=lambda i: (records[i]["bgm_votes"] >= 30, records[i]["bgm_bayes"], records[i]["bgm_votes"]), reverse=True)[:8]
        reps = [f"{records[i]['primary_title']}({records[i]['bgm_score']:.1f})" if records[i]["bgm_votes"] else records[i]["primary_title"] for i in rep_idxs]

        # 关键写作用均值
        archetypes.append({
            "archetype_id": aid,
            "name": final_name,
            "feature_signature": desc,
            "work_count": cnt,
            "share_pct": round(cnt * 100.0 / n, 1),
            "elite_count": int(np.sum(elite_mask[amask])),
            "elite_rate_pct": round(e_rate, 1),
            "s_count": s_n,
            "a2_controversy_count": a2_n,
            "avg_bgm_score_v15": round(float(np.mean(sc_v15)), 3) if sc_v15 else 0.0,
            "scored_v15_cnt": len(sc_v15),
            "top_categories": top_cats,
            "representatives": reps,
            "key_means": {
                "dialogue_pct": round(float(np.mean([records[i]["dialogue_ratio"] for i in idxs])) * 100, 1),
                "pov1_pct": round(float(np.mean([records[i]["pov_first_ratio"] for i in idxs])) * 100, 1),
                "sent_mean": round(float(np.mean([records[i]["sent_mean"] for i in idxs])), 1),
                "sent_cv": round(float(np.mean([records[i]["sent_cv"] for i in idxs])), 3),
                "zlib_pct": round(float(np.mean([records[i]["zlib_ratio"] for i in idxs])) * 100, 2),
                "mattr": round(float(np.mean([records[i]["mattr_500"] for i in idxs])), 4),
                "v_n_ratio": round(float(np.mean([records[i]["v_n_ratio"] for i in idxs])), 3),
                "excl_per_k": round(float(np.mean([records[i]["excl_per_k"] for i in idxs])), 2),
                "ellipsis_per_k": round(float(np.mean([records[i]["ellipsis_per_k"] for i in idxs])), 2),
                "rhet_q_per_k": round(float(np.mean([records[i]["rhet_q_per_k"] for i in idxs])), 2),
                "simile_per_k": round(float(np.mean([records[i]["simile_per_k"] for i in idxs])), 2),
                "state_D": round(float(np.mean([records[i]["state_D"] for i in idxs])) * 100, 1),
                "state_A": round(float(np.mean([records[i]["state_A"] for i in idxs])) * 100, 1),
                "state_I": round(float(np.mean([records[i]["state_I"] for i in idxs])) * 100, 1),
                "state_S": round(float(np.mean([records[i]["state_S"] for i in idxs])) * 100, 1),
                "state_E": round(float(np.mean([records[i]["state_E"] for i in idxs])) * 100, 1),
            },
            "z_profile": z_dict,
        })
    archetypes.sort(key=lambda x: x["avg_bgm_score_v15"], reverse=True)
    arch_name_by_id = {a["archetype_id"]: a["name"] for a in archetypes}

    # 视角 3D：同文风原型内部对照（解决“写同一流派时，神作和水文究竟差在哪”）
    inner_check_keys = [
        ("zlib_ratio", "物理信息熵(%)", 100.0),
        ("mattr_500", "MATTR词汇丰富度", 1.0),
        ("excl_per_k", "感叹号(/千字)", 1.0),
        ("ellipsis_per_k", "省略号(/千字)", 1.0),
        ("dialogue_ratio", "对话占比(%)", 100.0),
        ("para_long_share", "长段占比(%)", 100.0),
        ("para_short_share", "短段占比(%)", 100.0),
        ("state_I", "心理内省段(%)", 100.0),
        ("state_S", "景物氛围段(%)", 100.0),
        ("sent_cv", "句长起伏CV", 1.0),
        ("simile_per_k", "比喻构式(/千字)", 1.0),
        ("bloat_per_k", "流水账水词(/千字)", 1.0),
        ("sensory_per_k", "感官密度(/千字)", 1.0),
    ]
    within_arch_contrast = []
    for a in archetypes:
        aid = a["archetype_id"]
        amask = (labels == aid)
        ae_mask = amask & elite_mask
        ar_mask = amask & rest_mask
        diffs = []
        for mk, mlbl, sc in inner_check_keys:
            ve = np.array([float(records[i][mk]) * sc for i in np.where(ae_mask)[0]], dtype=np.float64)
            vr = np.array([float(records[i][mk]) * sc for i in np.where(ar_mask)[0]], dtype=np.float64)
            dval = cohens_d(ve, vr)
            diffs.append({
                "key": mk, "label": mlbl,
                "elite": round(float(np.mean(ve)), 3),
                "rest": round(float(np.mean(vr)), 3),
                "d": round(dval, 3),
            })
        diffs_sorted = sorted(diffs, key=lambda x: abs(x["d"]), reverse=True)
        within_arch_contrast.append({
            "archetype_id": aid,
            "name": a["name"],
            "elite_n": int(np.sum(ae_mask)),
            "rest_n": int(np.sum(ar_mask)),
            "top_separators": diffs_sorted[:6],
            "all_metrics": diffs,
        })

    # 写入 semantic.db 完整表结构
    sconn = sqlite3.connect(sem_db)
    sconn.execute("PRAGMA journal_mode=WAL")
    sconn.executescript(
        """
        DROP TABLE IF EXISTS metric_cross_validation;
        CREATE TABLE metric_cross_validation (
            metric_key TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            metric_group TEXT NOT NULL,
            elite_mean REAL NOT NULL,
            rest_mean REAL NOT NULL,
            all_mean REAL NOT NULL,
            rel_pct REAL NOT NULL,
            global_d REAL NOT NULL,
            meta_d_within_genre REAL NOT NULL,
            wins_of_12 TEXT NOT NULL,
            same_dir_cats INTEGER NOT NULL,
            d_bgm_77_vs_62 REAL NOT NULL,
            d_a2_vs_c REAL NOT NULL,
            p_value REAL NOT NULL,
            verdict TEXT NOT NULL,
            sub_means_json TEXT NOT NULL
        );

        DROP TABLE IF EXISTS style_archetypes;
        CREATE TABLE style_archetypes (
            archetype_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            feature_signature TEXT NOT NULL,
            work_count INTEGER NOT NULL,
            elite_count INTEGER NOT NULL,
            elite_rate_pct REAL NOT NULL,
            avg_bgm_score_v15 REAL NOT NULL,
            top_categories_json TEXT NOT NULL,
            representatives_json TEXT NOT NULL,
            key_means_json TEXT NOT NULL,
            z_profile_json TEXT NOT NULL
        );

        DROP TABLE IF EXISTS work_archetypes;
        CREATE TABLE work_archetypes (
            work_id INTEGER PRIMARY KEY,
            archetype_id INTEGER NOT NULL,
            archetype_name TEXT NOT NULL,
            dominant_nmf_topic INTEGER NOT NULL,
            dominant_nmf_weight REAL NOT NULL
        );
        CREATE INDEX idx_wa_arch ON work_archetypes(archetype_id);

        DROP TABLE IF EXISTS nmf_topics;
        CREATE TABLE nmf_topics (
            topic_id INTEGER PRIMARY KEY,
            top_words_json TEXT NOT NULL,
            elite_weight REAL NOT NULL,
            rest_weight REAL NOT NULL,
            all_weight REAL NOT NULL,
            elite_lift_pct REAL NOT NULL,
            dom_avg_bgm REAL NOT NULL,
            dom_elite_rate_pct REAL NOT NULL,
            representatives_json TEXT NOT NULL
        );

        DROP TABLE IF EXISTS pos_lexicon_contrast;
        CREATE TABLE pos_lexicon_contrast (
            scope TEXT NOT NULL,
            slot TEXT NOT NULL,
            direction TEXT NOT NULL,
            rank INTEGER NOT NULL,
            word TEXT NOT NULL,
            z_score REAL NOT NULL,
            rate_a_10k REAL NOT NULL,
            rate_b_10k REAL NOT NULL,
            df_a INTEGER NOT NULL,
            df_b INTEGER NOT NULL,
            PRIMARY KEY (scope, slot, direction, rank)
        );
        CREATE INDEX idx_plc_lookup ON pos_lexicon_contrast(scope, slot, direction);

        DROP TABLE IF EXISTS collocation_contrast;
        CREATE TABLE collocation_contrast (
            scope TEXT NOT NULL,
            col_type TEXT NOT NULL,
            direction TEXT NOT NULL,
            rank INTEGER NOT NULL,
            phrase TEXT NOT NULL,
            z_score REAL NOT NULL,
            rate_a_10k REAL NOT NULL,
            rate_b_10k REAL NOT NULL,
            df_a INTEGER NOT NULL,
            df_b INTEGER NOT NULL,
            PRIMARY KEY (scope, col_type, direction, rank)
        );
        CREATE INDEX idx_cc_lookup ON collocation_contrast(scope, col_type, direction);

        DROP TABLE IF EXISTS discourse_markov;
        CREATE TABLE discourse_markov (
            scope TEXT NOT NULL,
            subset TEXT NOT NULL,
            matrix_json TEXT NOT NULL,
            PRIMARY KEY (scope, subset)
        );

        DROP TABLE IF EXISTS opening_hooks;
        CREATE TABLE opening_hooks (
            hook TEXT PRIMARY KEY,
            all_cnt INTEGER NOT NULL,
            all_pct REAL NOT NULL,
            elite_cnt INTEGER NOT NULL,
            elite_pct REAL NOT NULL,
            rest_pct REAL NOT NULL,
            elite_rate_pct REAL NOT NULL,
            avg_bgm_score_v15 REAL NOT NULL,
            scored_v15_cnt INTEGER NOT NULL
        );

        DROP TABLE IF EXISTS embedding_neighbors;
        CREATE TABLE embedding_neighbors (
            concept TEXT NOT NULL,
            subset TEXT NOT NULL,
            neighbors_json TEXT NOT NULL,
            PRIMARY KEY (concept, subset)
        );

        DROP TABLE IF EXISTS archetype_inner_contrast;
        CREATE TABLE archetype_inner_contrast (
            archetype_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            elite_n INTEGER NOT NULL,
            rest_n INTEGER NOT NULL,
            metrics_json TEXT NOT NULL
        );
        """
    )

    sconn.executemany(
        "INSERT INTO metric_cross_validation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                m["key"], m["label"], m["group"], m["elite"], m["rest"], m["all"],
                m["rel_pct"], m["global_d"], m["meta_d_within_genre"], m["wins_of_12"],
                m["same_dir_cats"], m["d_bgm_77_vs_62"], m["d_a2_vs_c"],
                m["p_value"], m["verdict"], json.dumps(m["sub_means"], ensure_ascii=False),
            )
            for m in metric_cv_rows
        ],
    )
    sconn.executemany(
        "INSERT INTO style_archetypes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                a["archetype_id"], a["name"], a["feature_signature"], a["work_count"],
                a["elite_count"], a["elite_rate_pct"], a["avg_bgm_score_v15"],
                json.dumps(a["top_categories"], ensure_ascii=False),
                json.dumps(a["representatives"], ensure_ascii=False),
                json.dumps(a["key_means"], ensure_ascii=False),
                json.dumps(a["z_profile"], ensure_ascii=False),
            )
            for a in archetypes
        ],
    )
    sconn.executemany(
        "INSERT INTO work_archetypes VALUES (?,?,?,?,?)",
        [
            (
                records[i]["work_id"], int(labels[i]), arch_name_by_id[int(labels[i])],
                int(np.argmax(W_norm[i])), round(float(np.max(W_norm[i])), 4),
            )
            for i in range(n)
        ],
    )
    sconn.executemany(
        "INSERT INTO nmf_topics VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (
                t["topic_id"], json.dumps(t["top_words"], ensure_ascii=False),
                t["elite_weight"], t["rest_weight"], t["all_weight"], t["elite_lift_pct"],
                t["dom_avg_bgm"], t["dom_elite_rate_pct"],
                json.dumps(t["representatives"], ensure_ascii=False),
            )
            for t in nmf_topics
        ],
    )

    def _insert_lex_table(tbl: str, data_dict: dict) -> None:
        batch = []
        for scope_key in ("global", "within_genre_meta", "bgm_77_vs_62"):
            for sn, d_dir in data_dict[scope_key].items():
                for dr in ("elite", "rest"):
                    for rk, it in enumerate(d_dir[dr], 1):
                        batch.append((scope_key, sn, dr, rk, it[0], it[1], it[2], it[3], it[4], it[5]))
        for cid, sdict in data_dict["per_category"].items():
            for sn, d_dir in sdict.items():
                for dr in ("elite", "rest"):
                    for rk, it in enumerate(d_dir[dr], 1):
                        batch.append((cid, sn, dr, rk, it[0], it[1], it[2], it[3], it[4], it[5]))
        sconn.executemany(f"INSERT INTO {tbl} VALUES (?,?,?,?,?,?,?,?,?,?)", batch)

    _insert_lex_table("pos_lexicon_contrast", pos_lex_out)
    _insert_lex_table("collocation_contrast", col_out)

    for subk, mat in markov_summary["global"].items():
        sconn.execute("INSERT INTO discourse_markov VALUES (?,?,?)", ("global", subk, json.dumps(mat)))
    for cid, mdict in markov_summary["per_category"].items():
        for subk, mat in mdict.items():
            sconn.execute("INSERT INTO discourse_markov VALUES (?,?,?)", (cid, subk, json.dumps(mat)))

    sconn.executemany(
        "INSERT INTO opening_hooks VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (o["hook"], o["all_cnt"], o["all_pct"], o["elite_cnt"], o["elite_pct"], o["rest_pct"],
             o["elite_rate_pct"], o["avg_bgm_score_v15"], o["scored_v15_cnt"])
            for o in opening_summary
        ],
    )
    for pc, pdict in probe_neighbors.items():
        for subk, nbs in pdict.items():
            sconn.execute("INSERT INTO embedding_neighbors VALUES (?,?,?)", (pc, subk, json.dumps(nbs, ensure_ascii=False)))

    sconn.executemany(
        "INSERT INTO archetype_inner_contrast VALUES (?,?,?,?,?)",
        [
            (w["archetype_id"], w["name"], w["elite_n"], w["rest_n"], json.dumps(w["all_metrics"], ensure_ascii=False))
            for w in within_arch_contrast
        ],
    )

    sconn.commit()
    sconn.close()

    # 导出结构化总 JSON（供裁决工作台与最终报告使用）
    summary = {
        "counts": {"all": n, "elite": int(np.sum(elite_mask)), "rest": int(np.sum(rest_mask))},
        "pca_var_explained": round(float(pca.explained_variance_ratio_.sum()), 4),
        "kmeans_silhouettes": sil_scan,
        "metric_cross_validation": metric_cv_rows,
        "per_category_linguistics": per_cat_ling,
        "markov": markov_summary,
        "opening_hooks": opening_summary,
        "style_archetypes": archetypes,
        "within_archetype_contrast": within_arch_contrast,
        "nmf_topics": nmf_topics,
        "pos_lexicon": pos_lex_out,
        "collocations": col_out,
        "embedding_neighbors": probe_neighbors,
        "categories": cats_meta,
    }
    sum_path = os.path.join(sem_dir, "semantic_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 打印核心诊断亮点
    print("\n================ 防循环交叉验证核心判决汇总 ================")
    for vtag in ("UNIVERSAL_铁律", "TOP_TIER_顶尖进阶", "STYLE_FORK_风格分叉", "CONFOUNDED_题材混淆"):
        sub_m = [m for m in metric_cv_rows if m["verdict"] == vtag]
        sub_m.sort(key=lambda x: abs(x["meta_d_within_genre"]) + abs(x["d_bgm_77_vs_62"]), reverse=True)
        print(f"\n[{vtag}] ({len(sub_m)} 项):")
        for m in sub_m[:15]:
            print(
                f"  {m['label']:<24} 精={m['elite']:>6.2f} 去={m['rest']:>6.2f} 全={m['all']:>6.2f} | "
                f"glob_d={m['global_d']:+.2f} meta_d={m['meta_d_within_genre']:+.2f} ({m['wins_of_12']}) "
                f"bgm77={m['d_bgm_77_vs_62']:+.2f} a2={m['d_a2_vs_c']:+.2f}"
            )

    print("\n================ 7 大无监督纯文风原型 (零Bangumi/零题材词聚类) ================")
    for a in archetypes:
        print(
            f"  [#{a['archetype_id']}] {a['name']:<18} {a['work_count']:>4}部 | 精华率={a['elite_rate_pct']:>4.1f}% "
            f"BGM均分={a['avg_bgm_score_v15']:.2f} (S={a['s_count']}, A2={a['a2_controversy_count']}) | "
            f"对话={a['key_means']['dialogue_pct']}% 第一人称={a['key_means']['pov1_pct']}% 熵={a['key_means']['zlib_pct']}% | "
            f"代表: {'、'.join(a['representatives'][:4])}"
        )

    print("\n================ 同原型内部：神作 vs 水文 Top 3 区分度 ================")
    for w in within_arch_contrast:
        tops = " | ".join(f"{x['label']}:{x['d']:+.2f}({x['elite']} vs {x['rest']})" for x in w["top_separators"][:3])
        print(f"  [#{w['archetype_id']}] {w['name']:<18} (精{w['elite_n']}/去{w['rest_n']}) -> {tops}")

    print("\n================ 跨 12 赛道控制题材后的纯文笔词库 Top 10 ================")
    for sn in slot_names:
        ep = [f"{x[0]}({x[4]}类)" for x in pos_lex_out["within_genre_meta"][sn]["elite"][:10]]
        rp = [f"{x[0]}({x[4]}类)" for x in pos_lex_out["within_genre_meta"][sn]["rest"][:10]]
        print(f"  [{sn:<2}] 精华: {'、'.join(ep)}")
        print(f"       去精: {'、'.join(rp)}")

    print("\n================ 跨 12 赛道控制题材后的纯文笔句法搭配 Top 10 ================")
    for cn in col_names:
        ep = [f"{x[0]}({x[4]}类)" for x in col_out["within_genre_meta"][cn]["elite"][:10]]
        rp = [f"{x[0]}({x[4]}类)" for x in col_out["within_genre_meta"][cn]["rest"][:10]]
        print(f"  [{cn:<3}] 精华: {'、'.join(ep)}")
        print(f"        去精: {'、'.join(rp)}")

    print("\n================ 开篇前 800 字黄金钩子对比 ================")
    for o in opening_summary:
        print(f"  {o['hook']:<10} 全={o['all_pct']:>5.1f}% 精={o['elite_pct']:>5.1f}% 去={o['rest_pct']:>5.1f}% | 精华率={o['elite_rate_pct']:>5.1f}% | BGM均分={o['avg_bgm_score_v15']:.2f}")

    print(f"\n全部完成！总耗时: {time.time()-t0:.1f}s | semantic.db={os.path.getsize(sem_db)/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
