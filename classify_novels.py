# -*- coding: utf-8 -*-
"""
步骤 2：双阶段轻小说多维分类器
- 阶段 1：黄金锚点 + 书名/别名/卷名先验 + 正文对数饱和领域词典 + 世界观正交轴 + 文体微调
- 阶段 2：jieba 分词 + TF-IDF + LogisticRegression/CalibratedLinearSVC 半监督融合校准
- 多维副标签（题材要素/基调/受众/体量/叙事视角）
- 输出 ./data\metadata\catalog.db, catalog.csv, catalog.jsonl, category_summary.json
"""

import collections
import csv
import html
import json
import math
import os
import pickle
import re
import sqlite3
import sys
import time
from typing import Dict, List, Set, Tuple

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from common import OUTPUT_ROOT_DEFAULT
from taxonomy import (
    AXIS_WORDS,
    BODY_LEXICON,
    CAT_BY_ID,
    CAT_IDS,
    CATEGORIES,
    EXACT_ANCHORS,
    FEMALE_IMPRINTS,
    TAG_RULES,
    TITLE_RULES,
    length_tier,
)

jieba.setLogLevel(20)

# 停用词（用于 TF-IDF 特征词提取与分类降噪）
STOPWORDS: Set[str] = set(
    "的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 自己 什么 这样 那样 "
    "因为 所以 如果 虽然 但是 不过 还是 已经 只是 怎么 为什么 这里 那里 这个 那个 这些 那些 "
    "可以 应该 必须 能够 不会 不能 不要 不是 非常 比较 稍微 果然 确实 大概 也许 可能 似乎 "
    "好像 觉得 认为 知道 明白 看到 听到 说道 回答 问道 想到 看着 笑着 叹气 声音 表情 眼神 "
    "时候 时间 地方 事情 东西 问题 关系 情况 样子 感觉 心情 意思 话语 突然 立刻 马上 渐渐 "
    "慢慢 终于 再次 依然 一直 总是 经常 从来 几乎 完全 稍微 稍微 一边 一起 一样 一下 一点 "
    "开始 结束 继续 出现 发生 变成 成为 出来 进去 起来 下去 过来 过去 回来 离开 站着 坐着 "
    "第一 第二 第三 大家 所有 任何 彼此 双方 对方 面前 眼前 身边 周围 背后 里面 外面 上面 下面 "
    "之前 之后 现在 刚才 今天 明天 昨天 晚上 早上 中午 夜晚 之后 然后 接着 于是 而且 甚至 "
    "即使 就算 无论 不管 只要 只有 既然 反而 却 也 又 再 很 更 最 太 真 挺 才 刚 正在 曾经 "
    "把 被 让 给 对 向 往 从 在 到 为 为了 关于 按照 通过 作为 呢 啊 呀 吧 吗 哦 嗯 唉 喂 哼 咦 呃 "
    "没有 这么 那么 如此 怎么 怎样 多少 哪 哪里 哪个 谁 某 某个 各种 各样 许多 很多 不少 "
    "有些 有的 一切 全部 整个 稍微 轻轻 默默 缓缓 稍微 不禁 忍不住 实在 真是 难道 毕竟 反正 "
    "其实 顺便 总之 换句话说 也就是说 一瞬间 片刻 之后 刚才 此时 顿时 随即 原本 本来 居然 竟然"
    .split()
)

HAN_WORD_RE = re.compile(r"^[\u4e00-\u9fff]{2,8}$|^[A-Za-z][A-Za-z0-9]{1,10}$")


def build_combined_matcher() -> Tuple[re.Pattern, Dict[str, int]]:
    """收集全部领域词、正交轴词与标签词，编译为单次扫描正则。"""
    vocab: Set[str] = set()
    for cmap in BODY_LEXICON.values():
        vocab.update(cmap.keys())
    for wlist in AXIS_WORDS.values():
        vocab.update(wlist)
    for _, _, wlist, _ in TAG_RULES.values():
        vocab.update(wlist)
    # 按长度降序排列避免短词截断长词
    sorted_words = sorted(vocab, key=len, reverse=True)
    word_to_idx = {w: i for i, w in enumerate(sorted_words)}
    # 英文缩写使用字母边界，防止 "AI" 匹配到 "SAID" 或 "MP" 匹配到 "JUMP"
    parts = []
    for w in sorted_words:
        if re.fullmatch(r"[A-Za-z0-9]+", w):
            parts.append(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])")
        else:
            parts.append(re.escape(w))
    pattern = re.compile("|".join(parts))
    return pattern, word_to_idx


def softmax(vec: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = (vec - np.max(vec)) / max(temp, 1e-6)
    e = np.exp(np.clip(x, -40.0, 40.0))
    return e / np.sum(e)


def load_manual_overrides(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def load_series_anchor_map() -> Dict[str, Tuple[str, List[str]]]:
    """构建标准化主书名 -> (cat_id, extra_tags) 映射。"""
    out = {}
    for k, v in EXACT_ANCHORS.items():
        nk = re.sub(r"[\s·・:：!！?？~～─―\-。，,]+", "", k).lower()
        out[nk] = v
    return out


def norm_key(s: str) -> str:
    return re.sub(r"[\s·・:：!！?？~～─―\-。，,]+", "", s).lower()


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    samples_db = os.path.join(meta_dir, "samples.db")
    catalog_db = os.path.join(meta_dir, "catalog.db")
    overrides_path = os.path.join(os.path.dirname(__file__), "manual_overrides.json")
    manual_overrides = load_manual_overrides(overrides_path)
    if manual_overrides:
        print(f"[信息] 已加载人工校准覆写表: {len(manual_overrides)} 条 ({overrides_path})")

    t0 = time.time()
    print("[1/5] 读取采样数据库...")
    sconn = sqlite3.connect(samples_db)
    sconn.row_factory = sqlite3.Row
    rows = sconn.execute("SELECT * FROM works_raw ORDER BY work_id").fetchall()
    file_rows = sconn.execute("SELECT * FROM work_files ORDER BY work_id, sort_order").fetchall()
    sconn.close()
    n_works = len(rows)
    print(f"    已加载 {n_works} 部作品, {len(file_rows)} 个文件条目 ({time.time()-t0:.1f}s)")

    # 预编译书名正则 & 标签书名正则 & 全文单次扫描正则
    compiled_title_rules = [(re.compile(p, re.I), cid, w) for p, cid, w in TITLE_RULES]
    compiled_tag_title = {
        tag: (grp, re.compile(treg, re.I) if treg else None, bwords, bmin)
        for tag, (grp, treg, bwords, bmin) in TAG_RULES.items()
    }
    body_matcher, _ = build_combined_matcher()
    anchor_map = load_series_anchor_map()

    # 类别词典总权重，用于轻微归一化，避免词表大的类天然偏移
    cat_lex_norm = {}
    for cid in CAT_IDS:
        total_w = sum(BODY_LEXICON[cid].values())
        cat_lex_norm[cid] = math.sqrt(120.0 / max(total_w, 1.0))

    print("[2/5] 阶段 1：书名先验 + 正文领域词典 + 世界观正交轴打分...")
    t1 = time.time()
    rule_scores = np.zeros((n_works, len(CAT_IDS)), dtype=np.float64)
    rule_probs = np.zeros((n_works, len(CAT_IDS)), dtype=np.float64)
    title_hits_all: List[List[str]] = []
    body_hits_all: List[Dict[str, List[Tuple[str, int]]]] = []
    axis_vals_all: List[Dict[str, Tuple[float, int]]] = []
    tags_all: List[List[Tuple[str, str, float, str]]] = []
    anchor_flags: List[Tuple[bool, str, List[str]]] = []  # (is_anchor, cid, extra_tags)

    cat_to_idx = {c: i for i, c in enumerate(CAT_IDS)}

    for idx, r in enumerate(rows):
        raw_title = r["raw_title"]
        primary_title = r["primary_title"]
        aliases = json.loads(r["aliases_json"])
        vol_names = json.loads(r["volume_names_json"])
        sample_text = html.unescape(r["sample_text"] or "")
        s_len = max(len(sample_text), 200)
        k_factor = s_len / 1000.0

        # 检查人工覆写 & 黄金锚点
        nk_primary = norm_key(primary_title)
        nk_raw = norm_key(raw_title)
        ov = manual_overrides.get(raw_title) or manual_overrides.get(primary_title)
        is_anchor = False
        anchor_cid = ""
        anchor_extra_tags: List[str] = []
        if ov and "category" in ov and ov["category"] in cat_to_idx:
            is_anchor = True
            anchor_cid = ov["category"]
            anchor_extra_tags = list(ov.get("extra_tags", []))
        elif nk_primary in anchor_map:
            is_anchor = True
            anchor_cid, anchor_extra_tags = anchor_map[nk_primary]
        elif nk_raw in anchor_map:
            is_anchor = True
            anchor_cid, anchor_extra_tags = anchor_map[nk_raw]
        else:
            for al in aliases:
                if norm_key(al) in anchor_map:
                    is_anchor = True
                    anchor_cid, anchor_extra_tags = anchor_map[norm_key(al)]
                    break
        anchor_flags.append((is_anchor, anchor_cid, list(anchor_extra_tags)))

        # A. 书名 + 别名 + 卷名打分
        title_blob = primary_title + " " + " ".join(aliases)
        vol_blob = " ".join(vol_names[:12])
        t_scores = np.zeros(len(CAT_IDS), dtype=np.float64)
        t_hits = []
        for pat, cid, w in compiled_title_rules:
            m = pat.search(title_blob)
            if m:
                t_scores[cat_to_idx[cid]] += w
                t_hits.append(f"{m.group(0)}->{cid}(+{w:.1f})")
            else:
                mv = pat.search(vol_blob)
                if mv and w >= 5.0:
                    t_scores[cat_to_idx[cid]] += min(w * 0.25, 1.8)
        # 避免书名长标题叠加过多，对单类书名分做温和上限
        t_scores = np.minimum(t_scores, 20.0)
        title_hits_all.append(t_hits[:8])

        # B. 正文单次扫描词频统计
        wc = collections.Counter(body_matcher.findall(sample_text))

        # C. 领域词典对数饱和得分 + 词种多样性
        b_scores = np.zeros(len(CAT_IDS), dtype=np.float64)
        cat_top_words: Dict[str, List[Tuple[str, int]]] = {}
        for ci, cid in enumerate(CAT_IDS):
            lex = BODY_LEXICON[cid]
            sc = 0.0
            uniq = 0
            matched = []
            for w, wt in lex.items():
                cnt = wc.get(w, 0)
                if cnt > 0:
                    uniq += 1
                    per_k = cnt / k_factor
                    # 对数饱和：单次偶发小分，高频封顶防角色名刷屏
                    sc += wt * math.log1p(per_k * 2.4)
                    matched.append((w, cnt, wt * math.log1p(per_k * 2.4)))
            # 多样性加成（多词共现说明真正属于该语义场）
            sc = (sc + 0.42 * min(uniq, 24)) * cat_lex_norm[cid]
            b_scores[ci] = sc
            matched.sort(key=lambda x: x[2], reverse=True)
            cat_top_words[cid] = [(x[0], x[1]) for x in matched[:6]]
        body_hits_all.append(cat_top_words)

        # D. 世界观正交轴统计: (per_k_total, unique_words)
        axes: Dict[str, Tuple[float, int]] = {}
        for ax, wlist in AXIS_WORDS.items():
            tot = 0
            uq = 0
            for w in wlist:
                c = wc.get(w, 0)
                if c > 0:
                    tot += c
                    uq += 1
            axes[ax] = (tot / k_factor, uq)
        axis_vals_all.append(axes)

        mod_pk, mod_uq = axes["modern_jp"]
        fan_pk, fan_uq = axes["fantasy_world"]
        ise_pk, ise_uq = axes["isekai_signal"]
        gam_pk, gam_uq = axes["game_signal"]
        act_pk, act_uq = axes["action_combat"]
        crt_pk, crt_uq = axes["court_signal"]

        # E. 正交轴交叉校正（消除核心易混淆边界）
        adj = np.zeros(len(CAT_IDS), dtype=np.float64)
        title_has_isekai = bool(re.search(r"异世界|異世界|转生|穿越到|穿梭至|前往异世界|被召唤.*异世界|第二轮的.*异世界", title_blob))
        title_has_court = bool(re.search(r"恶役|反派千金|反派大小姐|坏人大小姐|恶毒千金|解除婚约|退婚|毁婚|乙女游戏|女性向游戏|王妃|皇妃|贵妃|宠妃|后宫(?:之|的|秘|妃|幻华)|替身伯爵|伯爵与|公爵千金(?!的家庭教师)|侯爵千金", title_blob))
        title_has_game = bool(re.search(r"VRMMO|MMORPG|MMO|Online|线上游戏|网游|全潜行|虚拟世界", title_blob, re.I))
        title_has_mystery = bool(re.search(r"侦探|推理|事件簿|手帖|杀人|凶杀|密室|大逃杀|赌命游戏|死亡游戏|怪盗|鸣泣之时|悲鸣之时", title_blob))
        title_has_action_kw = bool(re.search(r"圣剑|魔导学园|吸血鬼|暗杀者|魔术学园|异能|超能力|学战|武装|退魔|驱魔", title_blob))

        # 0) 书名明确指向异世界/推理/战斗时的保护（防止通用奇幻词或通用校园词反向淹没）
        if title_has_isekai and not title_has_court and not title_has_game:
            adj[cat_to_idx["isekai"]] += 5.5
            adj[cat_to_idx["fantasy"]] -= 3.2
            adj[cat_to_idx["romcom"]] -= 2.5
        if title_has_mystery:
            adj[cat_to_idx["mystery_thriller"]] += 4.5
            adj[cat_to_idx["romcom"]] -= 3.2
        if title_has_action_kw and act_uq >= 4:
            adj[cat_to_idx["romcom"]] -= 3.0

        # 1) 异世界转生 vs 原生奇幻 vs 宫廷乙女 vs 网游
        if (ise_uq >= 3 and ise_pk >= 0.55) or (ise_uq >= 2 and ise_pk >= 1.1):
            if title_has_court or (crt_uq >= 9 and crt_pk >= 4.5 and not title_has_isekai):
                adj[cat_to_idx["romance_court"]] += 4.8
                adj[cat_to_idx["isekai"]] -= 2.0
            elif title_has_game or (gam_uq >= 8 and gam_pk >= 4.0 and not title_has_isekai):
                adj[cat_to_idx["vrmmo_game"]] += 4.5
                adj[cat_to_idx["isekai"]] -= 1.8
            else:
                boost = min(9.5, 3.0 + ise_uq * 0.78 + math.log1p(ise_pk) * 1.6)
                adj[cat_to_idx["isekai"]] += boost
                adj[cat_to_idx["fantasy"]] -= 2.4
        elif not title_has_isekai and ise_uq <= 1 and ise_pk < 0.35:
            # 几乎没有转生/穿越信号时，压制 isekai 避免吞掉原生剑魔法
            adj[cat_to_idx["isekai"]] -= 5.2
            if fan_uq >= 6 and fan_pk >= 2.5:
                adj[cat_to_idx["fantasy"]] += 2.6

        # 2) 现代日本 vs 原生奇幻/异世界
        if mod_uq >= 10 and mod_pk >= 4.5 and fan_uq <= 4:
            adj[cat_to_idx["fantasy"]] -= 4.5
            if not title_has_isekai and ise_uq <= 1:
                adj[cat_to_idx["isekai"]] -= 4.2
            if crt_uq <= 4:
                adj[cat_to_idx["romance_court"]] -= 3.8
            # 现代 + 强战斗 => 现代异能/学园战斗
            if act_uq >= 7 and act_pk >= 2.2:
                adj[cat_to_idx["urban_action"]] += 3.6
                adj[cat_to_idx["romcom"]] -= 1.8
        elif mod_uq >= 7 and fan_uq >= 5 and act_uq >= 6 and not title_has_isekai and ise_uq <= 2:
            # 现代校园 + 魔术/异能 + 战斗（如魔禁/魔劣/夏娜/DxD）
            adj[cat_to_idx["urban_action"]] += 4.6
            adj[cat_to_idx["fantasy"]] -= 2.0
            adj[cat_to_idx["romcom"]] -= 2.0
        elif fan_uq >= 10 and mod_uq <= 4 and mod_pk <= 1.2:
            # 纯异界/西幻世界观，压低现代类
            adj[cat_to_idx["romcom"]] -= 5.5
            adj[cat_to_idx["youth_slice"]] -= 4.2
            adj[cat_to_idx["urban_action"]] -= 3.5
            adj[cat_to_idx["supernatural_youth"]] -= 2.0

        # 3) 网游信号强
        if (gam_uq >= 6 and gam_pk >= 2.8) or (gam_uq >= 4 and gam_pk >= 5.0):
            if title_has_isekai and not title_has_game and gam_uq < 9:
                adj[cat_to_idx["vrmmo_game"]] += 1.5
            else:
                adj[cat_to_idx["vrmmo_game"]] += min(9.0, 2.5 + gam_uq * 0.6 + math.log1p(gam_pk) * 1.2)
                adj[cat_to_idx["fantasy"]] -= 1.5
        elif not title_has_game and gam_uq <= 1:
            adj[cat_to_idx["vrmmo_game"]] -= 4.0

        # 4) 宫廷贵族与乙女罗曼强信号（排除纯硬核战记仅因公爵/伯爵/王女误入）
        romance_court_core = sum(
            wc.get(w, 0)
            for w in ("婚约", "解除婚约", "未婚夫", "订婚", "政略结婚", "舞会", "茶会", "社交界",
                      "礼服", "淑女", "屈膝礼", "侍女", "女官", "宫女", "王妃", "皇妃", "贵妃",
                      "嫔妃", "妃子", "恶役", "乙女游戏", "女性向游戏", "溺爱", "宠爱", "娘娘", "奴婢", "臣妾", "本宫")
        )
        if ((crt_uq >= 7 and crt_pk >= 3.2) or (crt_uq >= 5 and crt_pk >= 5.5)) and (title_has_court or romance_court_core >= 6):
            if act_uq >= 9 and act_pk >= 4.0 and not title_has_court and romance_court_core < 12:
                adj[cat_to_idx["romance_court"]] += 0.5
            else:
                adj[cat_to_idx["romance_court"]] += min(8.5, 2.2 + crt_uq * 0.55 + math.log1p(crt_pk) * 1.2)
                if crt_pk >= 5.0 and romance_court_core >= 12:
                    adj[cat_to_idx["fantasy"]] -= 2.0
        elif not title_has_court and romance_court_core <= 2 and r["cn_archaic_per_k"] < 2.0:
            adj[cat_to_idx["romance_court"]] -= 4.0

        # 5) 中华古风后宫/宫廷 vs 军事
        if r["cn_archaic_per_k"] >= 3.5:
            adj[cat_to_idx["romcom"]] -= 3.8
            adj[cat_to_idx["urban_action"]] -= 2.5
            if crt_uq >= 4 and romance_court_core >= 4:
                adj[cat_to_idx["romance_court"]] += 3.5

        # 6) 文体与出版社微调
        if r["imprint_hint"] and any(fi.lower() in r["imprint_hint"].lower() for fi in FEMALE_IMPRINTS):
            adj[cat_to_idx["romance_court"]] += 3.5
        if r["jp_school_per_k"] >= 6.0 and fan_uq <= 3 and act_uq <= 3 and not title_has_mystery:
            adj[cat_to_idx["romcom"]] += 1.8
            adj[cat_to_idx["youth_slice"]] += 1.2
        if r["western_name_per_k"] >= 5.0 and mod_uq <= 4:
            adj[cat_to_idx["romcom"]] -= 3.2
            adj[cat_to_idx["yokai_occult"]] -= 3.2
            adj[cat_to_idx["youth_slice"]] -= 2.2
        # 轻奇幻超自然类词典偏泛，略作基准校准防止吸走普通校园恋爱/文艺
        adj[cat_to_idx["supernatural_youth"]] -= 2.4

        total_sc = t_scores * 1.18 + b_scores * 0.85 + adj
        rule_scores[idx] = total_sc
        rule_probs[idx] = softmax(total_sc, temp=3.1)

        # F. 多维副标签抽取
        work_tags: List[Tuple[str, str, float, str]] = []
        seen_tags: Set[str] = set()
        for tname in anchor_extra_tags:
            if tname in compiled_tag_title and tname not in seen_tags:
                grp = compiled_tag_title[tname][0]
                work_tags.append((tname, grp, 1.0, "anchor"))
                seen_tags.add(tname)

        for tname, (grp, treg, bwords, bmin) in compiled_tag_title.items():
            if tname in seen_tags:
                continue
            t_hit = bool(treg and treg.search(title_blob))
            b_cnt = sum(wc.get(w, 0) for w in bwords)
            b_uniq = sum(1 for w in bwords if wc.get(w, 0) > 0)
            # 归一化到每 12,000 字
            norm_cnt = b_cnt * (12000.0 / s_len)
            if t_hit and (norm_cnt >= max(1.0, bmin * 0.25) or grp == "trope"):
                strength = min(1.0, 0.72 + 0.04 * min(norm_cnt, 7))
                work_tags.append((tname, grp, round(strength, 3), "title+body" if b_cnt > 0 else "title"))
                seen_tags.add(tname)
            elif norm_cnt >= bmin and b_uniq >= (3 if tname == "和风" else (2 if len(bwords) >= 4 else 1)):
                # 防止单字/弱词误触发
                if tname == "后宫/多女主" and (r["cn_archaic_per_k"] >= 2.2 or title_has_court) and wc.get("修罗场", 0) == 0:
                    continue
                if tname == "纯爱/1v1" and norm_cnt < 18:
                    continue
                if tname == "辣妹" and wc.get("辣妹", 0) == 0:
                    continue
                if tname == "耽美/BL" and wc.get("耽美", 0) == 0 and norm_cnt < 6:
                    continue
                if tname == "义妹/兄妹" and wc.get("义妹", 0) + wc.get("继妹", 0) == 0 and norm_cnt < 16:
                    continue
                if tname == "喜剧/吐槽" and norm_cnt < 14:
                    continue
                if tname == "治愈/温馨" and norm_cnt < 18:
                    continue
                if tname == "催泪/胃痛" and norm_cnt < 15:
                    continue
                if tname == "暗黑/残酷" and norm_cnt < 16:
                    continue
                if tname == "热血/燃" and norm_cnt < 18:
                    continue
                if tname == "悬疑/烧脑" and norm_cnt < 15:
                    continue
                strength = min(0.95, 0.45 + 0.35 * math.tanh((norm_cnt - bmin) / max(bmin, 4)))
                work_tags.append((tname, grp, round(strength, 3), "body"))
                seen_tags.add(tname)

        work_tags.sort(key=lambda x: x[2], reverse=True)
        # 每部保留最多 8 个 trope + 3 个 tone，保持标签精炼高信噪比
        tropes = [t for t in work_tags if t[1] == "trope"][:8]
        tones = [t for t in work_tags if t[1] == "tone"][:3]
        tags_all.append(tropes + tones)

    print(f"    阶段 1 完成 ({time.time()-t1:.1f}s)")

    # 挑选高质量伪标签 + 黄金锚点作为半监督训练集
    print("[3/5] 阶段 2：jieba 分词与半监督 TF-IDF 集成校准...")
    t2 = time.time()

    # 构建或读取缓存的分词文档（书名 4x + 别名 3x + 卷名 1x + 正文前 6500 字）
    jieba_cache_path = os.path.join(meta_dir, "jieba_docs_cache.pkl")
    if os.path.exists(jieba_cache_path):
        with open(jieba_cache_path, "rb") as cf:
            docs = pickle.load(cf)
        if len(docs) == n_works:
            print(f"    已复用 jieba 分词缓存 ({time.time()-t2:.1f}s)")
        else:
            docs = []
    else:
        docs = []

    if not docs:
        for r in rows:
            aliases = " ".join(json.loads(r["aliases_json"]))
            vols = " ".join(json.loads(r["volume_names_json"])[:10])
            title_part = f"{r['primary_title']} " * 4 + (f"{aliases} " * 3 if aliases else "") + vols
            body_part = html.unescape(r["sample_text"] or "")[:6500]
            toks = [
                w for w in jieba.cut(title_part + " " + body_part)
                if w not in STOPWORDS and HAN_WORD_RE.match(w)
            ]
            docs.append(" ".join(toks))
        with open(jieba_cache_path, "wb") as cf:
            pickle.dump(docs, cf, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"    jieba 分词并缓存完成 ({time.time()-t2:.1f}s)")

    t3 = time.time()
    vec = TfidfVectorizer(
        token_pattern=r"(?u)\b\S+\b",
        min_df=3,
        max_df=0.72,
        max_features=65000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X = vec.fit_transform(docs)
    feature_names = np.array(vec.get_feature_names_out())
    print(f"    TF-IDF 矩阵: {X.shape} ({time.time()-t3:.1f}s)")

    # 选择高置信度种子训练集
    train_idx: List[int] = []
    train_y: List[int] = []
    train_w: List[float] = []
    per_cat_cands: Dict[int, List[Tuple[float, int]]] = collections.defaultdict(list)
    used_set: Set[int] = set()

    for i in range(n_works):
        is_anc, anc_cid, _ = anchor_flags[i]
        if is_anc:
            train_idx.append(i)
            train_y.append(cat_to_idx[anc_cid])
            train_w.append(2.2)
            used_set.add(i)
            continue
        sc = rule_scores[i]
        order = np.argsort(sc)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        margin = float(sc[top1] - sc[top2])
        p1 = float(rule_probs[i, top1])
        if margin >= 4.0 and p1 >= 0.42:
            per_cat_cands[top1].append((margin + p1 * 5.0, i))

    for ci in range(len(CAT_IDS)):
        cands = sorted(per_cat_cands[ci], reverse=True)
        # 若小类高置信种子不足 60 部，适度放宽 margin 补充到 60 部
        if len(cands) < 60:
            extra = []
            for i in range(n_works):
                if i in used_set:
                    continue
                sc = rule_scores[i]
                order = np.argsort(sc)[::-1]
                if int(order[0]) == ci:
                    margin = float(sc[order[0]] - sc[order[1]])
                    if margin >= 1.8:
                        extra.append((margin, i))
            seen_c = {x[1] for x in cands}
            for item in sorted(extra, reverse=True):
                if item[1] not in seen_c:
                    cands.append(item)
                if len(cands) >= 75:
                    break
        cap = 360
        for score_val, wi in cands[:cap]:
            if wi not in used_set:
                train_idx.append(wi)
                train_y.append(ci)
                train_w.append(1.0 if score_val >= 8.0 else 0.75)
                used_set.add(wi)

    train_idx_arr = np.array(train_idx)
    train_y_arr = np.array(train_y)
    train_w_arr = np.array(train_w)
    cnt_seed = collections.Counter(train_y_arr.tolist())
    print(f"    半监督训练集总量: {len(train_idx_arr)} / {n_works} (锚点 {sum(1 for a in anchor_flags if a[0])} 部)")
    print("    各类种子数:", {CAT_BY_ID[CAT_IDS[k]]["short"]: cnt_seed[k] for k in range(len(CAT_IDS))})

    # 5 折分层交叉验证评估
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_tr = X[train_idx_arr]
    oof_probs = np.zeros((len(train_idx_arr), len(CAT_IDS)), dtype=np.float64)
    for tr_i, va_i in skf.split(X_tr, train_y_arr):
        clf_lr = LogisticRegression(C=3.2, max_iter=800, class_weight="balanced")
        clf_lr.fit(X_tr[tr_i], train_y_arr[tr_i], sample_weight=train_w_arr[tr_i])
        p_lr = clf_lr.predict_proba(X_tr[va_i])

        clf_svc = LinearSVC(C=0.65, class_weight="balanced", random_state=42, dual="auto")
        clf_svc.fit(X_tr[tr_i], train_y_arr[tr_i], sample_weight=train_w_arr[tr_i])
        dec = clf_svc.decision_function(X_tr[va_i])
        p_svc = np.apply_along_axis(lambda v: softmax(v, temp=0.55), 1, dec)
        oof_probs[va_i] = 0.55 * p_lr + 0.45 * p_svc

    oof_pred = np.argmax(oof_probs, axis=1)
    cv_macro_f1 = f1_score(train_y_arr, oof_pred, average="macro")
    cv_acc = float(np.mean(oof_pred == train_y_arr))
    print(f"    5-Fold CV Accuracy={cv_acc:.4f}, Macro-F1={cv_macro_f1:.4f}")

    # 全量种子拟合最终集成模型（对训练集内样本用 out-of-fold 概率避免过拟合自证！）
    final_lr = LogisticRegression(C=3.2, max_iter=800, class_weight="balanced")
    final_lr.fit(X_tr, train_y_arr, sample_weight=train_w_arr)
    final_svc = LinearSVC(C=0.65, class_weight="balanced", random_state=42, dual="auto")
    final_svc.fit(X_tr, train_y_arr, sample_weight=train_w_arr)

    p_lr_all = final_lr.predict_proba(X)
    dec_all = final_svc.decision_function(X)
    p_svc_all = np.apply_along_axis(lambda v: softmax(v, temp=0.55), 1, dec_all)
    ml_probs = 0.55 * p_lr_all + 0.45 * p_svc_all
    # 训练集内替换为 OOF 概率以诚实反映冲突与置信度
    for pos, wi in enumerate(train_idx_arr):
        ml_probs[wi] = oof_probs[pos]

    # 提取每类最具区分度的 Top 30 特征词（基于 LogisticRegression 正权重）
    top_cat_keywords: Dict[str, List[Tuple[str, float]]] = {}
    for ci, cid in enumerate(CAT_IDS):
        coef = final_lr.coef_[ci]
        top_ids = np.argsort(coef)[::-1][:35]
        kws = []
        for fi in top_ids:
            w = str(feature_names[fi])
            if len(w) >= 2 and not w.isdigit():
                kws.append((w, round(float(coef[fi]), 3)))
            if len(kws) >= 30:
                break
        top_cat_keywords[cid] = kws

    print("[4/5] 动态融合规则与半监督模型概率，生成最终分类与受众标签...")
    final_records = []
    conflicts = []
    low_conf = []
    cat_counts = collections.Counter()
    source_counts = collections.Counter()

    for i, r in enumerate(rows):
        is_anc, anc_cid, _ = anchor_flags[i]
        sc = rule_scores[i]
        r_order = np.argsort(sc)[::-1]
        r_top1, r_top2 = int(r_order[0]), int(r_order[1])
        r_margin = float(sc[r_top1] - sc[r_top2])
        rp = rule_probs[i]
        mp = ml_probs[i]
        m_top1 = int(np.argmax(mp))

        ov = manual_overrides.get(r["raw_title"]) or manual_overrides.get(r["primary_title"])
        if ov and "category" in ov and ov["category"] in cat_to_idx:
            p_cid = ov["category"]
            fp = 0.5 * rp + 0.5 * mp
            s_order = [ci for ci in np.argsort(fp)[::-1] if CAT_IDS[ci] != p_cid]
            s_cid = CAT_IDS[int(s_order[0])]
            conf = 0.99
            dec_src = "manual_override"
            needs_rev = 0
        elif is_anc:
            p_cid = anc_cid
            fp = 0.5 * rp + 0.5 * mp
            s_order = [ci for ci in np.argsort(fp)[::-1] if CAT_IDS[ci] != p_cid]
            s_cid = CAT_IDS[int(s_order[0])]
            conf = 0.98
            dec_src = "anchor"
            needs_rev = 0
        else:
            # 按规则把握度动态分配融合权重
            if r_margin >= 9.0:
                w_rule = 0.78
                dec_src = "rule_high"
            elif r_margin >= 5.0:
                w_rule = 0.62
                dec_src = "hybrid_rule"
            elif r_margin >= 2.2:
                w_rule = 0.45
                dec_src = "hybrid"
            else:
                w_rule = 0.28
                dec_src = "ml_assisted"

            fp = w_rule * rp + (1.0 - w_rule) * mp
            f_order = np.argsort(fp)[::-1]
            p_idx, s_idx = int(f_order[0]), int(f_order[1])
            p_cid, s_cid = CAT_IDS[p_idx], CAT_IDS[s_idx]
            p1, p2 = float(fp[p_idx]), float(fp[s_idx])
            rel_dom = p1 / max(p1 + p2, 1e-6)  # 0.5 ~ 1.0
            agree_bonus = 0.14 if (r_top1 == m_top1 == p_idx) else (-0.05 if r_top1 != m_top1 else 0.0)
            conf = round(float(min(0.96, max(0.28, p1 * 0.55 + (rel_dom - 0.5) * 0.90 + agree_bonus + 0.12))), 4)

            is_conflict = (r_top1 != m_top1) and (float(mp[m_top1]) >= 0.42) and (r_margin >= 4.0)
            needs_rev = 1 if (conf < 0.45 or is_conflict) else 0
            if is_conflict:
                conflicts.append((
                    float(mp[m_top1]), r["work_id"], r["primary_title"],
                    CAT_IDS[r_top1], round(r_margin, 2),
                    CAT_IDS[m_top1], round(float(mp[m_top1]), 3),
                    p_cid, conf, r["txt_count"],
                ))
            if conf < 0.45:
                low_conf.append((
                    conf, r["work_id"], r["primary_title"], p_cid, s_cid,
                    r["txt_count"], html.unescape(r["opening_excerpt"])[:80],
                ))

        # 推断受众倾向 demographic
        tag_names = {t[0] for t in tags_all[i]}
        imp = (r["imprint_hint"] or "").lower()
        fem_score = 0.0
        male_score = 0.0
        if p_cid == "romance_court":
            fem_score += 3.0
        if "恶役千金/退婚" in tag_names or "耽美/BL" in tag_names:
            fem_score += 3.0
        if "西洋宫廷" in tag_names and r["female_self_per_k"] >= 0.2:
            fem_score += 1.5
        if any(fi.lower() in imp for fi in FEMALE_IMPRINTS):
            fem_score += 3.0
        if re.search(r"未婚夫|王子殿下|溺爱|宠爱|王妃|皇妃|贵妃|伯爵|恶役千金|反派大小姐|女性向|乙女", r["raw_title"]):
            fem_score += 2.5
        if r["female_self_per_k"] >= 0.5:
            fem_score += 1.5

        if "后宫/多女主" in tag_names or "辣妹" in tag_names or "龙傲天/无敌" in tag_names:
            male_score += 2.2
        if "义妹/兄妹" in tag_names and p_cid == "romcom":
            male_score += 1.5
        if re.search(r"美少女|女高中生|女友|女朋友|前女友|学姐|学妹|辣妹|后宫|妹控|败犬|邻座.*同学|校花|欧派", r["raw_title"]):
            male_score += 2.2
        if p_cid in ("urban_action", "romcom") and fem_score < 1.5:
            male_score += 1.2
        if p_cid == "isekai" and fem_score < 1.5 and "百合" not in tag_names:
            male_score += 1.0

        if fem_score >= 2.5 and fem_score > male_score + 0.5:
            demo = "女性向"
        elif male_score >= 2.0 and male_score > fem_score + 0.5:
            demo = "男性向"
        else:
            demo = "全年龄/中性"

        cat_counts[p_cid] += 1
        source_counts[dec_src] += 1

        # 可解释证据 JSON
        evidence = {
            "title_hits": title_hits_all[i],
            "body_top_primary": body_hits_all[i].get(p_cid, []),
            "body_top_secondary": body_hits_all[i].get(s_cid, []),
            "rule_top1": CAT_IDS[r_top1],
            "rule_margin": round(r_margin, 2),
            "rule_prob_primary": round(float(rp[cat_to_idx[p_cid]]), 4),
            "ml_top1": CAT_IDS[m_top1],
            "ml_prob_primary": round(float(mp[cat_to_idx[p_cid]]), 4),
            "axes": {k: [round(v[0], 2), v[1]] for k, v in axis_vals_all[i].items()},
        }

        final_records.append({
            "work_id": r["work_id"],
            "source_group": r["source_group"],
            "raw_title": r["raw_title"],
            "primary_title": r["primary_title"],
            "aliases_json": r["aliases_json"],
            "volume_names_json": r["volume_names_json"],
            "file_count": r["file_count"],
            "txt_count": r["txt_count"],
            "non_txt_count": r["non_txt_count"],
            "total_bytes": r["total_bytes"],
            "txt_bytes": r["txt_bytes"],
            "est_total_chars": r["est_total_chars"],
            "length_tier": length_tier(r["est_total_chars"]),
            "encoding": r["encoding"],
            "author_hint": r["author_hint"],
            "illustrator_hint": r["illustrator_hint"],
            "imprint_hint": r["imprint_hint"],
            "category_id": p_cid,
            "category_name": CAT_BY_ID[p_cid]["name"],
            "category_folder": CAT_BY_ID[p_cid]["folder"],
            "secondary_category_id": s_cid,
            "secondary_category_name": CAT_BY_ID[s_cid]["name"],
            "confidence": conf,
            "decision_source": dec_src,
            "needs_review": needs_rev,
            "demographic": demo,
            "pov": r["pov"],
            "pov_first_ratio": r["pov_first_ratio"],
            "dialogue_ratio": r["dialogue_ratio"],
            "avg_sentence_len": r["avg_sentence_len"],
            "short_para_ratio": r["short_para_ratio"],
            "excl_per_k": r["excl_per_k"],
            "quest_per_k": r["quest_per_k"],
            "ellipsis_per_k": r["ellipsis_per_k"],
            "dash_per_k": r["dash_per_k"],
            "western_name_per_k": r["western_name_per_k"],
            "jp_school_per_k": r["jp_school_per_k"],
            "jp_suffix_per_k": r["jp_suffix_per_k"],
            "noble_title_per_k": r["noble_title_per_k"],
            "cn_archaic_per_k": r["cn_archaic_per_k"],
            "trad_ratio": r["trad_ratio"],
            "name_style": r["name_style"],
            "tags": tags_all[i],
            "evidence_json": json.dumps(evidence, ensure_ascii=False),
            "opening_excerpt": html.unescape(r["opening_excerpt"] or ""),
            "classified_rel_dir": "",  # 解压归档步骤填充
        })

    # 写入 catalog.db（面向后续词义分析与 MCP 的正式索引库）
    print("[5/5] 写入 catalog.db / catalog.csv / catalog.jsonl / category_summary.json...")
    if os.path.exists(catalog_db):
        os.remove(catalog_db)
    cconn = sqlite3.connect(catalog_db)
    cconn.execute("PRAGMA journal_mode=WAL")
    cconn.executescript(
        """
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
            source_group TEXT NOT NULL,
            raw_title TEXT NOT NULL,
            primary_title TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            volume_names_json TEXT NOT NULL,
            file_count INTEGER NOT NULL,
            txt_count INTEGER NOT NULL,
            non_txt_count INTEGER NOT NULL,
            total_bytes INTEGER NOT NULL,
            txt_bytes INTEGER NOT NULL,
            est_total_chars INTEGER NOT NULL,
            length_tier TEXT NOT NULL,
            encoding TEXT NOT NULL,
            author_hint TEXT,
            illustrator_hint TEXT,
            imprint_hint TEXT,
            category_id TEXT NOT NULL,
            category_name TEXT NOT NULL,
            category_folder TEXT NOT NULL,
            secondary_category_id TEXT NOT NULL,
            secondary_category_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            decision_source TEXT NOT NULL,
            needs_review INTEGER NOT NULL,
            demographic TEXT NOT NULL,
            pov TEXT NOT NULL,
            pov_first_ratio REAL NOT NULL,
            dialogue_ratio REAL NOT NULL,
            avg_sentence_len REAL NOT NULL,
            short_para_ratio REAL NOT NULL,
            excl_per_k REAL NOT NULL,
            quest_per_k REAL NOT NULL,
            ellipsis_per_k REAL NOT NULL,
            dash_per_k REAL NOT NULL,
            western_name_per_k REAL NOT NULL,
            jp_school_per_k REAL NOT NULL,
            jp_suffix_per_k REAL NOT NULL,
            noble_title_per_k REAL NOT NULL,
            cn_archaic_per_k REAL NOT NULL,
            trad_ratio REAL NOT NULL,
            name_style TEXT NOT NULL,
            tags_text TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            opening_excerpt TEXT NOT NULL,
            classified_rel_dir TEXT NOT NULL,
            FOREIGN KEY (category_id) REFERENCES categories(category_id)
        );

        CREATE TABLE work_tags (
            work_id INTEGER NOT NULL,
            tag TEXT NOT NULL,
            tag_group TEXT NOT NULL,
            strength REAL NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (work_id, tag),
            FOREIGN KEY (work_id) REFERENCES works(work_id)
        );

        CREATE TABLE work_files (
            file_id INTEGER PRIMARY KEY,
            work_id INTEGER NOT NULL,
            zip_raw_filename TEXT NOT NULL,
            decoded_path TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            ext TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            sort_order INTEGER NOT NULL,
            extracted_rel_path TEXT DEFAULT '',
            FOREIGN KEY (work_id) REFERENCES works(work_id)
        );

        CREATE INDEX idx_works_cat ON works(category_id);
        CREATE INDEX idx_works_sec ON works(secondary_category_id);
        CREATE INDEX idx_works_demo ON works(demographic);
        CREATE INDEX idx_works_pov ON works(pov);
        CREATE INDEX idx_works_chars ON works(est_total_chars DESC);
        CREATE INDEX idx_wt_tag ON work_tags(tag);
        CREATE INDEX idx_wf_wid ON work_files(work_id);

        CREATE VIRTUAL TABLE works_fts USING fts5(
            work_id UNINDEXED,
            primary_title,
            aliases,
            tags_text,
            category_name,
            opening_excerpt,
            tokenize='unicode61'
        );
        """
    )

    cur = cconn.cursor()
    summary_cats = []
    for cinfo in CATEGORIES:
        cid = cinfo["id"]
        sub = [rec for rec in final_records if rec["category_id"] == cid]
        wc_n = len(sub)
        txt_n = sum(x["txt_count"] for x in sub)
        tot_ch = sum(x["est_total_chars"] for x in sub)
        avg_dlg = float(np.mean([x["dialogue_ratio"] for x in sub])) if sub else 0.0
        fp_share = float(np.mean([1.0 if x["pov"] == "第一人称" else 0.0 for x in sub])) if sub else 0.0
        avg_sl = float(np.mean([x["avg_sentence_len"] for x in sub])) if sub else 0.0
        avg_sp = float(np.mean([x["short_para_ratio"] for x in sub])) if sub else 0.0
        avg_ex = float(np.mean([x["excl_per_k"] for x in sub])) if sub else 0.0
        kws = top_cat_keywords[cid]
        cur.execute(
            """
            INSERT INTO categories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                cid, cinfo["folder"], cinfo["name"], cinfo["short"],
                cinfo["desc"], cinfo["style_note"], wc_n, txt_n, tot_ch,
                round(avg_dlg, 4), round(fp_share, 4), round(avg_sl, 2),
                round(avg_sp, 4), json.dumps(kws, ensure_ascii=False),
            ),
        )
        # 挑选代表作（优先锚点/高置信度且体量较大）
        reps = sorted(
            sub,
            key=lambda x: (
                1 if x["decision_source"] in ("anchor", "manual_override") else 0,
                x["confidence"] >= 0.75,
                x["est_total_chars"],
            ),
            reverse=True,
        )[:10]
        summary_cats.append({
            "id": cid,
            "folder": cinfo["folder"],
            "name": cinfo["name"],
            "short": cinfo["short"],
            "desc": cinfo["desc"],
            "style_note": cinfo["style_note"],
            "work_count": wc_n,
            "share_pct": round(wc_n * 100.0 / n_works, 2),
            "txt_file_count": txt_n,
            "total_est_chars": tot_ch,
            "total_est_yi_chars": round(tot_ch / 1e8, 3),
            "avg_dialogue_ratio": round(avg_dlg, 4),
            "first_person_share": round(fp_share, 4),
            "avg_sentence_len": round(avg_sl, 2),
            "avg_short_para_ratio": round(avg_sp, 4),
            "avg_excl_per_k": round(avg_ex, 2),
            "top_keywords": [w for w, _ in kws[:20]],
            "representatives": [x["primary_title"] for x in reps],
        })

    for rec in final_records:
        tags_text = " | ".join(t[0] for t in rec["tags"])
        cur.execute(
            """
            INSERT INTO works VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )
            """,
            (
                rec["work_id"], rec["source_group"], rec["raw_title"], rec["primary_title"],
                rec["aliases_json"], rec["volume_names_json"], rec["file_count"], rec["txt_count"],
                rec["non_txt_count"], rec["total_bytes"], rec["txt_bytes"], rec["est_total_chars"],
                rec["length_tier"], rec["encoding"], rec["author_hint"], rec["illustrator_hint"],
                rec["imprint_hint"], rec["category_id"], rec["category_name"], rec["category_folder"],
                rec["secondary_category_id"], rec["secondary_category_name"], rec["confidence"],
                rec["decision_source"], rec["needs_review"], rec["demographic"], rec["pov"],
                rec["pov_first_ratio"], rec["dialogue_ratio"], rec["avg_sentence_len"],
                rec["short_para_ratio"], rec["excl_per_k"], rec["quest_per_k"], rec["ellipsis_per_k"],
                rec["dash_per_k"], rec["western_name_per_k"], rec["jp_school_per_k"],
                rec["jp_suffix_per_k"], rec["noble_title_per_k"], rec["cn_archaic_per_k"],
                rec["trad_ratio"], rec["name_style"], tags_text, rec["evidence_json"],
                rec["opening_excerpt"], rec["classified_rel_dir"],
            ),
        )
        for tname, tgrp, tstr, tsrc in rec["tags"]:
            cur.execute(
                "INSERT INTO work_tags VALUES (?,?,?,?,?)",
                (rec["work_id"], tname, tgrp, tstr, tsrc),
            )
        aliases_str = " ".join(json.loads(rec["aliases_json"]))
        cur.execute(
            "INSERT INTO works_fts VALUES (?,?,?,?,?,?)",
            (rec["work_id"], rec["primary_title"], aliases_str, tags_text, rec["category_name"], rec["opening_excerpt"]),
        )

    cur.executemany(
        "INSERT INTO work_files VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (
                fr["file_id"], fr["work_id"], fr["zip_raw_filename"], fr["decoded_path"],
                fr["rel_path"], fr["ext"], fr["file_size"], fr["sort_order"], "",
            )
            for fr in file_rows
        ],
    )
    cconn.commit()
    cconn.close()

    # 导出 UTF-8 BOM CSV（方便 Excel 直接打开不乱码）
    csv_path = os.path.join(meta_dir, "catalog.csv")
    csv_cols = [
        "work_id", "category_folder", "category_name", "secondary_category_name",
        "confidence", "decision_source", "needs_review", "primary_title", "aliases",
        "source_group", "txt_count", "non_txt_count", "est_total_chars", "length_tier",
        "demographic", "pov", "dialogue_ratio", "avg_sentence_len", "short_para_ratio",
        "excl_per_k", "name_style", "tags", "encoding", "classified_rel_dir", "raw_title",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for rec in final_records:
            w.writerow({
                "work_id": rec["work_id"],
                "category_folder": rec["category_folder"],
                "category_name": rec["category_name"],
                "secondary_category_name": rec["secondary_category_name"],
                "confidence": rec["confidence"],
                "decision_source": rec["decision_source"],
                "needs_review": rec["needs_review"],
                "primary_title": rec["primary_title"],
                "aliases": " / ".join(json.loads(rec["aliases_json"])),
                "source_group": rec["source_group"],
                "txt_count": rec["txt_count"],
                "non_txt_count": rec["non_txt_count"],
                "est_total_chars": rec["est_total_chars"],
                "length_tier": rec["length_tier"],
                "demographic": rec["demographic"],
                "pov": rec["pov"],
                "dialogue_ratio": rec["dialogue_ratio"],
                "avg_sentence_len": rec["avg_sentence_len"],
                "short_para_ratio": rec["short_para_ratio"],
                "excl_per_k": rec["excl_per_k"],
                "name_style": rec["name_style"],
                "tags": " | ".join(t[0] for t in rec["tags"]),
                "encoding": rec["encoding"],
                "classified_rel_dir": rec["classified_rel_dir"],
                "raw_title": rec["raw_title"],
            })

    # 导出 JSONL
    jsonl_path = os.path.join(meta_dir, "catalog.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in final_records:
            obj = {
                "work_id": rec["work_id"],
                "primary_title": rec["primary_title"],
                "raw_title": rec["raw_title"],
                "aliases": json.loads(rec["aliases_json"]),
                "source_group": rec["source_group"],
                "category_id": rec["category_id"],
                "category_name": rec["category_name"],
                "category_folder": rec["category_folder"],
                "secondary_category_id": rec["secondary_category_id"],
                "secondary_category_name": rec["secondary_category_name"],
                "confidence": rec["confidence"],
                "decision_source": rec["decision_source"],
                "needs_review": bool(rec["needs_review"]),
                "demographic": rec["demographic"],
                "length_tier": rec["length_tier"],
                "txt_count": rec["txt_count"],
                "est_total_chars": rec["est_total_chars"],
                "stylometry": {
                    "pov": rec["pov"],
                    "pov_first_ratio": rec["pov_first_ratio"],
                    "dialogue_ratio": rec["dialogue_ratio"],
                    "avg_sentence_len": rec["avg_sentence_len"],
                    "short_para_ratio": rec["short_para_ratio"],
                    "excl_per_k": rec["excl_per_k"],
                    "quest_per_k": rec["quest_per_k"],
                    "ellipsis_per_k": rec["ellipsis_per_k"],
                    "dash_per_k": rec["dash_per_k"],
                    "name_style": rec["name_style"],
                },
                "tags": [{"tag": t[0], "group": t[1], "strength": t[2], "source": t[3]} for t in rec["tags"]],
                "evidence": json.loads(rec["evidence_json"]),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # 统计标签/受众/视角/体量分布
    tag_counter = collections.Counter()
    for rec in final_records:
        for t in rec["tags"]:
            tag_counter[t[0]] += 1
    demo_counter = collections.Counter(rec["demographic"] for rec in final_records)
    pov_counter = collections.Counter(rec["pov"] for rec in final_records)
    tier_counter = collections.Counter(rec["length_tier"] for rec in final_records)
    name_counter = collections.Counter(rec["name_style"] for rec in final_records)

    summary = {
        "total_works": n_works,
        "total_txt_files": sum(r["txt_count"] for r in final_records),
        "total_non_txt_files": sum(r["non_txt_count"] for r in final_records),
        "total_est_chars": sum(r["est_total_chars"] for r in final_records),
        "total_est_yi_chars": round(sum(r["est_total_chars"] for r in final_records) / 1e8, 3),
        "cv_accuracy": round(cv_acc, 4),
        "cv_macro_f1": round(cv_macro_f1, 4),
        "decision_sources": dict(source_counts),
        "needs_review_count": sum(r["needs_review"] for r in final_records),
        "conflict_count": len(conflicts),
        "low_conf_count": len(low_conf),
        "demographic_dist": dict(demo_counter),
        "pov_dist": dict(pov_counter),
        "length_tier_dist": dict(tier_counter),
        "name_style_dist": dict(name_counter),
        "top_tags": tag_counter.most_common(60),
        "categories": summary_cats,
    }
    summary_path = os.path.join(meta_dir, "category_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 打印核心分布
    print("\n================ 分类结果总览 ================")
    print(f"总作品: {n_works} | 估算总字数: {summary['total_est_yi_chars']} 亿字 | CV Acc={cv_acc:.4f} | Macro-F1={cv_macro_f1:.4f}")
    print(f"决策来源: {dict(source_counts)} | 冲突: {len(conflicts)} | 低置信度(<0.45): {len(low_conf)}")
    print(f"{'分类目录':<26} {'作品数':>6} {'占比':>6} {'亿字':>6} {'对话率':>6} {'第一人称':>7} {'均句长':>6}")
    for c in summary_cats:
        print(
            f"{c['folder']:<24} {c['work_count']:>6} {c['share_pct']:>5.1f}% "
            f"{c['total_est_yi_chars']:>6.2f} {c['avg_dialogue_ratio']*100:>5.1f}% "
            f"{c['first_person_share']*100:>6.1f}% {c['avg_sentence_len']:>6.1f}"
        )
    print("\n受众分布:", dict(demo_counter))
    print("视角分布:", dict(pov_counter))
    print("体量分布:", dict(tier_counter))
    print("\nTop 20 副标签:", tag_counter.most_common(20))

    print("\n=== 每类 Top 10 区分度特征词 (LogisticRegression) ===")
    for c in summary_cats:
        print(f"  [{c['short']}] " + "、".join(c["top_keywords"][:12]))

    print(f"\n总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
