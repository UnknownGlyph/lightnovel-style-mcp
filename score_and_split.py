# -*- coding: utf-8 -*-
"""
轻小说四维质量评估与「精华(elite) / 去精华(rest) / 整体(all)」三套切分脚本。
- 维度 A: fame_score (0~35)   权威口碑名录 + 补充归档市场信号 + 等效卷数对数存活分
- 维度 B: craft_score (0~40)  同主分类内稳健 Z-score 归一化的 12 项计算文笔指标
- 维度 C: edition_score (0~10) 台版实体/扫图/精校/网译/机翻/HTML残留检测
- 维度 D: integrity_score (0~15) 字数完整性 + 分类纯度 + 非剧本拆包/非极端纯对话
输出：
- 更新 metadata/catalog.db (新增 work_quality 表，works 表增加 quality_tier / is_elite / quality_score 等列)
- 导出 metadata/elite_catalog.csv, metadata/rest_catalog.csv, metadata/all_catalog.csv
- 可选 --build-dirs 参数：在 ./data\subsets\ 建立 NTFS 硬链接目录树（0 额外磁盘空间）
"""

import collections
import csv
import html
import json
import math
import os
import pickle
import re
import shutil
import sqlite3
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np

from common import OUTPUT_ROOT_DEFAULT
try:
    from elite_canon import lookup_canon  # 可选本地口碑锚点模块
except ImportError:
    def lookup_canon(*_a, **_kw): return ('', 0.0, '')

# =====================================================================
# 1. 文笔计算词典与正则
# =====================================================================
DIALOGUE_LINE_RE = re.compile(r"^[「『“\"（(]")
SENT_SPLIT_RE = re.compile(r"[。！？!?]+")
PUNCT_SPAM_RE = re.compile(r"[！!]{2,}|[？?]{2,}|[！!][？?]|[？?][！!]|…{3,}|\.{5,}")
SCRIPT_LINE_RE = re.compile(
    r"^(?:[\u4e00-\u9fffA-Za-z0-9·・]{1,8}[：:]\s*[^：:\n]{2,}|"
    r"[\u4e00-\u9fff]{2,5}[　 ]{1,4}[\u4e00-\u9fff「『“][^　 \n]{4,})$"
)
# 常见口语四字格（排除出“书面成语/雅词”统计）
COLLOQUIAL_4_BLACKLIST: Set[str] = set(
    "什么东西 什么时候 什么地方 什么事情 什么意思 怎么回事 怎么可能 怎么样啊 为什么会 "
    "没有办法 没有关系 没有问题 没有什么 不知道啊 不太清楚 不可思议 虽然如此 尽管如此 "
    "不管怎么 无论如何 换句话说 也就是说 顺便一提 总而言之 与此同时 另一方面 话虽如此 "
    "这么说来 那样的话 这样一来 这么一来 如果这样 果然如此 确实如此 的确如此 理所当然 "
    "一点也不 一点都没 稍微有点 稍微有些 非常感谢 实在抱歉 真的假的 不是吗啊 干什么啊 "
    "不好意思 对不起啊 没关系啦 怎么这样 才不是呢 那个家伙 这个家伙 这件事情 那件事情 "
    "这个时候 那个时候 这个地方 那个地方 这个世界 那个世界 下一瞬间 一瞬间就 不知为何 "
    "不知不觉 突然之间 忽然之间 慢慢地走 轻轻地点 微微一笑 忍不住笑 不由自主 大吃一惊"
    .split()
)

# 感官意象与精细微表情/肢体动作词（Show, Don't Tell）
SENSORY_WORDS: List[str] = [
    # 视觉光影色彩质感
    "光晕", "微光", "残阳", "夕晖", "暮色", "曦光", "逆光", "剪影", "阴影", "暗影", "斑驳",
    "苍白", "绯红", "猩红", "绀青", "琉璃", "琥珀", "银白", "漆黑", "湛蓝", "澄澈", "朦胧",
    "氤氲", "眩目", "刺眼", "闪烁", "折射", "倒映", "泛黄", "褪色", "锈迹", "裂纹", "尘埃",
    "雾气", "薄雾", "水汽", "涟漪", "波纹", "霓虹", "轮廓", "辉光", "苍穹", "晚霞", "星屑",
    # 听觉声响
    "沙沙", "咔嚓", "喀哒", "叮当", "嗡鸣", "低鸣", "嘶嘶", "淅沥", "轰鸣", "回响", "回荡",
    "寂静", "静谧", "喧嚣", "嘈杂", "蝉鸣", "脚步声", "呼吸声", "心跳声", "滴答", "呜咽", "低语",
    "呢喃", "沙哑", "清脆", "低沉", "干涩", "沉闷", "刺耳", "悠扬", "骤停", "嘎吱", "窸窣",
    # 嗅觉味觉
    "铁锈", "硝烟", "血腥", "潮湿", "霉味", "清香", "幽香", "香气", "焦味", "苦涩", "甘甜",
    "酸涩", "辛辣", "醇厚", "淡淡的香", "樟脑", "松香", "咖啡香", "青草", "泥土", "咸味", "茶香",
    # 触觉温度
    "冰凉", "冰冷", "微凉", "炽热", "灼热", "滚烫", "温热", "暖意", "寒意", "刺骨", "黏腻",
    "粗糙", "光滑", "细腻", "柔软", "坚硬", "湿润", "干燥", "发麻", "僵硬", "麻木", "颤栗",
    "战栗", "鸡皮疙瘩", "汗珠", "冷汗", "体温", "脉搏", "掌心", "指腹", "指尖",
    # 微表情与精准肢体动作
    "眉梢", "眉头", "皱眉", "蹙眉", "挑眉", "眼角", "眼眸", "瞳孔", "睫毛", "垂眸", "抬眸",
    "睨", "瞥", "抿唇", "咬唇", "嘴角", "唇瓣", "喉结", "咽了口", "吞咽", "耸肩", "侧首",
    "颔首", "攥紧", "握紧", "蜷缩", "颤抖", "痉挛", "僵住", "顿了顿", "停顿", "移开视线",
    "躲闪", "凝视", "注视", "攥", "摩挲", "轻叩", "敲击", "蜷", "倚靠", "俯身", "踮脚",
    "发梢", "锁骨", "肩胛", "后颈", "耳根", "耳垂", "鼻尖", "下颌", "胸腔", "肺部", "胃部",
]

# 空洞抽象情绪词（Tell）
ABSTRACT_EMO_WORDS: List[str] = [
    "开心", "高兴", "快乐", "愉快", "兴奋", "激动", "难过", "伤心", "悲伤", "痛苦", "生气",
    "愤怒", "气愤", "恼火", "害怕", "恐惧", "惊恐", "惊讶", "吃惊", "震惊", "震撼", "郁闷",
    "沮丧", "失望", "无聊", "烦躁", "紧张", "焦虑", "担心", "不安", "安心", "放心", "满足",
    "满意", "感动", "感激", "羞耻", "尴尬", "后悔", "遗憾", "委屈", "嫉妒", "羡慕", "讨厌",
    "厌恶", "绝望", "崩溃", "开心极了", "高兴极了", "非常生气", "十分惊讶",
]

# 流水账/水词/AI与初级作者高频陈词（Bloat）
BLOAT_WORDS: List[str] = [
    "然后", "接着", "于是", "总之", "非常", "十分", "特别", "真的", "简直", "竟然", "居然",
    "顿时", "不禁", "不由得", "忍不住", "缓缓", "轻轻", "微微", "淡淡", "仿佛", "宛如",
    "似乎", "好像", "的样子", "的感觉", "开口说道", "一下子", "一瞬间", "紧接着", "随后",
    "立马", "立刻", "马上", "赶紧", "急忙", "连忙", "果然", "确实", "实在是", "太好了",
]

# 单调对话标签词
SAID_WORDS: List[str] = [
    "说道", "说着", "问道", "回答道", "答道", "喊道", "叫道", "笑道", "叹道", "骂道", "冷笑道",
]

# 机械日译翻译腔
TR_ESE_RE = re.compile(
    r"(?:的[\u4e00-\u9fff]{1,5}的[\u4e00-\u9fff]{1,5}的|"
    r"进行了|成为了|做出了|给予了|受到了|产生了|被[\u4e00-\u9fff]{1,6}所|"
    r"[\u4e00-\u9fff]{2,6}的话[，,]|(?:喔|哟|呢)[。])"
)
# 常见高书面感四字成语/熟语精选正则（由 jieba 4字词 + 构词特征判定）
HAN4_RE = re.compile(r"^[\u4e00-\u9fff]{4}$")
# 排除含高频虚字/代词的四字非成语
WEAK_4_CHAR = set("的我你他她它这那了着过在有是就也都还很太最真好要会能把被让给向往从吗呢吧啊呀哦嗯喂")

SENSORY_RE = re.compile("|".join(re.escape(w) for w in sorted(set(SENSORY_WORDS), key=len, reverse=True)))
EMO_RE = re.compile("|".join(re.escape(w) for w in sorted(set(ABSTRACT_EMO_WORDS), key=len, reverse=True)))
BLOAT_RE = re.compile("|".join(re.escape(w) for w in sorted(set(BLOAT_WORDS), key=len, reverse=True)))
SAID_RE = re.compile("|".join(re.escape(w) for w in sorted(set(SAID_WORDS), key=len, reverse=True)))
DIALOGUE_SPAN_RE = re.compile(r"「[^「」\n]{1,600}」|『[^『』\n]{1,600}』|“[^“”\n]{1,600}”")
VOL_NUM_TITLE_RE = re.compile(r"[（(]\s*(\d+)\s*[-~～]\s*(\d+)")


def win_long_path(path: str) -> str:
    ap = os.path.abspath(path)
    if os.name == "nt" and not ap.startswith("\\\\?\\") and len(ap) >= 240:
        return "\\\\?\\" + ap
    return ap


def compute_mattr(tokens: List[str], window: int = 500) -> float:
    """计算 Moving-Average Type-Token Ratio (MATTR)，对文本长度完全鲁棒。"""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    counts: Dict[str, int] = collections.Counter(tokens[:window])
    uniq = len(counts)
    total_ttr = uniq / window
    steps = n - window
    for i in range(steps):
        out_w = tokens[i]
        in_w = tokens[i + window]
        if out_w != in_w:
            c_out = counts[out_w] - 1
            if c_out == 0:
                del counts[out_w]
                uniq -= 1
            else:
                counts[out_w] = c_out
            c_in = counts.get(in_w, 0)
            if c_in == 0:
                uniq += 1
            counts[in_w] = c_in + 1
        total_ttr += uniq / window
    return total_ttr / (steps + 1)


def robust_z(vals: np.ndarray, clip: float = 2.5) -> np.ndarray:
    """基于中位数与 IQR 的稳健 Z-score，抗极端异常值。"""
    med = np.median(vals)
    q75, q25 = np.percentile(vals, [75, 25])
    scale = (q75 - q25) / 1.349
    if scale < 1e-6:
        std = np.std(vals)
        scale = std if std > 1e-6 else 1.0
    return np.clip((vals - med) / scale, -clip, clip)


def scan_edition_signals(cls_root: str, conn: sqlite3.Connection) -> Dict[int, dict]:
    """快速扫描每部作品首卷（及若有第2卷则附扫第2卷）前 4KB 的版本/精校信号。"""
    work_txts: Dict[int, List[str]] = collections.defaultdict(list)
    for wid, erel in conn.execute(
        "SELECT work_id, extracted_rel_path FROM work_files WHERE ext='.txt' ORDER BY work_id, sort_order"
    ).fetchall():
        if erel and not erel.lower().endswith("说明.txt") and len(work_txts[wid]) < 2:
            work_txts[wid].append(erel)

    out: Dict[int, dict] = {}
    for wid, rels in work_txts.items():
        official = has_scan = has_proof = community_group = web_fan = is_mtl = has_html = 0
        for rel in rels:
            p = win_long_path(os.path.join(cls_root, *rel.split("/")))
            try:
                with open(p, "rb") as f:
                    raw = f.read(4096)
            except Exception:
                continue
            if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
                head = raw[:4094].decode("utf-16", errors="ignore")
            else:
                head = raw.decode("utf-8-sig", errors="ignore")
                if head.count("\ufffd") > 20:
                    head = raw.decode("gb18030", errors="ignore")
            h_top = head[:1400]
            if re.search(r"台版|台湾角川|尖端|东立|青文|四季|独步|皇冠|麦田|春天|轻文库|天闻角川|港版|实体|文库版", h_top):
                official = 1
            if re.search(r"扫图|图源", h_top):
                has_scan = 1
            if re.search(r"校对|精校|润色", h_top):
                has_proof = 1
            if re.search(r"精校组|校对组|字幕组", h_top):
                community_group = 1
            if re.search(r"网译|web版|网络版|自翻|生肉|试译", h_top, re.I):
                web_fan = 1
            if re.search(r"机翻|機翻|deepl|chatgpt|谷歌翻译|google翻译|百度翻译|彩云小译|有道翻译|脑补译", h_top, re.I):
                is_mtl = 1
            if re.search(r"&#\d{2,5};|&amp;|&quot;|&nbsp;", head):
                has_html = 1

        # 计算 edition_score (0~10)
        ed = 3.0  # 无声明中性基准（如补充归档合集常删去了单卷录入声明）
        if official:
            ed += 4.0
        if has_scan:
            ed += 1.2
        if has_proof:
            ed += 1.6
        if community_group:
            ed += 0.6
        if web_fan and not official:
            ed -= 1.8
        if has_html:
            ed -= 0.8
        if is_mtl:
            ed = 0.0
        ed = float(np.clip(ed, 0.0, 10.0))

        out[wid] = {
            "official_edition": official,
            "has_scan": has_scan,
            "has_proofread": has_proof,
            "community_group": community_group,
            "web_fan_tl": web_fan,
            "is_mtl": is_mtl,
            "has_html_entity": has_html,
            "edition_score": round(ed, 2),
        }
    return out


def compute_text_craft_metrics(sample_text: str, jieba_tokens: List[str]) -> dict:
    """计算单部作品的 14 项纯文本计算文笔指标。"""
    text = html.unescape(sample_text or "")
    n_chars = len(re.findall(r"\S", text))
    if n_chars < 200:
        return {
            "mattr_500": 0.0, "idiom_per_k": 0.0, "sent_len_cv": 0.0,
            "short_sent_share": 0.0, "long_sent_share": 0.0, "sensory_per_k": 0.0,
            "abstract_emo_per_k": 0.0, "show_tell_ratio": 0.5, "bloat_per_k": 0.0,
            "said_per_k": 0.0, "para_start_rep": 0.0, "dlg_narr_switch": 0.0,
            "max_consec_dlg": 0, "script_line_ratio": 0.0, "tr_ese_per_k": 0.0,
            "punct_spam_per_k": 0.0,
        }

    k = n_chars / 1000.0
    # 1. 词汇丰富度 MATTR (复用 jieba_docs_cache 的正文实词流，去除前面重复拼接的书名)
    # 书名在 cache 里重复了 4 次，跳过前 20 个 token 避免书名拉偏开头窗口
    body_toks = jieba_tokens[20:] if len(jieba_tokens) > 200 else jieba_tokens
    mattr_500 = compute_mattr(body_toks, window=450)

    # 2. 四字书面熟语/成语密度（从 jieba 分出的 4 汉字词中过滤口语与虚字词）
    idiom_cnt = 0
    for w in body_toks:
        if len(w) == 4 and HAN4_RE.match(w) and w not in COLLOQUIAL_4_BLACKLIST:
            if not any(ch in WEAK_4_CHAR for ch in w):
                idiom_cnt += 1
    # body_toks 对应 sample_text 前 ~6500 字
    tok_k = max(min(n_chars, 6500) / 1000.0, 0.5)
    idiom_per_k = idiom_cnt / tok_k

    # 3. 句长节奏变异系数 CV 与长短句分布
    sents = [len(s.strip()) for s in SENT_SPLIT_RE.split(text.replace("\n", "")) if len(s.strip()) >= 2]
    if len(sents) >= 10:
        arr = np.array(sents, dtype=np.float64)
        # 剔除极端 1% 异常长串（如无标点表格/目录）
        p99 = np.percentile(arr, 99)
        arr_c = arr[arr <= max(p99, 80)]
        mean_s = float(np.mean(arr_c)) if len(arr_c) else 20.0
        std_s = float(np.std(arr_c)) if len(arr_c) else 0.0
        sent_len_cv = std_s / max(mean_s, 1.0)
        short_sent_share = float(np.mean(arr_c <= 10))
        long_sent_share = float(np.mean(arr_c >= 38))
    else:
        sent_len_cv = 0.0
        short_sent_share = 0.0
        long_sent_share = 0.0

    # 4. 感官意象 vs 抽象情绪 (Show, Don't Tell)
    sensory_pk = len(SENSORY_RE.findall(text)) / k
    emo_pk = len(EMO_RE.findall(text)) / k
    show_tell = sensory_pk / (sensory_pk + emo_pk * 1.8 + 1.0)

    # 5. 流水账/水词与单调“说道”标签
    bloat_pk = len(BLOAT_RE.findall(text)) / k
    said_pk = len(SAID_RE.findall(text)) / k

    # 6. 段落节奏：段首重复、对话-叙述交替率、最大连续纯对话段、剧本行比例
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    n_p = len(paras)
    is_dlg = [bool(DIALOGUE_LINE_RE.match(p)) for p in paras]
    switches = sum(1 for i in range(1, n_p) if is_dlg[i] != is_dlg[i - 1])
    dlg_narr_switch = switches / max(n_p - 1, 1)

    max_consec_dlg = 0
    cur_d = 0
    for d in is_dlg:
        if d:
            cur_d += 1
            if cur_d > max_consec_dlg:
                max_consec_dlg = cur_d
        else:
            cur_d = 0

    narr_paras = [p for p, d in zip(paras, is_dlg) if not d and len(p) >= 6]
    if len(narr_paras) >= 8:
        same_adj = sum(1 for i in range(1, len(narr_paras)) if narr_paras[i][0] == narr_paras[i - 1][0])
        pron_start = sum(1 for p in narr_paras if p[0] in ("我", "他", "她", "然", "接", "于", "但"))
        para_start_rep = 0.6 * (same_adj / (len(narr_paras) - 1)) + 0.4 * (pron_start / len(narr_paras))
    else:
        para_start_rep = 0.25

    script_hits = sum(1 for p in paras if SCRIPT_LINE_RE.match(p) and not p.startswith(("第", "序", "终", "尾", "※", "●", "◆")))
    script_ratio = script_hits / max(n_p, 1)

    # 7. 日译翻译腔（仅统计非对话叙述段，避免误伤角色口癖）
    narr_blob = DIALOGUE_SPAN_RE.sub(" ", "\n".join(narr_paras))
    nk = max(len(narr_blob) / 1000.0, 0.4)
    tr_ese_pk = len(TR_ESE_RE.findall(narr_blob)) / nk

    # 8. 廉价情绪标点刷屏
    punct_spam_pk = len(PUNCT_SPAM_RE.findall(text)) / k

    return {
        "mattr_500": round(mattr_500, 4),
        "idiom_per_k": round(idiom_per_k, 2),
        "sent_len_cv": round(sent_len_cv, 4),
        "short_sent_share": round(short_sent_share, 4),
        "long_sent_share": round(long_sent_share, 4),
        "sensory_per_k": round(sensory_pk, 2),
        "abstract_emo_per_k": round(emo_pk, 2),
        "show_tell_ratio": round(show_tell, 4),
        "bloat_per_k": round(bloat_pk, 2),
        "said_per_k": round(said_pk, 2),
        "para_start_rep": round(para_start_rep, 4),
        "dlg_narr_switch": round(dlg_narr_switch, 4),
        "max_consec_dlg": int(max_consec_dlg),
        "script_line_ratio": round(script_ratio, 4),
        "tr_ese_per_k": round(tr_ese_pk, 2),
        "punct_spam_per_k": round(punct_spam_pk, 2),
    }


def estimate_volume_count(raw_title: str, txt_count: int, est_chars: int, source_group: str) -> float:
    """估算等效单行本卷数（兼容补充归档单文件合集，按每卷约 10 万字折算）。"""
    if source_group == "normal" and txt_count >= 2:
        return float(txt_count)
    m = VOL_NUM_TITLE_RE.search(raw_title)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if hi >= lo and hi <= 100:
            return float(hi - lo + 1)
    return max(float(txt_count), est_chars / 100_000.0)


def build_hardlink_subsets(out_root: str, conn: sqlite3.Connection) -> Tuple[int, int]:
    """在 subsets/ 下以 NTFS 硬链接构建 01_精华_elite 与 02_去精华_rest（0 额外磁盘空间）。"""
    cls_root = os.path.join(out_root, "classified")
    sub_root = os.path.join(out_root, "subsets")
    elite_root = os.path.join(sub_root, "01_精华_elite")
    rest_root = os.path.join(sub_root, "02_去精华_rest")

    # 清理旧 subsets 目录（硬链接删除绝不影响 classified/ 原文件！）
    if os.path.exists(sub_root):
        shutil.rmtree(sub_root)
    os.makedirs(elite_root, exist_ok=True)
    os.makedirs(rest_root, exist_ok=True)

    conn.row_factory = sqlite3.Row
    work_elite = {
        r["work_id"]: (r["is_elite"], r["quality_tier"], r["category_folder"])
        for r in conn.execute("SELECT work_id, is_elite, quality_tier, category_folder FROM works").fetchall()
    }
    files = conn.execute(
        "SELECT work_id, extracted_rel_path FROM work_files WHERE extracted_rel_path != ''"
    ).fetchall()

    # 预先创建 12 个主分类目录
    for _, _, cfolder in set(work_elite.values()):
        os.makedirs(os.path.join(elite_root, cfolder), exist_ok=True)
        os.makedirs(os.path.join(rest_root, cfolder), exist_ok=True)

    e_files = 0
    r_files = 0
    fallback_copy = 0
    for fr in files:
        wid = fr["work_id"]
        rel = fr["extracted_rel_path"]
        is_e, _, _ = work_elite[wid]
        src = win_long_path(os.path.join(cls_root, *rel.split("/")))
        dst_base = elite_root if is_e else rest_root
        dst = win_long_path(os.path.join(dst_base, *rel.split("/")))
        os.makedirs(win_long_path(os.path.dirname(dst)), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
            fallback_copy += 1
        if is_e:
            e_files += 1
        else:
            r_files += 1

    # 写清晰说明文件
    readme = os.path.join(sub_root, "_说明.txt")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            "轻小说三套对照语料目录说明\n"
            "====================================\n"
            "1. 01_精华_elite/   : 精华子集 (S殿堂 + A精选)，按 12 大主分类组织。\n"
            "2. 02_去精华_rest/  : 去精华子集 (B普通中坚 + C粗糙/边缘)，按 12 大主分类组织。\n"
            "3. ../classified/   : 整体全集 (all = elite + rest, 3,777 部)，按 12 大主分类组织。\n"
            "\n"
            "磁盘存储机制：\n"
            "- 本目录下文件通过同盘 NTFS 硬链接 (os.link) 指向 ../classified/ 中的对应文件，\n"
            "  占用 0 额外磁盘空间。\n"
            "- 安全提示：删除本目录中的任何文件/文件夹【不会】删除 ../classified/ 或 [CORPUS_ARCHIVE].zip；\n"
            "  但请勿原地直接覆盖修改文件内容（会同步修改硬链接目标），仅用于只读分析与检索。\n"
            f"- 统计：精华文件 {e_files} 个，去精华文件 {r_files} 个，降级复制 {fallback_copy} 个。\n"
        )
    return e_files, r_files


def export_subset_csv(path: str, rows: List[dict]) -> None:
    cols = [
        "work_id", "quality_tier", "is_elite", "quality_score",
        "fame_score", "craft_score", "edition_score", "integrity_score",
        "canon_grade", "selection_reason",
        "category_folder", "category_name", "primary_title",
        "source_group", "txt_count", "est_volumes", "est_total_chars",
        "official_edition", "has_proofread", "web_fan_tl", "is_mtl",
        "mattr_500", "idiom_per_k", "sent_len_cv", "sensory_per_k",
        "abstract_emo_per_k", "show_tell_ratio", "bloat_per_k", "said_per_k",
        "para_start_rep", "dlg_narr_switch", "script_line_ratio", "tr_ese_per_k",
        "punct_spam_per_k", "pov", "dialogue_ratio", "avg_sentence_len",
        "confidence", "tags_text", "classified_rel_dir",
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
    cls_root = os.path.join(out_root, "classified")
    catalog_db = os.path.join(meta_dir, "catalog.db")
    samples_db = os.path.join(meta_dir, "samples.db")
    jieba_cache = os.path.join(meta_dir, "jieba_docs_cache.pkl")
    ov_path = os.path.join(os.path.dirname(__file__), "elite_overrides.json")

    elite_overrides = {}
    if os.path.exists(ov_path):
        with open(ov_path, "r", encoding="utf-8") as f:
            elite_overrides = json.load(f)
        print(f"[信息] 已加载精华人工覆写表: {len(elite_overrides)} 条")

    t0 = time.time()
    print("[1/5] 读取 catalog.db、samples.db 与 jieba 分词缓存...")
    cconn = sqlite3.connect(catalog_db)
    cconn.row_factory = sqlite3.Row
    works = cconn.execute("SELECT * FROM works ORDER BY work_id").fetchall()
    n = len(works)

    sconn = sqlite3.connect(samples_db)
    sample_map = dict(sconn.execute("SELECT work_id, sample_text FROM works_raw").fetchall())
    sconn.close()

    with open(jieba_cache, "rb") as f:
        jieba_docs = pickle.load(f)
    assert len(jieba_docs) == n, "jieba 缓存长度与作品数不一致"

    print(f"[2/5] 扫描 {n} 部作品版本精校信号...")
    t1 = time.time()
    ed_map = scan_edition_signals(cls_root, cconn)
    print(f"    版本扫描完成 ({time.time()-t1:.2f}s)")

    print(f"[3/5] 计算 {n} 部作品 14 项纯文本计算文笔指标...")
    t2 = time.time()
    records: List[dict] = []
    for i, w in enumerate(works):
        wid = w["work_id"]
        toks = jieba_docs[i].split() if jieba_docs[i] else []
        cm = compute_text_craft_metrics(sample_map.get(wid, ""), toks)
        ed = ed_map.get(wid, {
            "official_edition": 0, "has_scan": 0, "has_proofread": 0,
            "community_group": 0, "web_fan_tl": 0, "is_mtl": 0, "has_html_entity": 0,
            "edition_score": 3.0,
        })
        aliases = json.loads(w["aliases_json"])
        canon = match_canon(w["primary_title"], w["raw_title"], aliases)
        canon_grade = canon[0] if canon else ""
        canon_sc = canon[1] if canon else 0.0
        canon_reason = canon[2] if canon else ""
        est_vols = estimate_volume_count(w["raw_title"], w["txt_count"], w["est_total_chars"], w["source_group"])

        # 维度 A: fame_score (0~35)
        # 市场存活分（对数饱和，最多 12 分；避免无名厕纸水 20 卷硬盖过经典短篇）
        surv_sc = min(12.0, 3.6 * math.log1p(max(est_vols - 1.0, 0.0)))
        cp_bonus = 14.0 if w["source_group"] != "normal" else 0.0
        if canon_grade == "S":
            fame_sc = 35.0
        elif canon_grade == "A":
            fame_sc = min(33.0, 24.5 + 0.45 * surv_sc + (2.0 if cp_bonus else 0.0))
        elif canon_grade == "B+":
            fame_sc = min(28.0, 16.0 + 0.65 * surv_sc + (3.0 if cp_bonus else 0.0))
        else:
            fame_sc = min(24.0, surv_sc + cp_bonus)

        # 维度 D: integrity_score (0~15)
        ec = w["est_total_chars"]
        if ec >= 150_000:
            len_sc = 7.0
        elif ec >= 80_000:
            len_sc = 5.5 + 1.5 * (ec - 80_000) / 70_000.0
        elif ec >= 40_000:
            len_sc = 3.0 + 2.5 * (ec - 40_000) / 40_000.0
        else:
            len_sc = max(0.5, 3.0 * ec / 40_000.0)
        conf_sc = 5.0 * float(np.clip(w["confidence"], 0.25, 1.0))
        struct_sc = 3.0
        if cm["script_line_ratio"] >= 0.22:
            struct_sc -= 5.0
        elif cm["script_line_ratio"] >= 0.10:
            struct_sc -= 2.0
        if w["dialogue_ratio"] > 0.72 or w["dialogue_ratio"] < 0.06:
            struct_sc -= 1.8
        if cm["max_consec_dlg"] >= 28:
            struct_sc -= 1.5
        integrity_sc = float(np.clip(len_sc + conf_sc + struct_sc, 0.0, 15.0))

        # 补充归档合集若未保留台版头声明，但确系实体引进作品，给予合理保底 edition_score
        ed_sc = ed["edition_score"]
        if w["source_group"] != "normal" and not ed["is_mtl"] and ed_sc < 7.0:
            ed_sc = 7.2

        rec = {
            "work_id": wid,
            "category_id": w["category_id"],
            "category_folder": w["category_folder"],
            "category_name": w["category_name"],
            "primary_title": w["primary_title"],
            "raw_title": w["raw_title"],
            "source_group": w["source_group"],
            "txt_count": w["txt_count"],
            "est_volumes": round(est_vols, 1),
            "est_total_chars": ec,
            "confidence": w["confidence"],
            "pov": w["pov"],
            "dialogue_ratio": w["dialogue_ratio"],
            "avg_sentence_len": w["avg_sentence_len"],
            "tags_text": w["tags_text"],
            "classified_rel_dir": w["classified_rel_dir"],
            "canon_grade": canon_grade,
            "canon_reason": canon_reason,
            "fame_score": round(fame_sc, 2),
            "edition_score": round(ed_sc, 2),
            "integrity_score": round(integrity_sc, 2),
            **ed,
            **cm,
        }
        rec["edition_score"] = round(ed_sc, 2)
        records.append(rec)
    print(f"    文笔指标计算完成 ({time.time()-t2:.2f}s)")

    # 维度 B: craft_score (0~40) — 同主分类内稳健 Z-score 归一化！
    print("[4/5] 同赛道归一化计算 craft_score 并执行 S/A/B/C 分层切分...")
    by_cat: Dict[str, List[int]] = collections.defaultdict(list)
    for i, r in enumerate(records):
        by_cat[r["category_id"]].append(i)

    for cid, idxs in by_cat.items():
        m_mattr = robust_z(np.array([records[i]["mattr_500"] for i in idxs]))
        # 四字熟语：对数平滑后 Z-score（防止堆砌辞藻霸榜）
        m_idiom = robust_z(np.log1p(np.array([records[i]["idiom_per_k"] for i in idxs])))
        # 句长 CV：黄金节奏区间 ~0.78~1.15（太均匀 <0.55 平铺直叙，极端 >1.6 多半是排版断行异常）
        cv_arr = np.array([records[i]["sent_len_cv"] for i in idxs])
        cv_qual = -np.abs(cv_arr - 0.92)
        m_cv = robust_z(cv_qual)
        m_sens = robust_z(np.log1p(np.array([records[i]["sensory_per_k"] for i in idxs])))
        m_show = robust_z(np.array([records[i]["show_tell_ratio"] for i in idxs]))
        m_bloat = -robust_z(np.array([records[i]["bloat_per_k"] for i in idxs]))
        m_said = -robust_z(np.log1p(np.array([records[i]["said_per_k"] for i in idxs])))
        m_prep = -robust_z(np.array([records[i]["para_start_rep"] for i in idxs]))
        # 对话-叙述交替率：适度高更好（惩罚纯台词/纯说明）
        m_sw = robust_z(np.array([records[i]["dlg_narr_switch"] for i in idxs]))
        m_trese = -robust_z(np.log1p(np.array([records[i]["tr_ese_per_k"] for i in idxs])))
        m_pspam = -robust_z(np.log1p(np.array([records[i]["punct_spam_per_k"] for i in idxs])))

        # 加权合成 raw_craft (均值约 0, 标准差约 ~1.0)
        raw_c = (
            0.24 * m_mattr
            + 0.11 * m_idiom
            + 0.11 * m_cv
            + 0.13 * m_sens
            + 0.08 * m_show
            + 0.12 * m_bloat
            + 0.05 * m_said
            + 0.05 * m_prep
            + 0.04 * m_sw
            + 0.04 * m_trese
            + 0.03 * m_pspam
        )
        # 映射到 0~40 分（中位数约 20 分，优秀 28~36 分，平庸 8~16 分）
        craft_arr = np.clip(20.0 + raw_c * 8.2, 2.0, 40.0)
        for pos, wi in enumerate(idxs):
            cs = float(craft_arr[pos])
            # 拆包剧本/机翻强制压低文笔分
            if records[wi]["is_mtl"]:
                cs = min(cs, 6.0)
            if records[wi]["script_line_ratio"] >= 0.22:
                cs = min(cs, 10.0)
            records[wi]["craft_score"] = round(cs, 2)
            records[wi]["quality_score"] = round(
                records[wi]["fame_score"] + cs + records[wi]["edition_score"] + records[wi]["integrity_score"],
                2,
            )

    # 计算同主分类内 craft_score 百分位
    for cid, idxs in by_cat.items():
        cs_vals = sorted(records[i]["craft_score"] for i in idxs)
        m_len = len(cs_vals)
        for wi in idxs:
            v = records[wi]["craft_score"]
            rank = sum(1 for x in cs_vals if x <= v)
            records[wi]["craft_pct_in_cat"] = round(rank / m_len, 4)

    # 分层切分：S / A / B / C
    # 目标：elite (S+A) 约占全库 15%~17% (约 580~650 部)，且每个主分类均衡保底 ≥12 部
    for r in records:
        r["quality_tier"] = ""
        r["is_elite"] = 0
        r["selection_reason"] = ""

    def hard_excluded(r: dict) -> bool:
        if r["is_mtl"]:
            return True
        if r["script_line_ratio"] >= 0.22:
            return True
        if r["est_total_chars"] < 35_000 and r["canon_grade"] != "S":
            return True
        return False

    # 0) 人工覆写优先
    for r in records:
        ov = elite_overrides.get(r["primary_title"]) or elite_overrides.get(r["raw_title"])
        if ov and ov.get("tier") in ("S", "A", "B", "C"):
            r["quality_tier"] = ov["tier"]
            r["is_elite"] = 1 if ov["tier"] in ("S", "A") else 0
            r["selection_reason"] = ov.get("reason", "人工核准覆写")

    # 1) S 级殿堂名录
    for r in records:
        if r["quality_tier"]:
            continue
        if r["canon_grade"] == "S" and not r["is_mtl"] and r["script_line_ratio"] < 0.22:
            r["quality_tier"] = "S"
            r["is_elite"] = 1
            r["selection_reason"] = f"殿堂名录S:{r['canon_reason']}"

    # 2) A 级：权威名录 A 级（排除机翻/拆包剧本与极低文笔）
    for r in records:
        if r["quality_tier"]:
            continue
        if hard_excluded(r):
            continue
        if r["canon_grade"] == "A" and r["craft_score"] >= 12.5:
            r["quality_tier"] = "A"
            r["is_elite"] = 1
            r["selection_reason"] = f"口碑名录A:{r['canon_reason']}"

    # 3) A 级：分赛道配额补足（每类目标 ~16%，小类保底 12 部）+ 纯文笔黑马（前 3.5% 台版佳作）
    for cid, idxs in by_cat.items():
        cat_n = len(idxs)
        target_e = max(min(12, int(cat_n * 0.35)), round(cat_n * 0.165))
        cur_e = sum(1 for wi in idxs if records[wi]["is_elite"] == 1)
        need = max(0, target_e - cur_e)

        pool = [
            wi for wi in idxs
            if not records[wi]["quality_tier"]
            and not hard_excluded(records[wi])
            and records[wi]["craft_score"] >= 17.0
            and records[wi]["confidence"] >= 0.45
        ]
        # 按综合质量分排序（兼顾文笔、精校、知名度/存活期）
        pool.sort(key=lambda wi: (records[wi]["quality_score"], records[wi]["craft_score"]), reverse=True)
        for wi in pool[:need]:
            r = records[wi]
            r["quality_tier"] = "A"
            r["is_elite"] = 1
            if r["canon_grade"] == "B+":
                r["selection_reason"] = f"名录B++综合优选:{r['canon_reason']}"
            elif r["source_group"] != "normal":
                r["selection_reason"] = "版权热门+综合优选"
            elif r["craft_pct_in_cat"] >= 0.88:
                r["selection_reason"] = f"赛道文笔Top{int((1-r['craft_pct_in_cat'])*100)+1}%+综合优选"
            else:
                r["selection_reason"] = "赛道综合分优选"

        # 额外文笔黑马通道：即使该类已达名录配额，仍纳入纯文本计算文笔极拔尖（Top 3%）且台版精校的中长篇
        dark_horses = [
            wi for wi in idxs
            if not records[wi]["quality_tier"]
            and not hard_excluded(records[wi])
            and records[wi]["official_edition"] == 1
            and records[wi]["craft_pct_in_cat"] >= 0.965
            and records[wi]["est_total_chars"] >= 120_000
            and records[wi]["confidence"] >= 0.62
        ]
        dark_horses.sort(key=lambda wi: records[wi]["craft_score"], reverse=True)
        cap_dh = max(1, min(6, cat_n // 110))
        for wi in dark_horses[:cap_dh]:
            r = records[wi]
            r["quality_tier"] = "A"
            r["is_elite"] = 1
            r["selection_reason"] = f"台版纯文笔黑马(craft={r['craft_score']:.1f})"

    # 4) 其余作品切分为 B（普通中坚）与 C（平庸/粗糙/边缘）
    rem_idxs = [i for i, r in enumerate(records) if not r["quality_tier"]]
    rem_scores = np.array([records[i]["quality_score"] for i in rem_idxs])
    b_cut = float(np.percentile(rem_scores, 42)) if len(rem_scores) else 40.0
    for wi in rem_idxs:
        r = records[wi]
        if r["is_mtl"]:
            r["quality_tier"] = "C"
            r["selection_reason"] = "标注机翻"
        elif r["script_line_ratio"] >= 0.22:
            r["quality_tier"] = "C"
            r["selection_reason"] = f"疑似剧本/拆包体({r['script_line_ratio']*100:.0f}%)"
        elif r["est_total_chars"] < 45_000:
            r["quality_tier"] = "C"
            r["selection_reason"] = "超短篇/单篇(<4.5万字)"
        elif (r["quality_score"] >= b_cut and r["craft_score"] >= 16.5) or r["canon_grade"] in ("A", "B+"):
            r["quality_tier"] = "B"
            r["selection_reason"] = (
                f"人气作但文笔偏口水(craft={r['craft_score']:.1f})"
                if r["canon_grade"] == "A"
                else "普通中坚"
            )
        else:
            r["quality_tier"] = "C"
            r["selection_reason"] = "文笔/版本偏弱或低纯度"

    # 写入 catalog.db
    print("[5/5] 写入 catalog.db (work_quality + works 扩展列) 并导出三套 CSV 清单...")
    existing_cols = {row[1] for row in cconn.execute("PRAGMA table_info(works)").fetchall()}
    add_cols = [
        ("quality_tier", "TEXT DEFAULT 'B'"),
        ("is_elite", "INTEGER DEFAULT 0"),
        ("quality_score", "REAL DEFAULT 0"),
        ("fame_score", "REAL DEFAULT 0"),
        ("craft_score", "REAL DEFAULT 0"),
        ("edition_score", "REAL DEFAULT 0"),
        ("official_edition", "INTEGER DEFAULT 0"),
    ]
    for col_name, col_def in add_cols:
        if col_name not in existing_cols:
            cconn.execute(f"ALTER TABLE works ADD COLUMN {col_name} {col_def}")

    cconn.executescript(
        """
        DROP TABLE IF EXISTS work_quality;
        CREATE TABLE work_quality (
            work_id INTEGER PRIMARY KEY,
            quality_tier TEXT NOT NULL,
            is_elite INTEGER NOT NULL,
            quality_score REAL NOT NULL,
            fame_score REAL NOT NULL,
            craft_score REAL NOT NULL,
            craft_pct_in_cat REAL NOT NULL,
            edition_score REAL NOT NULL,
            integrity_score REAL NOT NULL,
            canon_grade TEXT NOT NULL,
            canon_reason TEXT NOT NULL,
            selection_reason TEXT NOT NULL,
            est_volumes REAL NOT NULL,
            official_edition INTEGER NOT NULL,
            has_scan INTEGER NOT NULL,
            has_proofread INTEGER NOT NULL,
            community_group INTEGER NOT NULL,
            web_fan_tl INTEGER NOT NULL,
            is_mtl INTEGER NOT NULL,
            has_html_entity INTEGER NOT NULL,
            mattr_500 REAL NOT NULL,
            idiom_per_k REAL NOT NULL,
            sent_len_cv REAL NOT NULL,
            short_sent_share REAL NOT NULL,
            long_sent_share REAL NOT NULL,
            sensory_per_k REAL NOT NULL,
            abstract_emo_per_k REAL NOT NULL,
            show_tell_ratio REAL NOT NULL,
            bloat_per_k REAL NOT NULL,
            said_per_k REAL NOT NULL,
            para_start_rep REAL NOT NULL,
            dlg_narr_switch REAL NOT NULL,
            max_consec_dlg INTEGER NOT NULL,
            script_line_ratio REAL NOT NULL,
            tr_ese_per_k REAL NOT NULL,
            punct_spam_per_k REAL NOT NULL,
            FOREIGN KEY (work_id) REFERENCES works(work_id)
        );
        CREATE INDEX IF NOT EXISTS idx_works_elite ON works(is_elite);
        CREATE INDEX IF NOT EXISTS idx_works_tier ON works(quality_tier);
        CREATE INDEX IF NOT EXISTS idx_works_qscore ON works(quality_score DESC);
        CREATE INDEX IF NOT EXISTS idx_wq_tier ON work_quality(quality_tier);
        """
    )

    cconn.executemany(
        """
        INSERT INTO work_quality VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
        """,
        [
            (
                r["work_id"], r["quality_tier"], r["is_elite"], r["quality_score"],
                r["fame_score"], r["craft_score"], r["craft_pct_in_cat"], r["edition_score"],
                r["integrity_score"], r["canon_grade"], r["canon_reason"], r["selection_reason"],
                r["est_volumes"], r["official_edition"], r["has_scan"], r["has_proofread"],
                r["community_group"], r["web_fan_tl"], r["is_mtl"], r["has_html_entity"],
                r["mattr_500"], r["idiom_per_k"], r["sent_len_cv"], r["short_sent_share"],
                r["long_sent_share"], r["sensory_per_k"], r["abstract_emo_per_k"],
                r["show_tell_ratio"], r["bloat_per_k"], r["said_per_k"], r["para_start_rep"],
                r["dlg_narr_switch"], r["max_consec_dlg"], r["script_line_ratio"],
                r["tr_ese_per_k"], r["punct_spam_per_k"],
            )
            for r in records
        ],
    )
    cconn.executemany(
        """
        UPDATE works SET quality_tier=?, is_elite=?, quality_score=?, fame_score=?,
                         craft_score=?, edition_score=?, official_edition=?
        WHERE work_id=?
        """,
        [
            (
                r["quality_tier"], r["is_elite"], r["quality_score"], r["fame_score"],
                r["craft_score"], r["edition_score"], r["official_edition"], r["work_id"],
            )
            for r in records
        ],
    )
    cconn.commit()

    # 导出三套清单 CSV
    sorted_all = sorted(records, key=lambda x: ({"S": 0, "A": 1, "B": 2, "C": 3}[x["quality_tier"]], -x["quality_score"]))
    sorted_elite = [r for r in sorted_all if r["is_elite"] == 1]
    sorted_rest = [r for r in sorted_all if r["is_elite"] == 0]
    export_subset_csv(os.path.join(meta_dir, "all_catalog.csv"), sorted_all)
    export_subset_csv(os.path.join(meta_dir, "elite_catalog.csv"), sorted_elite)
    export_subset_csv(os.path.join(meta_dir, "rest_catalog.csv"), sorted_rest)

    if build_dirs:
        tb = time.time()
        print("    正在以 NTFS 硬链接构建 subsets/01_精华_elite 与 subsets/02_去精华_rest ...")
        ef, rf = build_hardlink_subsets(out_root, cconn)
        print(f"    硬链接构建完成: elite={ef} 文件, rest={rf} 文件 ({time.time()-tb:.2f}s)")

    cconn.close()

    # 打印统计摘要
    tc = collections.Counter(r["quality_tier"] for r in records)
    e_chars = sum(r["est_total_chars"] for r in sorted_elite)
    r_chars = sum(r["est_total_chars"] for r in sorted_rest)
    a_chars = e_chars + r_chars
    print("\n================ 四维质量分层总览 ================")
    print(f"S 殿堂精华: {tc['S']:>4} | A 精选精华: {tc['A']:>4} | B 普通中坚: {tc['B']:>4} | C 粗糙边缘: {tc['C']:>4}")
    print(
        f"精华 (elite): {len(sorted_elite):>4} 部 ({len(sorted_elite)*100/n:.1f}%), {e_chars/1e8:.2f} 亿字 ({e_chars*100/a_chars:.1f}%)"
    )
    print(
        f"去精华 (rest): {len(sorted_rest):>4} 部 ({len(sorted_rest)*100/n:.1f}%), {r_chars/1e8:.2f} 亿字 ({r_chars*100/a_chars:.1f}%)"
    )
    print(f"整体 (all)   : {n:>4} 部 (100.0%), {a_chars/1e8:.2f} 亿字 (100.0%)")

    print(f"\n{'分类目录':<26} {'总数':>5} {'S':>4} {'A':>4} {'精华':>5} {'精华%':>6} {'去精华':>6} {'精华亿字%':>8}")
    for cfolder in sorted({r["category_folder"] for r in records}):
        sub = [r for r in records if r["category_folder"] == cfolder]
        s_n = sum(1 for r in sub if r["quality_tier"] == "S")
        a_n = sum(1 for r in sub if r["quality_tier"] == "A")
        e_n = s_n + a_n
        c_tot = sum(r["est_total_chars"] for r in sub)
        c_el = sum(r["est_total_chars"] for r in sub if r["is_elite"] == 1)
        print(
            f"{cfolder:<24} {len(sub):>5} {s_n:>4} {a_n:>4} {e_n:>5} "
            f"{e_n*100/len(sub):>5.1f}% {len(sub)-e_n:>6} {c_el*100/max(c_tot,1):>7.1f}%"
        )

    print("\n=== 四档单调趋势快速校验 (均值) ===")
    print(f"{'档位':<6} {'部数':>5} {'总分':>6} {'文笔':>6} {'MATTR':>7} {'成语/k':>6} {'感官/k':>6} {'水词/k':>6} {'句长CV':>6} {'台版%':>6} {'剧本%':>6}")
    for gname, gset in [
        ("S", [r for r in records if r["quality_tier"] == "S"]),
        ("A", [r for r in records if r["quality_tier"] == "A"]),
        ("B", [r for r in records if r["quality_tier"] == "B"]),
        ("C", [r for r in records if r["quality_tier"] == "C"]),
        ("精华", sorted_elite),
        ("去精华", sorted_rest),
        ("整体", sorted_all),
    ]:
        if not gset:
            continue
        print(
            f"{gname:<6} {len(gset):>5} "
            f"{np.mean([r['quality_score'] for r in gset]):>6.1f} "
            f"{np.mean([r['craft_score'] for r in gset]):>6.1f} "
            f"{np.mean([r['mattr_500'] for r in gset]):>7.4f} "
            f"{np.mean([r['idiom_per_k'] for r in gset]):>6.2f} "
            f"{np.mean([r['sensory_per_k'] for r in gset]):>6.2f} "
            f"{np.mean([r['bloat_per_k'] for r in gset]):>6.2f} "
            f"{np.mean([r['sent_len_cv'] for r in gset]):>6.3f} "
            f"{np.mean([r['official_edition'] for r in gset])*100:>5.1f}% "
            f"{np.mean([r['script_line_ratio'] for r in gset])*100:>5.1f}%"
        )
    print(f"\n总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
