# -*- coding: utf-8 -*-
"""
多维度语义分析阶段 1：多进程全量深层语言学特征提取 (semantic_extract.py)
对全部 3,777 部轻小说（samples.db 清洗正文）并行提取完全客观、零循环偏差的语言学特征：
1. POS 词性轮廓 (jieba.posseg)：12 类词性比例、V/N、A/V、D/V、实词率、按词性分槽词频(cap=6)
2. 句法强搭配 (Bigram)：动宾(v+n)、状动(a/d+v)、定名(a+n) (每部 cap=3)
3. 句法节奏与无词典物理信息密度：句长分位数/CV、相邻句长一阶自相关 lag1、长短骤切率、
   分句密度、段落 5 档长度分布、等长 6000 字 zlib 压缩熵、对话长度特征
4. 对话引导 4 态 (纯对话/动作引导/显式标签/段内混合) 与 6 类日轻修辞构式
5. 话语 5 态 (D对话 / A动作 / I心理 / S景物 / E设定) 静态占比与 5x5 马尔可夫转移计数
6. 开篇前 800 字“黄金钩子”起手类型 (对话直入/独白金句/景物氛围/设定背景/动作突发)

输出：
- ./data\metadata\semantic_raw.pkl (含分槽词频、搭配频次、清洗实词流，供分析阶段高速复用)
- ./data\metadata\semantic.db (SQLite，写入 work_linguistics 表)
"""

import collections
import html
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import sqlite3
import sys
import time
import zlib
from typing import Dict, List, Tuple

import numpy as np

from common import OUTPUT_ROOT_DEFAULT

# =====================================================================
# 文本结构与构式正则（仅刻画语言形式，不预设优劣价值）
# =====================================================================
DIALOGUE_SPAN_RE = re.compile(r"「[^「」\n]{1,600}」|『[^『』\n]{1,600}』|“[^“”\n]{1,600}”")
DIALOGUE_START_RE = re.compile(r"^[「『“\"]")
SENT_SPLIT_RE = re.compile(r"[。！？!?]+")
CLAUSE_SEP_RE = re.compile(r"[，,、；;：:]")
PURE_HAN_RE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")

# 显式对话标签（仅用于区分“有标签对话”vs“动作暗示对话”）
EXPLICIT_TAG_RE = re.compile(
    r"(?:说道|说着|问道|回答道|回答|答道|喊道|叫道|笑道|叹道|骂道|冷笑道|喃喃|嘟囔|"
    r"低声说|轻声说|小声说|大声说|笑着说|接着说|继续说|补充道|打断道|反问道|提醒道|嘀咕)"
)
# 6 类修辞/话语构式正则
SIMILE_RE = re.compile(
    r"(?:(?:就像|好像|宛如|宛若|有如|犹如|恰似|仿佛|彷佛|简直像)[^，。！？\n]{1,18}(?:一样|似的|般|一般)?|"
    r"[^，。！？\n]{1,10}(?:一般|似的|般的))"
)
PAREN_ASIDE_RE = re.compile(r"（[^（）\n]{2,60}）|\([^()\n]{2,60}\)")
DASH_CUT_RE = re.compile(r"—{2}|─{2}")
RHET_Q_RE = re.compile(r"(?:难道|才怪|才不是|算了吧|话说回来|顺带一提|顺便一提|怎么可能|哪有这种|开什么玩笑|姑且不论)")
HEDGING_RE = re.compile(r"(?:大概|也许|或许|似乎|好像|总觉得|说不定|稍微|略微|某种程度上|多半|恐怕|姑且)")
NEG_CONTRAST_RE = re.compile(r"(?:然而|但是|可是|不过|却|并非|即便|即使|哪怕|尽管|反而|其实|实际上|倒不如说|反倒|纵使)")

# 话语 5 态判别线索（非对话段落）
INNER_CLUE_RE = re.compile(
    r"(?:心想|觉得|认为|以为|意识到|心想|思考|思索|想起|回忆|记忆|脑海|心里|心中|内心|"
    r"疑惑|怀疑|犹豫|烦躁|不安|开心|悲伤|后悔|愧疚|寂寞|孤独|讨厌|喜欢|难道|或许|大概|"
    r"其实|说不定|忍不住|不由得|不禁|总觉得|算了|罢了|真糟糕|没办法|明明|为什么|怎么会)"
)
SCENE_CLUE_RE = re.compile(
    r"(?:天空|夕阳|黄昏|夜空|月光|阳光|微光|灯光|阴影|微风|寒风|雨声|细雨|雪花|云层|"
    r"街道|走廊|窗外|教室里|森林|草原|海面|河岸|屋顶|墙壁|地板|天花板|空气|气味|香气|"
    r"寂静|安静|喧嚣|温度|微凉|炎热|寒冷|夏季|春天|秋天|冬天|清晨|午后|傍晚|深夜|霓虹|"
    r"光晕|树叶|樱花|落叶|尘埃|雾气|色彩|苍白|绯红|蔚蓝|漆黑)"
)
EXPO_CLUE_RE = re.compile(
    r"(?:所谓|是指|乃是|也就是|换句话说|分为|体系|系统|机制|原理|规则|制度|历史|纪元|"
    r"年前|世纪|帝国|王国|大陆|组织|协会|机构|学院|都市|位于|拥有|被称为|称之为|通常|"
    r"一般而言|简单来说|顺带一提|众所周知|等级|属性|魔力|技能|经验值|能力值|设定)"
)

# 两岸常见异体/译词轻量归一（与 compare_corpora 保持一致，防止译词污染 POS 词库与词向量）
TW_NORM: Dict[str, str] = {
    "彷佛": "仿佛", "想像": "想象", "反覆": "反复", "网路": "网络", "国中": "初中",
    "公车": "公交车", "公尺": "米", "公分": "厘米", "计程车": "出租车", "脚踏车": "自行车",
    "软体": "软件", "硬体": "硬件", "萤幕": "屏幕", "资讯": "信息", "讯息": "消息",
    "简讯": "短信", "影片": "视频", "学姊": "学姐", "姊姊": "姐姐", "姊妹": "姐妹",
    "早安": "早上好", "超商": "便利店", "便利商店": "便利店", "身分": "身份", "外型": "外形",
    "机率": "概率", "品质": "质量", "水准": "水平", "数位": "数字", "雷射": "激光",
    "飞弹": "导弹", "伺服器": "服务器", "帐号": "账号", "课金": "氪金", "营运": "运营",
    "视窗": "窗口", "登入": "登录", "滑鼠": "鼠标", "计画": "计划", "纪录": "记录",
    "连络": "联系", "联络": "联系", "回覆": "回复", "吐嘈": "吐槽", "混帐": "混账",
    "没法": "没办法", "没辄": "没办法", "拚命": "拼命", "拚死": "拼死", "帐篷": "帐篷",
    "发觉": "发现", "着实": "实在",
}
# 纯繁体/港台异体字符过滤（注意：严禁包含简繁同形字如“魔”“著”！）
VARIANT_CHARS = set("裡麼為們說個會來對與這開關時後發學機國見動問無還進種實經頭長當體點從讓給師戰龍劍館園戀愛轉異臺妳佢姊拚")
POS_STOP = set(
    "第一 第二 第三 第四 第五 第六 第七 第八 第九 第十 一卷 二卷 三卷 四卷 序章 终章 尾声 后记 "
    "网译版 转自 [COMM_A] [COMMUNITY_A] 国度 录入 扫图 图源 校对 译者 翻译 润色 转载 仅供 试阅 "
    "插图 彩插 书签 目录 版权 实体书 文库版 文库本 简介 正文 章节 "
    "没有 不是 就是 也是 还是 只是 已经 正在 可以 应该 必须 能够 不会 不能 不要 是否 例如 "
    "什么 怎么 为什么 这样 那样 这个 那个 这些 那些 自己 我们 你们 他们 她们 它们 大家 别人 对方 "
    "一个 两个 三个 几个 时候 时间 地方 事情 东西 问题 情况 样子 感觉 意思 话语 声音 表情 "
    "知道 明白 觉得 认为 以为 看到 看见 听到 听见 想到 想起 说道 回答 问道 告诉 开始 结束 继续 "
    "出现 发生 变成 成为 出来 进去 起来 下去 过来 过去 回来 离开 一下 一点 一起 一边 一样"
    .split()
)
VOL_WORD_RE = re.compile(r"^第[一二三四五六七八九十百零两]+[卷章话部册集回幕节]?$|^上卷$|^下卷$|^外传$|^番外$|^短篇$")

STATES = ("D", "A", "I", "S", "E")
STATE_IDX = {s: i for i, s in enumerate(STATES)}


def _worker_init() -> None:
    """子进程初始化：静默加载 jieba.posseg 词典。"""
    import jieba
    import jieba.posseg as pseg
    jieba.setLogLevel(30)
    # 触发延迟加载
    list(pseg.cut("初始化分词"))


def _classify_paragraph_state(p: str) -> str:
    """将单段清洗正文客观归类为 5 个话语功能态：D对话 / I心理 / S景物 / E设定 / A动作。"""
    n = len(p)
    if n == 0:
        return "A"
    dlg_len = sum(len(m.group(0)) for m in DIALOGUE_SPAN_RE.finditer(p))
    if dlg_len / n >= 0.52 or (DIALOGUE_START_RE.match(p) and dlg_len >= 4):
        return "D"
    # 去掉段内少量引号后统计叙述线索
    narr = DIALOGUE_SPAN_RE.sub("", p)
    ln = max(len(narr), 1)
    i_hits = len(INNER_CLUE_RE.findall(narr))
    s_hits = len(SCENE_CLUE_RE.findall(narr))
    e_hits = len(EXPO_CLUE_RE.findall(narr))

    # 优先规则：明确设定/说明句特征（长段且无第一人称情绪，或含强定义词）
    if e_hits >= 2 and (e_hits >= i_hits + 1) and (ln >= 38 or re.search(r"所谓|是指|乃是|也就是|分为|被称为|称之为", narr)):
        return "E"
    if s_hits >= 2 and s_hits >= i_hits and s_hits >= e_hits:
        return "S"
    if i_hits >= 2 or (i_hits >= 1 and ("？" in narr or "！" in narr or narr.startswith(("我", "话说", "其实", "不过", "但是", "难道", "大概", "也许")))):
        return "I"
    if s_hits == 1 and ln <= 65 and not re.search(r"[他她我你].{0,4}(?:走|跑|看|抓|拿|挥|站|坐|笑|问|说|推|拉|打|转)", narr):
        return "S"
    if e_hits >= 1 and ln >= 65 and not re.search(r"我|他|她", narr[:20]):
        return "E"
    return "A"


def _classify_opening_hook(paras: List[str]) -> str:
    """判定开篇前 800 字的起手模式（5 选 1，结合首段与前 6 段主导功能）。"""
    head_paras = []
    acc = 0
    for p in paras:
        head_paras.append(p)
        acc += len(p)
        if acc >= 800 or len(head_paras) >= 12:
            break
    if not head_paras:
        return "动作/事件直入"

    st_list = [_classify_paragraph_state(p) for p in head_paras]
    first_st = st_list[0]
    top5 = st_list[:5]
    d_share = sum(1 for s in st_list[:6] if s == "D") / max(len(st_list[:6]), 1)

    if first_st == "D" or d_share >= 0.45:
        return "对话直入"
    if first_st == "E" or top5.count("E") >= 2 or (top5.count("E") == 1 and len(head_paras[0]) >= 65 and any(k in head_paras[0] for k in ("所谓", "年前", "世纪", "帝国", "王国", "大陆", "世界", "时代", "学院"))):
        return "设定/背景切入"
    if first_st == "S" or top5.count("S") >= 2 or (len(head_paras) >= 2 and st_list[1] == "S"):
        return "景物/氛围切入"
    if first_st == "I" or top5.count("I") >= 2 or (len(head_paras) >= 2 and st_list[1] == "I"):
        return "独白/内省切入"
    return "动作/事件直入"


def _map_pos_bucket(flag: str) -> str:
    """将 jieba ICTCLAS 词性标签合并为 12 个语篇分析大类。"""
    if not flag:
        return "other"
    c0 = flag[0]
    if flag in ("i", "l"):
        return "i_l"
    if c0 == "n":
        # 排除人名 nr 以减少角色名对通用名词统计的扰动，但计入词性总分布 n
        return "n"
    if c0 == "v":
        return "v"
    if c0 in ("a", "z"):
        return "a"
    if c0 == "d":
        return "d"
    if c0 == "r":
        return "r"
    if c0 == "c":
        return "c"
    if c0 == "u":
        return "u"
    if c0 == "o":
        return "o"
    if c0 == "e":
        return "e"
    if c0 == "t":
        return "t"
    if c0 in ("s", "f"):
        return "s_f"
    return "other"


def process_one_work(item: Tuple[int, str]) -> dict:
    """单部作品深层语言学特征提取工作函数（子进程执行）。"""
    import jieba.posseg as pseg

    wid, raw_sample = item
    text = html.unescape(raw_sample or "")
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    full_no_nl = "".join(paras)
    n_chars = len(full_no_nl)
    k = max(n_chars / 1000.0, 0.2)

    # 1. 物理信息熵（等长 6000 字符 zlib 压缩率，完全长度无关、零词典依赖！）
    if n_chars >= 6000:
        z_slice = full_no_nl[:6000].encode("utf-8")
    else:
        z_slice = full_no_nl.encode("utf-8")
    zlib_ratio = (len(zlib.compress(z_slice, level=6)) / len(z_slice)) if len(z_slice) >= 200 else 0.0

    # 2. 句法节奏动态：句长分布、相邻句长一阶自相关 lag1、长短骤切率、分句密度
    raw_sents = [s.strip() for s in SENT_SPLIT_RE.split(full_no_nl) if len(s.strip()) >= 2]
    sent_lens = np.array([min(len(s), 180) for s in raw_sents], dtype=np.float64)
    if len(sent_lens) >= 12:
        s_mean = float(np.mean(sent_lens))
        s_p25, s_p50, s_p75, s_p90 = [float(x) for x in np.percentile(sent_lens, [25, 50, 75, 90])]
        s_cv = float(np.std(sent_lens) / max(s_mean, 1.0))
        a0, a1 = sent_lens[:-1], sent_lens[1:]
        denom = float(np.std(a0) * np.std(a1))
        lag1_ac = float(np.corrcoef(a0, a1)[0, 1]) if denom > 1e-6 else 0.0
        if math.isnan(lag1_ac):
            lag1_ac = 0.0
        # 长短骤切率：长句(>=32)紧接短句(<=10) 或 短句(<=10)紧接长句(>=32)
        snaps = np.sum(((a0 >= 32) & (a1 <= 10)) | ((a0 <= 10) & (a1 >= 32)))
        rhythm_snap = float(snaps / len(a0))
        clauses_per_sent = float(np.mean([len(CLAUSE_SEP_RE.findall(s)) + 1 for s in raw_sents]))
    else:
        s_mean = s_p25 = s_p50 = s_p75 = s_p90 = s_cv = lag1_ac = rhythm_snap = clauses_per_sent = 0.0

    # 3. 段落 5 档长度分布
    np_cnt = max(len(paras), 1)
    p_lens = [len(p) for p in paras]
    p_tiny = sum(1 for x in p_lens if x <= 15) / np_cnt
    p_short = sum(1 for x in p_lens if 16 <= x <= 35) / np_cnt
    p_mid = sum(1 for x in p_lens if 36 <= x <= 80) / np_cnt
    p_long = sum(1 for x in p_lens if 81 <= x <= 160) / np_cnt
    p_xlong = sum(1 for x in p_lens if x > 160) / np_cnt

    # 4. 对话长度与对话引导 4 态
    dlg_spans = [m.group(0)[1:-1] for m in DIALOGUE_SPAN_RE.finditer(text) if len(m.group(0)) >= 3]
    if dlg_spans:
        dl_arr = np.array([len(x) for x in dlg_spans], dtype=np.float64)
        avg_dlg_len = float(np.mean(dl_arr))
        short_dlg_share = float(np.mean(dl_arr <= 8))
        long_dlg_share = float(np.mean(dl_arr >= 45))
    else:
        avg_dlg_len = short_dlg_share = long_dlg_share = 0.0

    # 话语 5 态序列 + 对话引导统计
    states = [_classify_paragraph_state(p) for p in paras]
    st_counts = collections.Counter(states)
    st_ratios = {s: st_counts[s] / np_cnt for s in STATES}

    # 5x5 转移计数
    trans = np.zeros((5, 5), dtype=np.int32)
    for idx in range(len(states) - 1):
        trans[STATE_IDX[states[idx]], STATE_IDX[states[idx + 1]]] += 1

    # 对话引导 4 态（针对所有含引号段落）
    dlg_bare = dlg_action = dlg_tag = dlg_inline = 0
    for idx, p in enumerate(paras):
        has_q = bool(DIALOGUE_SPAN_RE.search(p))
        if not has_q:
            continue
        if states[idx] == "D":
            # 纯对话段：检查前后邻段
            prev_p = paras[idx - 1] if idx > 0 else ""
            next_p = paras[idx + 1] if idx + 1 < len(paras) else ""
            prev_st = states[idx - 1] if idx > 0 else ""
            next_st = states[idx + 1] if idx + 1 < len(paras) else ""
            if EXPLICIT_TAG_RE.search(p) or (prev_st != "D" and EXPLICIT_TAG_RE.search(prev_p[-18:])) or (next_st != "D" and EXPLICIT_TAG_RE.search(next_p[:18])):
                dlg_tag += 1
            elif prev_st == "D" and (next_st == "D" or next_st == ""):
                dlg_bare += 1
            else:
                dlg_action += 1
        else:
            if EXPLICIT_TAG_RE.search(p):
                dlg_tag += 1
            else:
                dlg_inline += 1
    tot_dlg_p = max(dlg_bare + dlg_action + dlg_tag + dlg_inline, 1)

    # 5. 6 类修辞构式（每千字密度；反问/转折/模糊仅在去除对话后的叙述文本上算，避免误把角色台词当作者旁白！）
    narr_only = DIALOGUE_SPAN_RE.sub(" ", text)
    nk = max(len(narr_only) / 1000.0, 0.2)
    simile_pk = len(SIMILE_RE.findall(narr_only)) / nk
    paren_pk = len(PAREN_ASIDE_RE.findall(text)) / k
    dash_cut_pk = len(DASH_CUT_RE.findall(text)) / k
    rhet_q_pk = (len(RHET_Q_RE.findall(narr_only)) + narr_only.count("？") * 0.4) / nk
    hedging_pk = len(HEDGING_RE.findall(narr_only)) / nk
    neg_contrast_pk = len(NEG_CONTRAST_RE.findall(narr_only)) / nk

    # 6. 开篇钩子类型
    opening_hook = _classify_opening_hook(paras)

    # 7. jieba.posseg 词性标注（对前 7,200 字符执行，兼顾精度与 32 核极速！）
    pos_text = text[:7200]
    pos_counts = collections.Counter()
    tot_toks = 0

    # 分槽词频 (cap=6) 与 句法强搭配 (cap=3)
    slot_v = collections.Counter()
    slot_a = collections.Counter()
    slot_n = collections.Counter()
    slot_dc = collections.Counter()
    slot_oe = collections.Counter()
    slot_il = collections.Counter()
    col_vn = collections.Counter()
    col_adv = collections.Counter()
    col_an = collections.Counter()
    content_stream: List[str] = []

    prev_w = ""
    prev_f = ""
    for w, flag in pseg.cut(pos_text):
        w = w.strip()
        if not w:
            continue
        if flag == "x":
            prev_w = ""
            prev_f = ""
            continue
        bkt = _map_pos_bucket(flag)
        pos_counts[bkt] += 1
        tot_toks += 1

        wn = TW_NORM.get(w, w)
        is_clean_han = bool(PURE_HAN_RE.match(wn)) and not any(ch in VARIANT_CHARS for ch in wn) and not VOL_WORD_RE.match(wn)

        if is_clean_han and wn not in POS_STOP:
            if bkt == "v" and flag != "vshi":
                slot_v[wn] += 1
                content_stream.append(wn)
            elif bkt == "a":
                slot_a[wn] += 1
                content_stream.append(wn)
            elif bkt == "n" and flag not in ("nr", "nrfg", "nrt", "ns", "nt", "nz"):
                # 严格剔除 nr(人名)/ns(地名)/nt(机构名)/nz(专名)，只留纯通用名词！
                slot_n[wn] += 1
                content_stream.append(wn)
            elif bkt in ("d", "c"):
                slot_dc[wn] += 1
            elif bkt in ("o", "e"):
                slot_oe[wn] += 1
            elif bkt == "i_l":
                slot_il[wn] += 1
                content_stream.append(wn)
        elif bkt in ("o", "e") and len(wn) >= 1 and re.fullmatch(r"[\u4e00-\u9fff]{1,4}", wn) and not any(ch in VARIANT_CHARS for ch in wn):
            slot_oe[wn] += 1

        # 句法强搭配抽取（仅通用实词，彻底排除人名/专名 nr/ns/nt/nz！）
        if prev_w and is_clean_han and wn not in POS_STOP and prev_w not in POS_STOP:
            if prev_f == "v" and flag == "n":
                col_vn[f"{prev_w}+{wn}"] += 1
            elif prev_f in ("d", "a", "ad") and flag == "v":
                col_adv[f"{prev_w}+{wn}"] += 1
            elif prev_f in ("a", "z") and flag == "n":
                col_an[f"{prev_w}+{wn}"] += 1

        if is_clean_han and flag not in ("nr", "nrfg", "nrt", "ns", "nt", "nz"):
            prev_w = wn
            prev_f = flag
        else:
            prev_w = ""
            prev_f = ""

    tt = max(tot_toks, 1)
    pos_ratios = {
        b: round(pos_counts[b] / tt, 5)
        for b in ("n", "v", "a", "d", "r", "c", "u", "o", "e", "i_l", "t", "s_f")
    }
    v_n_ratio = pos_counts["v"] / max(pos_counts["n"], 1)
    a_v_ratio = pos_counts["a"] / max(pos_counts["v"], 1)
    d_v_ratio = pos_counts["d"] / max(pos_counts["v"], 1)
    content_ratio = sum(pos_counts[b] for b in ("n", "v", "a", "t", "s_f", "i_l")) / tt

    # 单书截断，防单书刷屏扭曲全库词义统计
    def cap_dict(c: collections.Counter, cap: int) -> Dict[str, int]:
        return {k_: min(v_, cap) for k_, v_ in c.items()}

    metrics = {
        "work_id": wid,
        "zlib_ratio": round(zlib_ratio, 5),
        "sent_mean": round(s_mean, 2),
        "sent_p25": round(s_p25, 1),
        "sent_p50": round(s_p50, 1),
        "sent_p75": round(s_p75, 1),
        "sent_p90": round(s_p90, 1),
        "sent_cv": round(s_cv, 4),
        "lag1_autocorr": round(lag1_ac, 4),
        "rhythm_snap_rate": round(rhythm_snap, 4),
        "clauses_per_sent": round(clauses_per_sent, 3),
        "para_tiny_share": round(p_tiny, 4),
        "para_short_share": round(p_short, 4),
        "para_mid_share": round(p_mid, 4),
        "para_long_share": round(p_long, 4),
        "para_xlong_share": round(p_xlong, 4),
        "avg_dlg_len": round(avg_dlg_len, 2),
        "short_dlg_share": round(short_dlg_share, 4),
        "long_dlg_share": round(long_dlg_share, 4),
        "dlg_bare_ratio": round(dlg_bare / tot_dlg_p, 4),
        "dlg_action_ratio": round(dlg_action / tot_dlg_p, 4),
        "dlg_tag_ratio": round(dlg_tag / tot_dlg_p, 4),
        "dlg_inline_ratio": round(dlg_inline / tot_dlg_p, 4),
        "simile_per_k": round(simile_pk, 3),
        "paren_aside_per_k": round(paren_pk, 3),
        "dash_cut_per_k": round(dash_cut_pk, 3),
        "rhet_q_per_k": round(rhet_q_pk, 3),
        "hedging_per_k": round(hedging_pk, 3),
        "neg_contrast_per_k": round(neg_contrast_pk, 3),
        "state_D": round(st_ratios["D"], 4),
        "state_A": round(st_ratios["A"], 4),
        "state_I": round(st_ratios["I"], 4),
        "state_S": round(st_ratios["S"], 4),
        "state_E": round(st_ratios["E"], 4),
        "opening_hook": opening_hook,
        "pos_n": pos_ratios["n"],
        "pos_v": pos_ratios["v"],
        "pos_a": pos_ratios["a"],
        "pos_d": pos_ratios["d"],
        "pos_r": pos_ratios["r"],
        "pos_c": pos_ratios["c"],
        "pos_u": pos_ratios["u"],
        "pos_o": pos_ratios["o"],
        "pos_e": pos_ratios["e"],
        "pos_il": pos_ratios["i_l"],
        "pos_t": pos_ratios["t"],
        "pos_sf": pos_ratios["s_f"],
        "v_n_ratio": round(v_n_ratio, 4),
        "a_v_ratio": round(a_v_ratio, 4),
        "d_v_ratio": round(d_v_ratio, 4),
        "content_ratio": round(content_ratio, 4),
    }

    return {
        "metrics": metrics,
        "trans": trans,
        "slots": {
            "v": cap_dict(slot_v, 6),
            "a": cap_dict(slot_a, 6),
            "n": cap_dict(slot_n, 6),
            "dc": cap_dict(slot_dc, 6),
            "oe": cap_dict(slot_oe, 6),
            "il": cap_dict(slot_il, 6),
        },
        "collocations": {
            "vn": cap_dict(col_vn, 3),
            "adv": cap_dict(col_adv, 3),
            "an": cap_dict(col_an, 3),
        },
        # 保留前 1200 个去专名通用实词，供 NMF 语义场与 PPMI-SVD 轻小说词向量使用
        "content_stream": content_stream[:1200],
    }


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    samples_db = os.path.join(meta_dir, "samples.db")
    sem_db = os.path.join(meta_dir, "semantic.db")
    raw_pkl = os.path.join(meta_dir, "semantic_raw.pkl")

    t0 = time.time()
    print("[1/3] 读取 samples.db 全部 3,777 部清洗采样正文...")
    sconn = sqlite3.connect(samples_db)
    items = sconn.execute("SELECT work_id, sample_text FROM works_raw ORDER BY work_id").fetchall()
    sconn.close()
    n = len(items)
    n_workers = min(16, max(4, (mp.cpu_count() or 8) // 2))
    print(f"    共 {n} 部作品，启动 {n_workers} 进程并行执行 jieba.posseg 与微观语篇提取...")

    results: List[dict] = []
    with mp.Pool(processes=n_workers, initializer=_worker_init) as pool:
        for idx, res in enumerate(pool.imap(process_one_work, items, chunksize=24), 1):
            results.append(res)
            if idx % 600 == 0 or idx == n:
                print(f"    进度: {idx}/{n} ({time.time()-t0:.1f}s)", flush=True)

    print("[2/3] 写入 semantic.db (work_linguistics 表)...")
    if os.path.exists(sem_db):
        os.remove(sem_db)
    conn = sqlite3.connect(sem_db)
    conn.execute("PRAGMA journal_mode=WAL")
    m_keys = list(results[0]["metrics"].keys())
    col_defs = []
    for k in m_keys:
        if k == "work_id":
            col_defs.append("work_id INTEGER PRIMARY KEY")
        elif k == "opening_hook":
            col_defs.append("opening_hook TEXT NOT NULL")
        else:
            col_defs.append(f"{k} REAL NOT NULL")
    col_defs.append("trans_json TEXT NOT NULL")
    conn.execute(f"CREATE TABLE work_linguistics ({', '.join(col_defs)})")

    placeholders = ",".join(["?"] * (len(m_keys) + 1))
    rows_ins = [
        tuple(r["metrics"][k] for k in m_keys) + (json.dumps(r["trans"].tolist()),)
        for r in results
    ]
    conn.executemany(f"INSERT INTO work_linguistics VALUES ({placeholders})", rows_ins)
    conn.commit()
    conn.close()

    print("[3/3] 缓存分槽词频、句法搭配与实词流至 semantic_raw.pkl...")
    with open(raw_pkl, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"完成！总耗时: {time.time()-t0:.1f}s | semantic.db={os.path.getsize(sem_db)/1024/1024:.1f} MB | semantic_raw.pkl={os.path.getsize(raw_pkl)/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
