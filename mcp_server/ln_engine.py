# -*- coding: utf-8 -*-
"""
轻小说多维度语义与文风辅助核心引擎 (ln_engine.py)

设计原则：
1. 100% 遵循方案 A（「文风原型 × 题材语汇」正交解耦矩阵）与防循环交叉验证结论；
2. 所有语言学指标提取算法与 semantic_extract.py 完全同源，确保草稿评估与 3,777 部语料处于同一坐标系；
3. 自动热加载 `<DATA_ROOT>/semantic/mcp_style_decision.json`（默认优先挂载内置 `pretrained_data/`，也可由 `LIGHTNOVEL_DATA_ROOT` 或 `--data-root` 覆盖）；
4. 全程零 stdout 打印（避免污染 MCP stdio JSON-RPC 通道），SQLite 只读安全访问，毫秒级响应。
"""

import collections
import html
import json
import logging
import math
import os
import re
import sqlite3
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

def _resolve_default_data_root() -> str:
    env_val = os.environ.get("LIGHTNOVEL_DATA_ROOT")
    if env_val:
        return env_val
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pretrained = os.path.join(repo_root, "pretrained_data")
    if os.path.exists(os.path.join(pretrained, "metadata", "catalog.db")):
        return pretrained
    return "./data"


DEFAULT_DATA_ROOT = _resolve_default_data_root()

# =====================================================================
# 与 semantic_extract.py 完全同源的语言学解析正则
# =====================================================================
# 与 classify_novels.py / score_and_split.py 完全同源的 MATTR 实词过滤规则（彻底消除与全库基线 0.16 偏差！）
MATTR_WORD_RE = re.compile(r"^[\u4e00-\u9fff]{2,8}$|^[A-Za-z][A-Za-z0-9]{1,10}$")
MATTR_STOPWORDS = set(
    "的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 自己 什么 这样 那样 "
    "因为 所以 如果 虽然 但是 不过 还是 已经 只是 怎么 为什么 这里 那里 这个 那个 这些 那些 "
    "可以 应该 必须 能够 不会 不能 不要 不是 非常 比较 稍微 果然 确实 大概 也许 可能 似乎 "
    "好像 觉得 认为 知道 明白 看到 听到 说道 回答 问道 想到 看着 笑着 叹气 声音 表情 眼神 "
    "时候 时间 地方 事情 东西 问题 关系 情况 样子 感觉 心情 意思 话语 突然 立刻 马上 渐渐 "
    "慢慢 终于 再次 依然 一直 总是 经常 从来 几乎 完全 一边 一起 一样 一下 一点 "
    "开始 结束 继续 出现 发生 变成 成为 出来 进去 起来 下去 过来 过去 回来 离开 站着 坐着 "
    "第一 第二 第三 大家 所有 任何 彼此 双方 对方 面前 眼前 身边 周围 背后 里面 外面 上面 下面 "
    "之前 之后 现在 刚才 今天 明天 昨天 晚上 早上 中午 夜晚 然后 接着 于是 而且 甚至 "
    "即使 就算 无论 不管 只要 只有 既然 反而 却 也 又 再 很 更 最".split()
)

# 兼容日轻直角引号「」『』、中文弯引号“”及常见 ASCII 英文半角引号"..."
DIALOGUE_SPAN_RE = re.compile(r'「[^「」\n]{1,600}」|『[^『』\n]{1,600}』|“[^“”\n]{1,600}”|"[^"\n]{1,600}"')
DIALOGUE_START_RE = re.compile(r"^[「『“\"]")
SENT_SPLIT_RE = re.compile(r"[。！？!?]+")
CLAUSE_SEP_RE = re.compile(r"[，,、；;：:]")
PUNCT_SPAM_RE = re.compile(r"[！!？?]{2,}|(?:……|\.{3,})\s*[！!？?]+|[！!？?]+\s*(?:……|\.{3,})")
FIRST_POV_RE = re.compile(r"(?:我|咱们|俺|本小姐|本大爷|在下|吾辈)")
THIRD_POV_RE = re.compile(r"(?:他|她|少年|少女|青年|男子|女子)")

EXPLICIT_TAG_RE = re.compile(
    r"(?:说道|说着|问道|回答道|回答|答道|喊道|叫道|笑道|叹道|骂道|冷笑道|喃喃|嘟囔|"
    r"低声说|轻声说|小声说|大声说|笑着说|接着说|继续说|补充道|打断道|反问道|提醒道|嘀咕)"
)
SIMILE_RE = re.compile(
    r"(?:(?:就像|好像|宛如|宛若|有如|犹如|恰似|仿佛|彷佛|简直像)[^，。！？\n]{1,18}(?:一样|似的|般|一般)?|"
    r"[^，。！？\n]{1,10}(?:一般|似的|般的))"
)
PAREN_ASIDE_RE = re.compile(r"（[^（）\n]{2,60}）|\([^()\n]{2,60}\)")
DASH_CUT_RE = re.compile(r"—{2}|─{2}")
RHET_Q_RE = re.compile(r"(?:难道|才怪|才不是|算了吧|话说回来|顺带一提|顺便一提|怎么可能|哪有这种|开什么玩笑|姑且不论)")
HEDGING_RE = re.compile(r"(?:大概|也许|或许|似乎|好像|总觉得|说不定|稍微|略微|某种程度上|多半|恐怕|姑且)")
NEG_CONTRAST_RE = re.compile(r"(?:然而|但是|可是|不过|却|并非|即便|即使|哪怕|尽管|反而|其实|实际上|倒不如说|反倒|纵使)")

INNER_CLUE_RE = re.compile(
    r"(?:心想|觉得|认为|以为|意识到|思考|思索|想起|回忆|记忆|脑海|心里|心中|内心|"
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

STATES = ("D", "A", "I", "S", "E")
STATE_LABELS = {"D": "对话", "A": "动作推进", "I": "心理内省", "S": "景物氛围", "E": "设定说明"}
STATE_IDX = {s: i for i, s in enumerate(STATES)}

# 实测 665 部精华语料在不同文本长度下的 zlib 物理压缩熵均值(%)与标准差，用于任意长度草稿无偏校准
ZLIB_ELITE_CURVE_X = np.array([400, 800, 1500, 2500, 4000, 6000], dtype=np.float64)
ZLIB_ELITE_CURVE_Y = np.array([62.80, 59.27, 55.62, 53.15, 51.02, 49.29], dtype=np.float64)

# 跨 12 赛道实证的 A 级硬套话/廉价模板表达（命中即高亮建议改写，并附默认改写方向与词向量种子）
HARD_CLICHE_PATTERNS: List[Tuple[str, str, str, str]] = [
    # (显示名, 正则, 避雷原因, 词向量联想种子词)
    ("非常抱歉 / 真是抱歉", r"(?:非常|真是)抱歉", "跨10赛道去精华高频礼貌水话，易削弱角色张力", "沉默"),
    ("失去意识", r"失去了?意识", "跨赛道去精华最高频昏迷套话，宜用感官失焦/视野变暗替代", "黑暗"),
    ("眯起眼睛", r"眯起了?眼睛", "跨6赛道去精华高频脸谱化微表情模板", "凝视"),
    ("轻轻摇头 / 微微摇头", r"(?:轻轻|微微)地?摇了?摇头", "跨赛道模板化动作，宜改用具体视线/肩颈/沉默停顿", "沉默"),
    ("微微颤抖 / 嘴角上扬", r"(?:微微地?颤抖|嘴角(?:微微)?上扬)", "高密度去精华网文情绪贴纸，宜具象化生理反应或对话反差", "微笑"),
    ("身穿白色 / 黑色...", r"身穿(?:白色|黑色|红色|蓝色)", "跨8赛道说明文式外貌报幕，宜融入动作与光线细节", "光芒"),
    ("集中精神", r"集中了?精神", "跨7赛道去精华高频抽象动作，宜写具体呼吸/听觉收束", "凝视"),
    ("完成任务", r"完成了?任务", "跨8赛道 RPG 面板式叙事套语", "战斗"),
    ("丰满胸部 / 充满魅力", r"(?:丰满的?胸部|充满了?魅力|充满了?弹性)", "去精华擦边与空洞评价词，易拉低文本质感", "温柔"),
    ("一般常识", r"一般的?常识", "跨赛道生硬日译腔解释词", "秘密"),
    ("难道说", r"难道说", "跨10赛道去精华高频廉价惊叹过渡词", "秘密"),
    ("真不愧是 / 不愧是", r"(?:真)?不愧是", "跨10赛道去精华高频吹捧口水话", "微笑"),
    ("突如其来", r"突如其来", "跨9赛道去精华高频廉价转折成语，宜直接呈现突发动作", "奔跑"),
    ("完全感受不到", r"完全感受(?:不到|不了|到)", "跨7赛道抽象直白告知（Tell 而非 Show）", "恐惧"),
    ("似乎变得", r"似乎变得", "跨4赛道双重虚化弱动词表达", "记忆"),
    ("呵呵（旁白或廉价冷笑）", r"呵呵", "跨10赛道去精华高频单薄笑声词", "微笑"),
    ("呜呜", r"呜呜", "跨9赛道去精华高频廉价拟声叹词", "悲伤"),
]

# 跨 8-11 赛道实证的 B 级高频水词/廉价副词（允许偶发，但超过密度红线则精准标出）
WATER_WORD_LIMITS: Dict[str, Tuple[float, str]] = {
    # 词: (每千字合理上限, 替代/精修建议)
    "急忙": (0.8, "直接用具体急速动作（抓起、折身、跨步）体现紧迫，少贴副词标签"),
    "顿时": (0.8, "省去“顿时”，让因果两句直接短切衔接更有冲击力"),
    "不禁": (0.9, "跨10赛道去精华高频弱动词前缀，直接写下意识生理动作"),
    "果然": (1.0, "跨9赛道去精华高频直白心理过渡，可用反讽或具体验证细节替代"),
    "此时": (0.9, "跨9赛道说书腔时间衔接词，改用光线/声响/动作自然切镜"),
    "再次": (1.1, "跨11赛道高频重复副词，可借用“又一次”或动作递进替换"),
    "不仅": (0.9, "跨9赛道说明文连接词，改用短句并列或“并非……而是”增强节奏"),
    "快点": (0.9, "口语催促高频水词，除角色特定性格外宜克制"),
    "浮现": (0.8, "跨11赛道高频抽象动词（如“浮现出笑容”），改用具体五官动作"),
    "突然": (1.1, "跨10赛道高频廉价转折副词，用句长骤切代替宣告“突然”"),
    "巨大": (1.0, "跨10赛道空洞形容词，改用具体尺度参照物或阴影压迫感"),
    "厉害": (0.9, "跨10赛道贫乏评价词，展示具体后果而非直接评价“好厉害”"),
    "太好了": (0.9, "跨10赛道高频浅薄喜悦台词，宜结合具体细节表达释然"),
    "没想到": (0.9, "跨10赛道直白心理报幕，直接写出预期与现实的反差细节"),
}

# 用于无监督原型匹配的标准化特征集合（与 semantic_analyze.py ARCHETYPE_FEATURES 对齐核心子集）
ARCH_MATCH_KEYS = [
    "zlib_ratio", "mattr_500", "v_n_ratio", "a_v_ratio", "d_v_ratio", "content_ratio",
    "pos_o", "pos_e", "pos_il", "sent_mean", "sent_cv", "lag1_autocorr",
    "rhythm_snap_rate", "clauses_per_sent", "para_tiny_share", "para_mid_share",
    "para_long_share", "dialogue_ratio", "avg_dlg_len", "dlg_bare_ratio",
    "dlg_action_ratio", "dlg_tag_ratio", "pov_first_ratio", "excl_per_k",
    "ellipsis_per_k", "dash_cut_per_k", "simile_per_k", "rhet_q_per_k",
    "hedging_per_k", "neg_contrast_per_k", "state_D", "state_A", "state_I", "state_S", "state_E",
]

# 场景级话语 5 态节拍模板配置（与真实 5x5 马尔可夫矩阵联合输出）
SCENE_RHYTHM_TEMPLATES: Dict[str, dict] = {
    "opening": {
        "name": "开篇前 800 字黄金起手",
        "recommended_sequences": [
            "I(独白切入·1-2段) → S(具体环境光线/声音切镜) → A(异常细节触发) → D(首句带锋芒的短台词)",
            "S(极简具象景物) → A(动作直入) → I(视角人物一句冷峻/自嘲内省) → A/D 交替",
        ],
        "avoid_patterns": [
            "切忌 E→E→E 连续设定百科（全库精华命中率仅 6.4%，93.6% 写崩）",
            "切忌无场景锚点的 D→D→D→D 纯对话直入（BGM 均分 6.54 全场垫底）",
        ],
        "target_mix": {"D": "10-25%", "A": "45-60%", "I": "8-15%", "S": "8-15%", "E": "0-5%"},
    },
    "daily_banter": {
        "name": "日常互动与角色交锋",
        "recommended_sequences": [
            "D → D(短台词接梗≤8字) → A(段内微动作/眼神错开) → I(半句心理吐槽) → D",
            "连环交锋 3-5 轮后强制插入 1 段 S(教室窗外/杯中冰块/光线声音) 形成呼吸停顿",
        ],
        "avoid_patterns": [
            "忌连续 ≥7 段零穿插纯对话（像无舞台指示的剧本）",
            "忌每段台词后机械跟一句“她笑着说道/他皱起眉头”",
        ],
        "target_mix": {"D": "32-45%", "A": "42-52%", "I": "4-10%", "S": "2-6%", "E": "0-2%"},
    },
    "emotional_climax": {
        "name": "情感爆发与心理高潮",
        "recommended_sequences": [
            "S(环境骤然安静/感官放大) → A(克制的小动作) → I → I(心理连续深化，精华 I→I 比去精高近 30%!) → D(极短关键台词)",
            "长句铺垫情绪蓄力(≥35字) ↔ 突然骤切极短句(≤8字) 制造心悸停拍",
        ],
        "avoid_patterns": [
            "忌用连串感叹号 `!!` / 省略号 `……` 代替真实心理拆解",
            "忌刚写一句心理 `I` 就急着跳回对话 `D`（去精华最典型失误）",
        ],
        "target_mix": {"D": "18-30%", "A": "42-52%", "I": "10-20%", "S": "6-12%", "E": "0%"},
    },
    "battle_action": {
        "name": "动作交锋与紧张追逐",
        "recommended_sequences": [
            "A(短促高动态动作) → A(空间方位调度 s/f 明确) → I(瞬时战术判断) → A(长短句骤切定格)",
            "招式或能力说明 `E` 必须拆碎进 `A → E → I` 实战感受中，绝不暂停打斗念说明书",
        ],
        "avoid_patterns": [
            "忌高频 `急忙/顿时/突然/巨大/攻击/发动技能` 堆砌",
            "忌全篇碎段毫无长段视觉定格（参见 #4 白描流神作长段占比显著更高）",
        ],
        "target_mix": {"D": "12-22%", "A": "62-75%", "I": "4-8%", "S": "3-6%", "E": "2-5%"},
    },
    "world_exposition": {
        "name": "世界观设定与背景铺陈",
        "recommended_sequences": [
            "S(具象风物/街景切入) → E(精炼核心机制 1 段) → I(主角主观印象/利害判断，模仿 S 级 7.4% 的 E→I 转化!) → A/D 落地",
        ],
        "avoid_patterns": [
            "忌超过 2 段连续纯 `E→E→E` 客观百科讲座",
            "忌借角色之口用“众所周知/简单来说”硬塞长台词科普",
        ],
        "target_mix": {"D": "15-25%", "A": "45-55%", "I": "6-12%", "S": "6-12%", "E": "8-16%"},
    },
    "mystery_deduction": {
        "name": "悬疑推理与逻辑思辨",
        "recommended_sequences": [
            "A(物证/空间细节观察) → I(假设与转折让步：并非/然而/即便) → D(精准提问施压) → A(对方微反应/沉默停顿) → I(推论收敛)",
        ],
        "avoid_patterns": [
            "忌用“难道说……！”廉价惊呼替代冷峻逻辑推导",
            "忌忽略处所方位词导致案发现场空间感模糊",
        ],
        "target_mix": {"D": "28-40%", "A": "40-50%", "I": "8-16%", "S": "2-5%", "E": "3-8%"},
    },
}


def _classify_paragraph_state(p: str) -> str:
    """与 semantic_extract.py 完全同源的单段话语 5 态分类。"""
    n = len(p)
    if n == 0:
        return "A"
    dlg_len = sum(len(m.group(0)) for m in DIALOGUE_SPAN_RE.finditer(p))
    if dlg_len / n >= 0.52 or (DIALOGUE_START_RE.match(p) and dlg_len >= 4):
        return "D"
    narr = DIALOGUE_SPAN_RE.sub("", p)
    ln = max(len(narr), 1)
    i_hits = len(INNER_CLUE_RE.findall(narr))
    s_hits = len(SCENE_CLUE_RE.findall(narr))
    e_hits = len(EXPO_CLUE_RE.findall(narr))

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
    """与 semantic_extract.py 完全同源的开篇前 800 字起手模式判定。"""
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
    if first_st == "E" or top5.count("E") >= 2 or (
        top5.count("E") == 1
        and len(head_paras[0]) >= 65
        and any(k in head_paras[0] for k in ("所谓", "年前", "世纪", "帝国", "王国", "大陆", "世界", "时代", "学院"))
    ):
        return "设定/背景切入"
    if first_st == "S" or top5.count("S") >= 2 or (len(head_paras) >= 2 and st_list[1] == "S"):
        return "景物/氛围切入"
    if first_st == "I" or top5.count("I") >= 2 or (len(head_paras) >= 2 and st_list[1] == "I"):
        return "独白/内省切入"
    return "动作/事件直入"


def _map_pos_bucket(flag: str) -> str:
    if not flag:
        return "other"
    c0 = flag[0]
    if flag in ("i", "l"):
        return "i_l"
    if c0 == "n":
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


def _compute_mattr(tokens: List[str], window: int = 500) -> float:
    """滑动窗口词类-词符比 MATTR（自动兼容不足 500 词的短草稿）。"""
    n = len(tokens)
    if n < 20:
        return 0.0
    w = min(window, max(50, n // 2)) if n < window else window
    if n <= w:
        return len(set(tokens)) / n
    cnt = collections.Counter(tokens[:w])
    distinct = len(cnt)
    ttr_sum = distinct / w
    steps = 1
    for i in range(w, n):
        out_w = tokens[i - w]
        cnt[out_w] -= 1
        if cnt[out_w] == 0:
            del cnt[out_w]
            distinct -= 1
        in_w = tokens[i]
        if cnt[in_w] == 0:
            distinct += 1
        cnt[in_w] += 1
        ttr_sum += distinct / w
        steps += 1
    return ttr_sum / steps


def expected_elite_zlib_pct(n_chars: int) -> float:
    """根据实测精华曲线插值计算给定字符数下的期望精华 zlib 物理压缩熵(%)。"""
    L = float(max(400, min(6000, n_chars)))
    return float(np.interp(L, ZLIB_ELITE_CURVE_X, ZLIB_ELITE_CURVE_Y))


class LightNovelEngine:
    """轻小说写作辅助多维语义引擎（只读 SQLite + 内存词向量 + 热加载裁决配置）。"""

    def __init__(self, data_root: str = DEFAULT_DATA_ROOT):
        self.data_root = data_root
        self.meta_dir = os.path.join(data_root, "metadata")
        self.sem_dir = os.path.join(data_root, "semantic")
        self.catalog_db_path = os.path.join(self.meta_dir, "catalog.db")
        self.semantic_db_path = os.path.join(self.meta_dir, "semantic.db")
        self.samples_db_path = os.path.join(self.meta_dir, "samples.db")
        self.emb_path = os.path.join(self.meta_dir, "ln_embeddings.npz")
        self.decision_path = os.path.join(self.sem_dir, "mcp_style_decision.json")

        for req in (self.catalog_db_path, self.semantic_db_path, self.emb_path):
            if not os.path.exists(req):
                raise FileNotFoundError(f"缺少核心语义资产文件: {req}")

        self._jieba_ready = False
        self._pseg = None
        self._decision_mtime: float = -1.0
        self.decision: dict = {}

        # 加载数据库元数据、原型画像、全局标准化参数与各原型精华子集精准目标区间
        self._load_metadata()
        self._load_embeddings()
        self._reload_decision_if_changed()

    def _connect_ro(self, path: str) -> sqlite3.Connection:
        uri = "file:" + path.replace("\\", "/") + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_jieba(self) -> None:
        if self._jieba_ready:
            return
        import jieba
        import jieba.posseg as pseg
        # 彻底静音 jieba 日志，绝不污染 MCP stdio！
        jieba.setLogLevel(logging.CRITICAL)
        jieba.default_logger.disabled = True
        self._pseg = pseg
        self._jieba_ready = True

    def _reload_decision_if_changed(self) -> dict:
        if os.path.exists(self.decision_path):
            mt = os.path.getmtime(self.decision_path)
            if mt != self._decision_mtime:
                with open(self.decision_path, encoding="utf-8") as f:
                    self.decision = json.load(f)
                self._decision_mtime = mt
        elif not self.decision:
            self.decision = {
                "selected_scheme_id": "scheme_A_decoupled_matrix",
                "selected_scheme_title": "方案 A：「文风原型 × 题材语汇」正交解耦矩阵",
                "settings": {
                    "rule_mode": "universal_plus_archetype",
                    "fork_policy": "by_archetype",
                    "lexicon_scope": "within_genre_meta_plus_category",
                    "blacklist_strictness": "balanced",
                    "embedding_source": "elite_with_contrast",
                    "opening_guidance": "soft_recommend",
                },
                "custom_whitelist": [],
                "custom_blacklist": [],
            }
        return self.decision

    def _load_metadata(self) -> None:
        cc = self._connect_ro(self.catalog_db_path)
        sc = self._connect_ro(self.semantic_db_path)
        try:
            self.categories: Dict[str, dict] = {}
            for r in cc.execute("SELECT * FROM categories ORDER BY folder"):
                d = dict(r)
                d["top_keywords"] = json.loads(d.get("top_keywords_json") or "[]")
                self.categories[d["category_id"]] = d

            # 统计各赛道精华数
            for cid, cnt in cc.execute("SELECT category_id, COUNT(*) FROM works WHERE is_elite=1 GROUP BY category_id"):
                if cid in self.categories:
                    self.categories[cid]["elite_count"] = cnt

            self.metrics_cv: Dict[str, dict] = {}
            for r in sc.execute("SELECT * FROM metric_cross_validation"):
                d = dict(r)
                d["sub_means"] = json.loads(d["sub_means_json"])
                self.metrics_cv[d["metric_key"]] = d

            self.archetypes: Dict[int, dict] = {}
            for r in sc.execute("SELECT * FROM style_archetypes ORDER BY avg_bgm_score_v15 DESC"):
                d = dict(r)
                d["top_categories"] = json.loads(d["top_categories_json"])
                d["representatives"] = json.loads(d["representatives_json"])
                d["key_means"] = json.loads(d["key_means_json"])
                d["z_profile"] = json.loads(d["z_profile_json"])
                self.archetypes[d["archetype_id"]] = d

            self.arch_inner: Dict[int, List[dict]] = {}
            for r in sc.execute("SELECT * FROM archetype_inner_contrast"):
                self.arch_inner[r["archetype_id"]] = json.loads(r["metrics_json"])

            self.opening_hooks: Dict[str, dict] = {
                r["hook"]: dict(r) for r in sc.execute("SELECT * FROM opening_hooks")
            }

            self.markov_mats: Dict[Tuple[str, str], List[List[float]]] = {
                (r["scope"], r["subset"]): json.loads(r["matrix_json"])
                for r in sc.execute("SELECT scope, subset, matrix_json FROM discourse_markov")
            }

            # 预计算全库标准化均值/标准差 + 每个原型精华子集的精准目标中位数与 P20-P80 区间
            cc.execute(f"ATTACH DATABASE '{self.semantic_db_path}' AS sem")
            cols_sql = ", ".join(
                [
                    "wa.archetype_id", "q.is_elite",
                    "l.zlib_ratio", "q.mattr_500", "l.v_n_ratio", "l.a_v_ratio", "l.d_v_ratio", "l.content_ratio",
                    "l.pos_o", "l.pos_e", "l.pos_il", "l.sent_mean", "l.sent_cv", "l.lag1_autocorr",
                    "l.rhythm_snap_rate", "l.clauses_per_sent", "l.para_tiny_share", "l.para_mid_share",
                    "l.para_long_share", "w.dialogue_ratio", "l.avg_dlg_len", "l.dlg_bare_ratio",
                    "l.dlg_action_ratio", "l.dlg_tag_ratio", "w.pov_first_ratio", "w.excl_per_k",
                    "w.ellipsis_per_k", "l.dash_cut_per_k", "l.simile_per_k", "l.rhet_q_per_k",
                    "l.hedging_per_k", "l.neg_contrast_per_k", "l.state_D", "l.state_A", "l.state_I", "l.state_S", "l.state_E",
                    "l.para_short_share", "q.punct_spam_per_k", "w.quest_per_k",
                ]
            )
            rows = cc.execute(
                f"SELECT {cols_sql} FROM works w JOIN work_quality q ON w.work_id=q.work_id "
                "JOIN sem.work_archetypes wa ON w.work_id=wa.work_id "
                "JOIN sem.work_linguistics l ON w.work_id=l.work_id"
            ).fetchall()
            mat = np.array([[float(x) for x in r[2:]] for r in rows], dtype=np.float64)
            self.global_mu = mat[:, :len(ARCH_MATCH_KEYS)].mean(axis=0)
            self.global_sd = np.maximum(mat[:, :len(ARCH_MATCH_KEYS)].std(axis=0), 1e-6)

            # 每个原型精华子集的目标区间（p20, median, p80）
            target_fields = [
                ("dialogue_ratio", 17, 100.0),
                ("pov_first_ratio", 22, 100.0),
                ("excl_per_k", 23, 1.0),
                ("ellipsis_per_k", 24, 1.0),
                ("quest_per_k", 37, 1.0),
                ("punct_spam_per_k", 36, 1.0),
                ("mattr_500", 1, 1.0),
                ("zlib_ratio", 0, 100.0),
                ("sent_mean", 9, 1.0),
                ("sent_cv", 10, 1.0),
                ("para_short_share", 35, 100.0),
                ("para_long_share", 16, 100.0),
                ("state_D", 30, 100.0),
                ("state_A", 31, 100.0),
                ("state_I", 32, 100.0),
                ("state_S", 33, 100.0),
                ("state_E", 34, 100.0),
                ("simile_per_k", 26, 1.0),
                ("rhet_q_per_k", 27, 1.0),
                ("v_n_ratio", 2, 1.0),
            ]
            self.arch_elite_bands: Dict[int, Dict[str, Tuple[float, float, float]]] = {}
            arch_ids = np.array([int(r[0]) for r in rows])
            is_el = np.array([int(r[1]) == 1 for r in rows])
            for aid in self.archetypes:
                sub = mat[(arch_ids == aid) & is_el]
                if len(sub) < 10:
                    sub = mat[arch_ids == aid]
                bands = {}
                for k, idx, sc_mul in target_fields:
                    arr = sub[:, idx] * sc_mul
                    bands[k] = (
                        round(float(np.percentile(arr, 20)), 3),
                        round(float(np.percentile(arr, 50)), 3),
                        round(float(np.percentile(arr, 80)), 3),
                    )
                self.arch_elite_bands[aid] = bands
        finally:
            cc.close()
            sc.close()

    def _load_embeddings(self) -> None:
        npz = np.load(self.emb_path, allow_pickle=False)
        self.emb_data: Dict[str, Tuple[List[str], Dict[str, int], np.ndarray]] = {}
        for key in ("all", "elite", "rest"):
            vocab = [str(w) for w in npz[f"vocab_{key}"].tolist()]
            v2i = {w: i for i, w in enumerate(vocab)}
            emb = npz[f"emb_{key}"].astype(np.float32)
            self.emb_data[key] = (vocab, v2i, emb)

    # =====================================================================
    # 工具 1：列出题材赛道与无监督文风原型
    # =====================================================================
    def list_styles_and_genres(self) -> dict:
        self._reload_decision_if_changed()
        genres = []
        for cid, c in self.categories.items():
            genres.append({
                "category_id": cid,
                "name": c["name"],
                "short_name": c["short_name"],
                "work_count": c["work_count"],
                "elite_count": c.get("elite_count", 0),
                "avg_dialogue_pct": round(float(c["avg_dialogue_ratio"]) * 100, 1),
                "first_person_pct": round(float(c["first_person_ratio"]) * 100, 1),
                "avg_sentence_len": round(float(c["avg_sentence_len"]), 1),
                "style_note": c["style_note"],
            })
        archs = []
        for aid, a in self.archetypes.items():
            eb = self.arch_elite_bands[aid]
            archs.append({
                "archetype_id": aid,
                "name": a["name"],
                "work_count": a["work_count"],
                "elite_count": a["elite_count"],
                "elite_rate_pct": a["elite_rate_pct"],
                "avg_bgm_score": a["avg_bgm_score_v15"],
                "feature_signature": a["feature_signature"],
                "representatives": a["representatives"][:6],
                "elite_target_snapshot": {
                    "dialogue_pct": f"{eb['dialogue_ratio'][0]:.0f}-{eb['dialogue_ratio'][2]:.0f}% (中位 {eb['dialogue_ratio'][1]:.1f}%)",
                    "pov_first_pct": f"中位 {eb['pov_first_ratio'][1]:.0f}%",
                    "sent_mean": f"{eb['sent_mean'][0]:.1f}-{eb['sent_mean'][2]:.1f}字",
                    "excl_per_k": f"≤{eb['excl_per_k'][2]:.1f} (中位 {eb['excl_per_k'][1]:.1f})",
                    "long_para_pct": f"{eb['para_long_share'][0]:.1f}-{eb['para_long_share'][2]:.1f}%",
                    "state_I_pct": f"≥{eb['state_I'][0]:.1f}% (中位 {eb['state_I'][1]:.1f}%)",
                    "state_S_pct": f"≥{eb['state_S'][0]:.1f}% (中位 {eb['state_S'][1]:.1f}%)",
                },
            })
        return {
            "active_decision": {
                "scheme": self.decision.get("selected_scheme_title"),
                "settings": self.decision.get("settings"),
                "decision_file": self.decision_path,
            },
            "genres_12": genres,
            "style_archetypes_7": archs,
        }

    # =====================================================================
    # 辅助：按书名模糊解析参考作品及其真实语言学指纹
    # =====================================================================
    def resolve_work(self, title_query: str) -> Optional[dict]:
        if not title_query or not title_query.strip():
            return None
        q = title_query.strip()
        cc = self._connect_ro(self.catalog_db_path)
        try:
            cc.execute(f"ATTACH DATABASE '{self.semantic_db_path}' AS sem")
            row = cc.execute(
                """
                SELECT w.work_id, w.primary_title, w.aliases_json, w.category_id, w.category_name,
                       w.bgm_score, w.bgm_votes, w.bgm_author, w.pov, w.pov_first_ratio,
                       w.dialogue_ratio, w.excl_per_k, w.quest_per_k, w.ellipsis_per_k,
                       q.quality_tier, q.elite_subtype, q.is_elite, q.mattr_500, q.punct_spam_per_k,
                       wa.archetype_id, wa.archetype_name,
                       l.zlib_ratio, l.sent_mean, l.sent_cv, l.lag1_autocorr, l.rhythm_snap_rate,
                       l.para_short_share, l.para_long_share, l.avg_dlg_len, l.short_dlg_share,
                       l.simile_per_k, l.rhet_q_per_k, l.hedging_per_k, l.neg_contrast_per_k,
                       l.state_D, l.state_A, l.state_I, l.state_S, l.state_E, l.opening_hook,
                       l.v_n_ratio, l.a_v_ratio, l.content_ratio, l.trans_json
                FROM works w
                JOIN work_quality q ON w.work_id=q.work_id
                JOIN sem.work_archetypes wa ON w.work_id=wa.work_id
                JOIN sem.work_linguistics l ON w.work_id=l.work_id
                WHERE w.primary_title = ? OR w.primary_title LIKE ? OR w.aliases_json LIKE ?
                ORDER BY (w.primary_title = ?) DESC, q.is_elite DESC, w.bgm_votes DESC, w.est_total_chars DESC
                LIMIT 1
                """,
                (q, f"%{q}%", f"%{q}%", q),
            ).fetchone()
            return dict(row) if row else None
        finally:
            cc.close()

    def _resolve_category_id(self, category: Optional[str]) -> Optional[str]:
        if not category:
            return None
        c_low = category.strip().lower()
        if c_low in self.categories:
            return c_low
        for cid, obj in self.categories.items():
            if c_low in obj["name"].lower() or c_low in obj["short_name"].lower() or c_low in obj["folder"].lower():
                return cid
        return None

    # =====================================================================
    # 工具 2：立项/动笔前生成精准《写作风格蓝图》
    # =====================================================================
    def get_writing_blueprint(
        self,
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        reference_work: Optional[str] = None,
        chapter_type: str = "normal",
    ) -> dict:
        self._reload_decision_if_changed()
        ref = self.resolve_work(reference_work) if reference_work else None

        cid = self._resolve_category_id(category) or (ref["category_id"] if ref else "romcom")
        cat_info = self.categories.get(cid, next(iter(self.categories.values())))

        if archetype_id is not None and archetype_id in self.archetypes:
            aid = archetype_id
        elif ref is not None:
            aid = int(ref["archetype_id"])
        else:
            # 按该赛道默认第一人称/对话倾向选最契合的高口碑原型（覆盖完整 12 大真实 category_id）
            cat_default_arch = {
                "romcom": 1, "youth_slice": 1, "slice_of_life": 1,
                "mystery_thriller": 0, "mystery": 0,
                "fantasy": 6, "romance_court": 6, "harem_yuri": 6,
                "isekai": 4,
                "scifi_mecha": 3, "scifi": 3, "history_military": 3, "history_mil": 3, "vrmmo_game": 3, "vrmmo": 3,
                "urban_action": 1, "urban_ability": 1, "yokai_occult": 1, "yokai": 1,
                "supernatural_youth": 0, "light_fable": 0,
            }
            aid = cat_default_arch.get(cid, 6)

        arch = self.archetypes[aid]
        eb = self.arch_elite_bands[aid]
        inner_top = sorted(self.arch_inner.get(aid, []), key=lambda x: abs(x["d"]), reverse=True)[:5]

        # 获取跨赛道 + 本赛道推荐表达与避雷词
        sc = self._connect_ro(self.semantic_db_path)
        try:
            def _fetch_words(tbl: str, scope: str, slot_col: str, slot: str, direction: str, lim: int) -> List[str]:
                col_w = "word" if tbl == "pos_lexicon_contrast" else "phrase"
                return [
                    r[0] for r in sc.execute(
                        f"SELECT {col_w} FROM {tbl} WHERE scope=? AND {slot_col}=? AND direction=? ORDER BY rank LIMIT ?",
                        (scope, slot, direction, lim),
                    )
                ]

            cat_good_v = _fetch_words("pos_lexicon_contrast", cid, "slot", "v", "elite", 10)
            cat_good_a = _fetch_words("pos_lexicon_contrast", cid, "slot", "a", "elite", 10)
            cat_good_dc = _fetch_words("pos_lexicon_contrast", "within_genre_meta", "slot", "dc", "elite", 10)
            cat_bad_v = _fetch_words("pos_lexicon_contrast", cid, "slot", "v", "rest", 8)
            cat_bad_a = _fetch_words("pos_lexicon_contrast", cid, "slot", "a", "rest", 8)
            meta_bad_dc = _fetch_words("pos_lexicon_contrast", "within_genre_meta", "slot", "dc", "rest", 10)
            meta_bad_il = _fetch_words("pos_lexicon_contrast", "within_genre_meta", "slot", "il", "rest", 10)
            cat_bad_col = _fetch_words("collocation_contrast", cid, "col_type", "vn", "rest", 6) + \
                          _fetch_words("collocation_contrast", "within_genre_meta", "col_type", "adv", "rest", 8)
        finally:
            sc.close()

        # 话语转移推荐
        mk_cat = self.markov_mats.get((cid, "elite")) or self.markov_mats.get(("global", "elite"))
        mk_rest = self.markov_mats.get((cid, "rest")) or self.markov_mats.get(("global", "rest"))

        blueprint = {
            "selected_pair": {
                "category_id": cid,
                "category_name": cat_info["name"],
                "archetype_id": aid,
                "archetype_name": arch["name"],
                "archetype_bgm_avg": arch["avg_bgm_score_v15"],
                "archetype_elite_rate_pct": arch["elite_rate_pct"],
                "archetype_representatives": arch["representatives"][:6],
            },
            "matched_reference_work": (
                {
                    "title": ref["primary_title"],
                    "author": ref["bgm_author"],
                    "bgm_score": ref["bgm_score"],
                    "elite_subtype": ref["elite_subtype"],
                    "actual_profile": {
                        "dialogue_pct": round(ref["dialogue_ratio"] * 100, 1),
                        "pov_first_pct": round(ref["pov_first_ratio"] * 100, 1),
                        "sent_mean": round(ref["sent_mean"], 1),
                        "sent_cv": round(ref["sent_cv"], 3),
                        "excl_per_k": round(ref["excl_per_k"], 2),
                        "ellipsis_per_k": round(ref["ellipsis_per_k"], 2),
                        "long_para_pct": round(ref["para_long_share"] * 100, 1),
                        "state_I_pct": round(ref["state_I"] * 100, 1),
                        "state_S_pct": round(ref["state_S"] * 100, 1),
                        "opening_hook": ref["opening_hook"],
                    },
                }
                if ref else None
            ),
            "target_quantitative_bands_elite": {
                "对话字符占比(%)": f"{eb['dialogue_ratio'][0]:.1f}% – {eb['dialogue_ratio'][2]:.1f}%（中位 {eb['dialogue_ratio'][1]:.1f}%）",
                "叙述第一人称倾向(%)": f"中位 {eb['pov_first_ratio'][1]:.0f}%（该流派范围 {eb['pov_first_ratio'][0]:.0f}%–{eb['pov_first_ratio'][2]:.0f}%）",
                "平均句长(字)": f"{eb['sent_mean'][0]:.1f} – {eb['sent_mean'][2]:.1f} 字（起伏 CV 目标 {eb['sent_cv'][1]:.2f}+）",
                "长段(81-160字)占比(%)": f"{eb['para_long_share'][0]:.1f}% – {eb['para_long_share'][2]:.1f}%（防碎段水文）",
                "短段(16-35字)占比(%)": f"控制在 ≤{eb['para_short_share'][2]:.1f}%（中位 {eb['para_short_share'][1]:.1f}%）",
                "感叹号密度(/千字)": f"≤{eb['excl_per_k'][2]:.1f}（神作中位 {eb['excl_per_k'][1]:.1f}，严禁连续刷屏 !! / ?!）",
                "省略号密度(/千字)": f"≤{eb['ellipsis_per_k'][2]:.1f}（神作中位 {eb['ellipsis_per_k'][1]:.1f}）",
                "词汇丰富度 MATTR": f"≥{eb['mattr_500'][0]:.3f}（目标 {eb['mattr_500'][1]:.3f}+）",
                "话语 5 态目标占比": {
                    "D_对话段": f"{eb['state_D'][1]:.1f}%",
                    "A_动作段": f"{eb['state_A'][1]:.1f}%",
                    "I_心理内省段": f"{eb['state_I'][1]:.1f}%（下限 {eb['state_I'][0]:.1f}%）",
                    "S_景物氛围段": f"{eb['state_S'][1]:.1f}%（下限 {eb['state_S'][0]:.1f}%）",
                    "E_设定说明段": f"{eb['state_E'][1]:.1f}%",
                },
            },
            "within_archetype_masterpiece_secrets": [
                f"{x['label']}：同原型神作均值 {x['elite']} vs 平庸作 {x['rest']} (效应量 d={x['d']:+.2f})"
                for x in inner_top
            ],
            "discourse_flow_guidance": {
                "action_to_inner_pct": f"本赛道精华 A→I = {mk_cat[1][2]*100:.1f}% (去精 {mk_rest[1][2]*100:.1f}%)：动作事件后适当给视角人物一瞬心理折射",
                "inner_sustain_pct": f"本赛道精华 I→I = {mk_cat[2][2]*100:.1f}% (去精 {mk_rest[2][2]*100:.1f}%)：心理描写展开连贯，别写一句就急着切回对话",
                "scene_to_inner_pct": f"本赛道精华 S→I = {mk_cat[3][2]*100:.1f}% (去精 {mk_rest[3][2]*100:.1f}%)：用环境/光线/微风自然触发人物内心波澜",
                "expo_to_inner_pct": f"本赛道精华 E→I = {mk_cat[4][2]*100:.1f}% (去精 {mk_rest[4][2]*100:.1f}%)：世界观说明借人物主观印象消化，忌干念百科",
            },
            "lexicon_guidance": {
                "recommended_connectives_cross_genre": cat_good_dc,
                "recommended_genre_verbs": cat_good_v,
                "recommended_genre_adjectives": cat_good_a,
                "avoid_water_connectives": meta_bad_dc,
                "avoid_cliche_phrases": meta_bad_il,
                "avoid_genre_cliches": list(dict.fromkeys(cat_bad_v + cat_bad_a)),
                "avoid_cliche_collocations": list(dict.fromkeys(cat_bad_col)),
            },
            "opening_hook_strategy": (
                {
                    "hook_ranking_by_elite_rate": [
                        f"{h['hook']}：精华率 {h['elite_rate_pct']}%，BGM 均分 {h['avg_bgm_score_v15']}"
                        for h in sorted(self.opening_hooks.values(), key=lambda x: x["elite_rate_pct"], reverse=True)
                    ],
                    "advice": "开篇前 800 字首选「独白/内省切入」(29.9% 精华率)、「动作/事件直入」或「景物/氛围切入」；避免无铺垫纯对话直入 (BGM 6.54 最低) 与连段纯设定百科 (精华率仅 6.4%)。",
                }
                if chapter_type == "opening"
                else None
            ),
        }
        return blueprint

    # =====================================================================
    # 核心：对草稿执行与全库 100% 同源的语言学特征提取
    # =====================================================================
    def extract_draft_features(self, text: str) -> dict:
        self._ensure_jieba()
        clean = html.unescape(text or "").replace("\r\n", "\n").replace("\r", "\n")
        paras = [p.strip() for p in clean.split("\n") if p.strip()]
        full_no_nl = "".join(paras)
        n_chars = len(full_no_nl)
        k = max(n_chars / 1000.0, 0.1)

        # 1. zlib 物理信息熵（实测 + 长度无偏校准到 6000 字等价值）
        z_slice = full_no_nl[:6000].encode("utf-8")
        zlib_raw = (len(zlib.compress(z_slice, level=6)) / len(z_slice)) if len(z_slice) >= 100 else 0.0
        exp_elite_pct = expected_elite_zlib_pct(min(n_chars, 6000))
        zlib_delta_vs_elite_pct = round(zlib_raw * 100.0 - exp_elite_pct, 2)
        zlib_equiv_6k = max(0.30, min(0.70, (49.29 + zlib_delta_vs_elite_pct) / 100.0))

        # 2. 句长动力学
        raw_sents = [s.strip() for s in SENT_SPLIT_RE.split(full_no_nl) if len(s.strip()) >= 2]
        sent_lens = np.array([min(len(s), 180) for s in raw_sents], dtype=np.float64)
        if len(sent_lens) >= 6:
            s_mean = float(np.mean(sent_lens))
            s_p50, s_p90 = [float(x) for x in np.percentile(sent_lens, [50, 90])]
            s_cv = float(np.std(sent_lens) / max(s_mean, 1.0))
            a0, a1 = sent_lens[:-1], sent_lens[1:]
            denom = float(np.std(a0) * np.std(a1))
            lag1_ac = float(np.corrcoef(a0, a1)[0, 1]) if denom > 1e-6 else 0.0
            if math.isnan(lag1_ac):
                lag1_ac = 0.0
            rhythm_snap = float(np.sum(((a0 >= 32) & (a1 <= 10)) | ((a0 <= 10) & (a1 >= 32))) / len(a0))
            clauses_per_sent = float(np.mean([len(CLAUSE_SEP_RE.findall(s)) + 1 for s in raw_sents]))
        else:
            s_mean = s_p50 = s_p90 = s_cv = lag1_ac = rhythm_snap = clauses_per_sent = 0.0

        # 3. 段落 5 档
        np_cnt = max(len(paras), 1)
        p_lens = [len(p) for p in paras]
        p_tiny = sum(1 for x in p_lens if x <= 15) / np_cnt
        p_short = sum(1 for x in p_lens if 16 <= x <= 35) / np_cnt
        p_mid = sum(1 for x in p_lens if 36 <= x <= 80) / np_cnt
        p_long = sum(1 for x in p_lens if 81 <= x <= 160) / np_cnt
        p_xlong = sum(1 for x in p_lens if x > 160) / np_cnt

        # 4. 对话占比、长度与引导 4 态
        dlg_matches = list(DIALOGUE_SPAN_RE.finditer(clean))
        dlg_chars = sum(len(m.group(0)) for m in dlg_matches)
        dialogue_ratio = dlg_chars / max(n_chars, 1)
        dlg_spans = [m.group(0)[1:-1] for m in dlg_matches if len(m.group(0)) >= 3]
        if dlg_spans:
            dl_arr = np.array([len(x) for x in dlg_spans], dtype=np.float64)
            avg_dlg_len = float(np.mean(dl_arr))
            short_dlg_share = float(np.mean(dl_arr <= 8))
            long_dlg_share = float(np.mean(dl_arr >= 45))
        else:
            avg_dlg_len = short_dlg_share = long_dlg_share = 0.0

        # 5. 话语 5 态与 5x5 转移
        states = [_classify_paragraph_state(p) for p in paras]
        st_counts = collections.Counter(states)
        st_ratios = {s: st_counts[s] / np_cnt for s in STATES}
        trans = np.zeros((5, 5), dtype=np.int32)
        for idx in range(len(states) - 1):
            trans[STATE_IDX[states[idx]], STATE_IDX[states[idx + 1]]] += 1

        dlg_bare = dlg_action = dlg_tag = dlg_inline = 0
        for idx, p in enumerate(paras):
            if not DIALOGUE_SPAN_RE.search(p):
                continue
            if states[idx] == "D":
                prev_p = paras[idx - 1] if idx > 0 else ""
                next_p = paras[idx + 1] if idx + 1 < len(paras) else ""
                prev_st = states[idx - 1] if idx > 0 else ""
                next_st = states[idx + 1] if idx + 1 < len(paras) else ""
                if (
                    EXPLICIT_TAG_RE.search(p)
                    or (prev_st != "D" and EXPLICIT_TAG_RE.search(prev_p[-18:]))
                    or (next_st != "D" and EXPLICIT_TAG_RE.search(next_p[:18]))
                ):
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

        # 6. 叙述视角、情绪标点与 6 类修辞构式
        narr_only = DIALOGUE_SPAN_RE.sub(" ", clean)
        nk = max(len(narr_only) / 1000.0, 0.1)
        p1 = len(FIRST_POV_RE.findall(narr_only))
        p3 = len(THIRD_POV_RE.findall(narr_only))
        pov_first_ratio = p1 / max(p1 + p3, 1)

        excl_per_k = (clean.count("！") + clean.count("!")) / k
        quest_per_k = (clean.count("？") + clean.count("?")) / k
        ellipsis_per_k = (clean.count("……") + len(re.findall(r"(?<!\.)\.{3,}(?!\.)", clean))) / k
        punct_spam_per_k = len(PUNCT_SPAM_RE.findall(clean)) / k
        dash_cut_per_k = len(DASH_CUT_RE.findall(clean)) / k
        simile_per_k = len(SIMILE_RE.findall(narr_only)) / nk
        paren_aside_per_k = len(PAREN_ASIDE_RE.findall(clean)) / k
        rhet_q_per_k = (len(RHET_Q_RE.findall(narr_only)) + narr_only.count("？") * 0.4) / nk
        hedging_per_k = len(HEDGING_RE.findall(narr_only)) / nk
        neg_contrast_per_k = len(NEG_CONTRAST_RE.findall(narr_only)) / nk

        # 7. POS 词性轮廓与 MATTR（严格与 catalog.db / score_and_split.py 同源：2-8字非停用实词 + 450 滑动窗口！）
        pos_counts = collections.Counter()
        tot_toks = 0
        han_tokens: List[str] = []
        for w, flag in self._pseg.cut(clean[:12000]):
            w = w.strip()
            if not w or flag == "x":
                continue
            bkt = _map_pos_bucket(flag)
            pos_counts[bkt] += 1
            tot_toks += 1
            if w not in MATTR_STOPWORDS and MATTR_WORD_RE.match(w):
                han_tokens.append(w)

        mattr_500 = _compute_mattr(han_tokens, window=450)
        denom_t = max(tot_toks, 1)
        pos_r_map = {bk: pos_counts[bk] / denom_t for bk in ("n", "v", "a", "d", "r", "c", "u", "o", "e", "i_l", "t", "s_f")}
        v_n_ratio = pos_counts["v"] / max(pos_counts["n"], 1)
        a_v_ratio = pos_counts["a"] / max(pos_counts["v"], 1)
        d_v_ratio = pos_counts["d"] / max(pos_counts["v"], 1)
        content_ratio = sum(pos_counts[x] for x in ("n", "v", "a", "t", "s_f", "i_l")) / denom_t

        opening_hook = _classify_opening_hook(paras)

        feats = {
            "n_chars": n_chars,
            "n_paras": len(paras),
            "zlib_ratio_raw": round(zlib_raw, 4),
            "zlib_ratio": round(zlib_equiv_6k, 4),
            "zlib_delta_vs_elite_pct": zlib_delta_vs_elite_pct,
            "mattr_500": round(mattr_500, 4),
            "sent_mean": round(s_mean, 2),
            "sent_p50": round(s_p50, 2),
            "sent_p90": round(s_p90, 2),
            "sent_cv": round(s_cv, 3),
            "lag1_autocorr": round(lag1_ac, 3),
            "rhythm_snap_rate": round(rhythm_snap, 4),
            "clauses_per_sent": round(clauses_per_sent, 2),
            "para_tiny_share": round(p_tiny, 4),
            "para_short_share": round(p_short, 4),
            "para_mid_share": round(p_mid, 4),
            "para_long_share": round(p_long, 4),
            "para_xlong_share": round(p_xlong, 4),
            "dialogue_ratio": round(dialogue_ratio, 4),
            "avg_dlg_len": round(avg_dlg_len, 2),
            "short_dlg_share": round(short_dlg_share, 4),
            "long_dlg_share": round(long_dlg_share, 4),
            "dlg_bare_ratio": round(dlg_bare / tot_dlg_p, 4),
            "dlg_action_ratio": round(dlg_action / tot_dlg_p, 4),
            "dlg_tag_ratio": round(dlg_tag / tot_dlg_p, 4),
            "dlg_inline_ratio": round(dlg_inline / tot_dlg_p, 4),
            "pov_first_ratio": round(pov_first_ratio, 4),
            "excl_per_k": round(excl_per_k, 2),
            "quest_per_k": round(quest_per_k, 2),
            "ellipsis_per_k": round(ellipsis_per_k, 2),
            "punct_spam_per_k": round(punct_spam_per_k, 2),
            "dash_cut_per_k": round(dash_cut_per_k, 2),
            "simile_per_k": round(simile_per_k, 2),
            "paren_aside_per_k": round(paren_aside_per_k, 2),
            "rhet_q_per_k": round(rhet_q_per_k, 2),
            "hedging_per_k": round(hedging_per_k, 2),
            "neg_contrast_per_k": round(neg_contrast_per_k, 2),
            "state_D": round(st_ratios["D"], 4),
            "state_A": round(st_ratios["A"], 4),
            "state_I": round(st_ratios["I"], 4),
            "state_S": round(st_ratios["S"], 4),
            "state_E": round(st_ratios["E"], 4),
            "opening_hook": opening_hook,
            "pos_n": round(pos_r_map["n"], 4),
            "pos_v": round(pos_r_map["v"], 4),
            "pos_a": round(pos_r_map["a"], 4),
            "pos_d": round(pos_r_map["d"], 4),
            "pos_r": round(pos_r_map["r"], 4),
            "pos_c": round(pos_r_map["c"], 4),
            "pos_o": round(pos_r_map["o"], 4),
            "pos_e": round(pos_r_map["e"], 4),
            "pos_il": round(pos_r_map["i_l"], 4),
            "pos_t": round(pos_r_map["t"], 4),
            "pos_sf": round(pos_r_map["s_f"], 4),
            "v_n_ratio": round(v_n_ratio, 3),
            "a_v_ratio": round(a_v_ratio, 3),
            "d_v_ratio": round(d_v_ratio, 3),
            "content_ratio": round(content_ratio, 4),
            "_paras": paras,
            "_states": states,
            "_trans": trans,
        }
        return feats

    def infer_archetype(self, feats: dict) -> List[dict]:
        """计算草稿在 35 维纯形式特征空间中与 7 大无监督文风原型的相似度排名。"""
        vec = np.array([float(feats[k]) for k in ARCH_MATCH_KEYS], dtype=np.float64)
        z = np.clip((vec - self.global_mu) / self.global_sd, -3.5, 3.5)
        scored = []
        for aid, a in self.archetypes.items():
            cz = np.array([float(a["z_profile"].get(k, 0.0)) for k in ARCH_MATCH_KEYS], dtype=np.float64)
            dist = float(np.linalg.norm(z - cz))
            sim = float(np.dot(z, cz) / (np.linalg.norm(z) * np.linalg.norm(cz) + 1e-8))
            scored.append({
                "archetype_id": aid,
                "name": a["name"],
                "distance": round(dist, 2),
                "cosine_sim": round(sim, 3),
                "avg_bgm_score": a["avg_bgm_score_v15"],
            })
        scored.sort(key=lambda x: x["distance"])
        return scored

    # =====================================================================
    # 工具 4：100 维双语料词向量语义换词器
    # =====================================================================
    def semantic_word_smith(self, concept: str, category: Optional[str] = None, top_k: int = 12) -> dict:
        w = (concept or "").strip()
        if not w:
            return {"error": "请提供非空概念词（如 愤怒、微笑、光芒、魔法、沉默）。"}

        v_el, v2i_el, e_el = self.emb_data["elite"]
        v_re, v2i_re, e_re = self.emb_data["rest"]
        v_all, v2i_all, e_all = self.emb_data["all"]

        def _nn(word: str, vocab: List[str], v2i: Dict[str, int], emb: np.ndarray, k: int) -> List[Tuple[str, float]]:
            if word not in v2i:
                return []
            idx = v2i[word]
            sims = emb @ emb[idx]
            sims[idx] = -2.0
            kk = min(k, len(vocab) - 1)
            ids = np.argpartition(sims, -kk)[-kk:]
            ids = ids[np.argsort(sims[ids])[::-1]]
            return [(vocab[i], round(float(sims[i]), 3)) for i in ids]

        # 若精确词不在精华词表，则寻找最相关的子串或全库词
        resolved_word = w
        fallback_candidates = []
        if w not in v2i_el and w not in v2i_all:
            fallback_candidates = [x for x in v_el if w in x or x in w][:8]
            if fallback_candidates:
                resolved_word = fallback_candidates[0]

        el_nn = _nn(resolved_word, v_el, v2i_el, e_el, top_k)
        re_nn = _nn(resolved_word, v_re, v2i_re, e_re, top_k)
        all_nn = _nn(resolved_word, v_all, v2i_all, e_all, top_k)

        el_set = {x[0] for x in el_nn}
        re_set = {x[0] for x in re_nn}
        elite_distinct = [x for x in el_nn if x[0] not in re_set]
        rest_cliche_drift = [x for x in re_nn if x[0] not in el_set]

        cid = self._resolve_category_id(category)
        genre_bonus = []
        if cid:
            sc = self._connect_ro(self.semantic_db_path)
            try:
                genre_bonus = [
                    {"word": r[0], "slot": r[1], "z": r[2]}
                    for r in sc.execute(
                        "SELECT word, slot, z_score FROM pos_lexicon_contrast "
                        "WHERE scope=? AND direction='elite' AND (word LIKE ? OR z_score>=2.5) "
                        "ORDER BY (word LIKE ?) DESC, z_score DESC LIMIT 10",
                        (cid, f"%{w[:1]}%", f"%{w[:1]}%"),
                    )
                ]
            finally:
                sc.close()

        return {
            "query": w,
            "resolved_concept": resolved_word,
            "fallback_matches": fallback_candidates,
            "elite_neighbors_recommended": [{"word": a, "sim": b, "elite_unique": a not in re_set} for a, b in el_nn],
            "elite_distinct_highlights": [a for a, _ in elite_distinct],
            "rest_neighbors_cliche_warning": [a for a, _ in rest_cliche_drift],
            "all_corpus_neighbors": [{"word": a, "sim": b} for a, b in all_nn[:8]],
            "genre_related_elite_words": genre_bonus if cid else None,
            "writing_tip": (
                f"写【{resolved_word}】时，优先借用精华独有语义场（{'、'.join(a for a, _ in elite_distinct[:6]) or '无'}），"
                f"警惕滑向去精华脸谱化表达（{'、'.join(a for a, _ in rest_cliche_drift[:6]) or '无'}）。"
                if el_nn else f"词表暂未收录【{w}】，请尝试更通用的 2 字核心实词（如 愤怒、微笑、寂静、光线、恐惧）。"
            ),
        }

    # =====================================================================
    # 工具 5：廉价套话、过度副词与模板搭配逐句扫描仪
    # =====================================================================
    def check_cliches_and_collocations(self, text: str, category: Optional[str] = None) -> dict:
        self._reload_decision_if_changed()
        clean = html.unescape(text or "").replace("\r\n", "\n").replace("\r", "\n")
        paras = [p.strip() for p in clean.split("\n") if p.strip()]
        n_chars = max(len("".join(paras)), 1)
        k = max(n_chars / 1000.0, 0.2)
        strictness = self.decision.get("settings", {}).get("blacklist_strictness", "balanced")
        mult = 0.75 if strictness == "strict" else (1.35 if strictness == "soft" else 1.0)

        hard_hits = []
        for name, pat, reason, seed in HARD_CLICHE_PATTERNS:
            rgx = re.compile(pat)
            locs = []
            for pi, p in enumerate(paras, 1):
                if rgx.search(p):
                    locs.append({"para": pi, "excerpt": p[:90]})
            if locs:
                alts = [x["word"] for x in self.semantic_word_smith(seed, top_k=6).get("elite_neighbors_recommended", [])[:5]]
                hard_hits.append({
                    "pattern": name,
                    "count": len(locs),
                    "reason": reason,
                    "elite_alternatives_hint": alts,
                    "locations": locs[:5],
                })

        water_alerts = []
        for w, (limit_pk, tip) in WATER_WORD_LIMITS.items():
            cnt = clean.count(w)
            density = cnt / k
            min_cnt = 1 if strictness == "strict" else 2
            if cnt >= min_cnt and density > limit_pk * mult:
                locs = [{"para": pi, "excerpt": p[:80]} for pi, p in enumerate(paras, 1) if w in p][:5]
                water_alerts.append({
                    "word": w,
                    "count": cnt,
                    "density_per_k": round(density, 2),
                    "recommended_max_per_k": round(limit_pk * mult, 2),
                    "advice": tip,
                    "locations": locs,
                })

        # 额外扫描用户裁决黑名单 + 当前赛道专属去精 Top 搭配
        cid = self._resolve_category_id(category)
        genre_hits = []
        if cid:
            sc = self._connect_ro(self.semantic_db_path)
            try:
                bad_cols = [
                    r[0] for r in sc.execute(
                        "SELECT phrase FROM collocation_contrast WHERE scope=? AND direction='rest' ORDER BY rank LIMIT 15",
                        (cid,),
                    )
                ]
            finally:
                sc.close()
            for ph in bad_cols:
                parts = ph.split("+")
                if len(parts) == 2:
                    rgx = re.compile(re.escape(parts[0]) + r".{0,3}" + re.escape(parts[1]))
                    locs = [{"para": pi, "excerpt": p[:80]} for pi, p in enumerate(paras, 1) if rgx.search(p)]
                    if locs:
                        genre_hits.append({"collocation": ph, "count": len(locs), "locations": locs[:3]})

        # 标点刷屏定位
        spam_locs = []
        for pi, p in enumerate(paras, 1):
            if PUNCT_SPAM_RE.search(p) or (p.count("！") + p.count("!") >= 3) or (p.count("……") >= 3):
                spam_locs.append({"para": pi, "excerpt": p[:90]})

        total_issues = sum(h["count"] for h in hard_hits) + len(water_alerts) + len(genre_hits) + len(spam_locs)
        return {
            "chars": n_chars,
            "strictness": strictness,
            "total_flagged_issues": total_issues,
            "hard_cliches": hard_hits,
            "overused_water_words": water_alerts,
            "genre_cliche_collocations": genre_hits,
            "punctuation_overload_paras": spam_locs[:8],
            "summary": (
                "洁净度优秀，未检出显著廉价套话或水词堆积。"
                if total_issues == 0
                else f"共定位 {len(hard_hits)} 类硬套话、{len(water_alerts)} 项高频水词超标、{len(genre_hits)} 项本赛道陈旧搭配、{len(spam_locs)} 处情绪标点过载，建议按段精准替换。"
            ),
        }

    # =====================================================================
    # 工具 10：现代 LLM AI 味专项雷达（基于 665 部人类精华 P5/P95 实证标定）
    # =====================================================================
    def detect_ai_flavor(self, text: str, precomputed_feats: Optional[dict] = None) -> dict:
        """检测现代大模型特有的深层结构 AI 味（覆盖 GPT 瀑布/公文腔、Claude 悬停/冷淡腔、Gemini 高文采工整译制腔）。
        所有红线阈值均经 120–665 部真实人类精华轻小说 P5/P95 分位数标定，兼顾高检出率与极低误伤率。"""
        clean = html.unescape(text or "").replace("\r\n", "\n").replace("\r", "\n")
        paras = [p.strip() for p in clean.split("\n") if p.strip()]
        full_no_nl = "".join(paras)
        n_chars = len(full_no_nl)
        if n_chars < 150:
            return {"error": f"文本过短（仅 {n_chars} 字），至少需要 300 字以上方可检测 LLM 结构 AI 味。"}

        feats = precomputed_feats if precomputed_feats is not None else self.extract_draft_features(clean)
        k = max(n_chars / 1000.0, 0.2)
        narr_only = DIALOGUE_SPAN_RE.sub(" ", clean)
        nk = max(len(re.sub(r"\s+", "", narr_only)) / 1000.0, 0.2)

        narr_paras = [p for p in paras if not DIALOGUE_START_RE.match(p)]
        n_narr = max(len(narr_paras), 1)
        one_sent_ratio = sum(1 for p in narr_paras if len(re.findall(r"[。！？!?]", p)) <= 1) / n_narr

        def _find_samples(pat: str, target_paras: List[str], limit: int = 3) -> List[dict]:
            rgx = re.compile(pat)
            out = []
            for pi, p in enumerate(target_paras, 1):
                if rgx.search(p):
                    out.append({"para": pi, "excerpt": p[:88]})
                    if len(out) >= limit:
                        break
            return out

        signals: List[dict] = []
        risk = 0.0

        # 1. 严重词汇复读坍塌（全量 665 部人类精华 P5 = 0.691；主流 AI 长文常跌至 0.55–0.62）
        mattr = float(feats["mattr_500"])
        if n_chars >= 1200 and mattr < 0.675:
            pts = min(32.0, (0.685 - mattr) * 260.0)
            risk += pts
            signals.append({
                "id": "vocab_collapse",
                "family": "GPT/Claude 共性",
                "title": f"严重词汇复读坍塌（MATTR={mattr:.3f}，跌破 95% 人类精华底线 0.691）",
                "value": round(mattr, 4),
                "human_elite_baseline": "P5=0.691 / P50=0.767",
                "severity": "high" if mattr < 0.63 else "medium",
                "risk_points": round(pts, 1),
                "advice": "打破高频句首主语与固定动词复读，但切勿用生僻半文言词硬凑，宜通过具象动作与场景细节自然扩充词表。",
                "samples": [],
            })

        # 2. 情绪标点死水化（665 部人类精华 P5(感叹+省略) = 1.04/千字；GPT/Claude 长文常接近 0.00）
        excl_ellip_pk = float(feats["excl_per_k"]) + float(feats["ellipsis_per_k"])
        if n_chars >= 1500 and excl_ellip_pk < 0.85:
            pts = min(20.0, (0.95 - excl_ellip_pk) * 22.0)
            risk += pts
            signals.append({
                "id": "flat_emotion_punct",
                "family": "GPT/克制型 LLM 共性",
                "title": f"情绪标点死水化（感叹+省略仅 {excl_ellip_pk:.2f}/千字，低于 95% 人类精华 1.04/千字）",
                "value": round(excl_ellip_pk, 2),
                "human_elite_baseline": "P5=1.04 / P50=6.25 (/千字)",
                "severity": "high" if excl_ellip_pk < 0.35 else "medium",
                "risk_points": round(pts, 1),
                "advice": "整篇读感过于冷静机械、像会议纪要。在真实情绪波动、惊愕或欲言又止瞬间保留适量 `!` 或 `……` 恢复活人呼吸感。",
                "samples": [],
            })

        # 3. 极端瀑布流单句切段（120 部人类精华 P95 = 88.8%；GPT 一行一句体常达 92%–100%）
        if len(narr_paras) >= 20 and one_sent_ratio >= 0.89:
            pts = min(22.0, (one_sent_ratio - 0.85) * 150.0)
            risk += pts
            signals.append({
                "id": "waterfall_single_sentence",
                "family": "GPT 瀑布流特征",
                "title": f"极端一行一句瀑布流（{one_sent_ratio*100:.1f}% 的叙述段仅 1 句话，超过人类精华 P95=88.8%）",
                "value": round(one_sent_ratio * 100, 1),
                "human_elite_baseline": "P50=59.9% / P95=88.8%",
                "severity": "high",
                "risk_points": round(pts, 1),
                "advice": "将因果相连的 2–4 句叙述合并成完整镜头段，不要每说一句话就机械换行。",
                "samples": [{"para": i, "excerpt": p[:80]} for i, p in enumerate(narr_paras[:3], 1)],
            })

        # 4. 同构工整比喻轰炸（人类精华 P90=0.00 / P95=0.15；Gemini Neon 高达 1.07/千字）
        pat_simile = r"(?:像|仿佛|犹如|宛如)(?:一[只块枚头团段道抹缕丝层片个]|某种)"
        c_sim = len(re.findall(pat_simile, narr_only))
        r_sim = c_sim / nk
        if c_sim >= 2 and r_sim >= 0.45:
            pts = min(20.0, (r_sim - 0.25) * 22.0)
            risk += pts
            signals.append({
                "id": "template_simile_spam",
                "family": "Gemini 高文采 AI 味",
                "title": f"同构工整比喻过密（{r_sim:.2f}/千字叙述，人类精华 P95 仅 0.15）",
                "value": round(r_sim, 2),
                "human_elite_baseline": "P90=0.00 / P95=0.15 (/千字)",
                "severity": "high" if r_sim >= 0.85 else "medium",
                "risk_points": round(pts, 1),
                "advice": "删去一半以上“像一只/一块/一枚……的……”修辞，直接白描物理形态、温度与动作，留白更有高级感。",
                "samples": _find_samples(pat_simile, paras),
            })

        # 5. 译制美剧微表情 & AI 惊悚解说腔（人类精华 P95=0.14；Gemini Neon 高达 1.47/千字）
        pat_drama = r"撇了撇嘴|皱了皱眉|耸了耸肩|轻笑了一声|僵在原地|令人头皮发麻|令人窒息|更诡异的是|静得可怕|死寂了|没有任何错认的可能|沉默了很久，久到|眼底闪过|空气(?:仿佛)?凝固"
        c_dra = len(re.findall(pat_drama, clean))
        r_dra = c_dra / k
        if c_dra >= 2 and r_dra >= 0.35:
            pts = min(22.0, (r_dra - 0.15) * 18.0)
            risk += pts
            signals.append({
                "id": "dramatic_ai_tropes",
                "family": "Gemini / 译制腔 AI 味",
                "title": f"高频 AI 译制微表情与惊悚解说腔（{r_dra:.2f}/千字，人类精华 P95 仅 0.14）",
                "value": round(r_dra, 2),
                "human_elite_baseline": "P50=0.00 / P95=0.14 (/千字)",
                "severity": "high" if r_dra >= 0.80 else "medium",
                "risk_points": round(pts, 1),
                "advice": "删掉“更诡异的是/令人头皮发麻/死寂了/撇了撇嘴/耸了耸肩”等旁白解说与套路表情，让事实本身产生惊悚感。",
                "samples": _find_samples(pat_drama, paras),
            })

        # 6. 叙述段抽象质感贴纸（人类精华 P95=1.25；Gemini Neon 高达 3.21/千字）
        pat_abs = r"某种|一种|一抹|一丝|一缕|一股"
        c_abs = len(re.findall(pat_abs, narr_only))
        r_abs = c_abs / nk
        if c_abs >= 4 and r_abs >= 1.65:
            pts = min(16.0, (r_abs - 1.25) * 8.5)
            risk += pts
            signals.append({
                "id": "abstract_filler_stickers",
                "family": "Gemini / 通用 LLM 味",
                "title": f"抽象质感限定词过密（某种/一种/一丝/一抹/一股 达 {r_abs:.2f}/千字叙述，超人类精华 P95=1.25）",
                "value": round(r_abs, 2),
                "human_elite_baseline": "P50=0.45 / P95=1.25 (/千字)",
                "severity": "high" if r_abs >= 2.5 else "medium",
                "risk_points": round(pts, 1),
                "advice": "直接说出具体的颜色、声音或情绪，删掉故作神秘的“某种……”“一丝……”“一股……”。",
                "samples": _find_samples(pat_abs, paras),
            })

        # 7. 冷淡推拒与悬停模板（人类精华 P95=0.33；Claude 同人高达 3.02/千字）
        pat_cold = r"没有(?:立刻)?(?:回答|开口|说话|回头|作答|否认|追问|出声|再说)|略作停顿|过了一会儿|好一会儿|好一段时间|手指.{0,4}收紧|停在半空"
        c_cld = len(re.findall(pat_cold, narr_only))
        r_cld = c_cld / nk
        if c_cld >= 3 and r_cld >= 0.70:
            pts = min(24.0, (r_cld - 0.35) * 11.0)
            risk += pts
            signals.append({
                "id": "claude_cold_refusal_loops",
                "family": "Claude 长文 AI 味",
                "title": f"高频冷淡推拒与悬停微动作模板（{r_cld:.2f}/千字叙述，人类精华 P95 仅 0.33）",
                "value": round(r_cld, 2),
                "human_elite_baseline": "P50=0.00 / P95=0.33 (/千字)",
                "severity": "high" if r_cld >= 1.4 else "medium",
                "risk_points": round(pts, 1),
                "advice": "避免反复写“没有回答/没有回头/略作停顿/过了一会儿/手指收紧”，改用人物具体动作推进下一拍。",
                "samples": _find_samples(pat_cold, paras),
            })

        # 8. GPT 理性公文腔 & 机械短对话标签（人类精华 P95=0.38；GPT 终章高达 2.64/千字）
        pat_gpt = r"从[^，。]{1,8}角度|意味着|无法量化|客观描述|自然扩散|出发点如何|不代表[^，。]{1,12}没有意义|某种程度上|我说道。|她说道。|他说道。|我问。|她问。|他问。|我回答。|她回答。"
        c_gpt = len(re.findall(pat_gpt, clean))
        r_gpt = c_gpt / k
        if c_gpt >= 3 and r_gpt >= 0.65:
            pts = min(22.0, (r_gpt - 0.35) * 11.0)
            risk += pts
            signals.append({
                "id": "gpt_bureaucratic_tone",
                "family": "GPT 公文与机械标签味",
                "title": f"高频理性公文腔或机械短标签（{r_gpt:.2f}/千字，人类精华 P95 仅 0.38）",
                "value": round(r_gpt, 2),
                "human_elite_baseline": "P50=0.00 / P95=0.38 (/千字)",
                "severity": "high" if r_gpt >= 1.2 else "medium",
                "risk_points": round(pts, 1),
                "advice": "把“我说道。/她问。”融入前后动作，把“从法律角度/无法量化/意味着”等报告腔改成活人日常口语。",
                "samples": _find_samples(pat_gpt, paras),
            })

        # 9. 连续同头排比段 / 否定对称句高频（严格高红线，避免误伤西尾系正常修辞）
        pat_neg = r"(?:不是[^。！？\n]{1,22}而是|并非[^。！？\n]{1,22}而是|并不是[^。！？\n]{1,24}[。，]|没有[^。！？\n]{1,12}，也没有|既不[^。！？\n]{1,12}也不)"
        c_neg = len(re.findall(pat_neg, clean))
        r_neg = c_neg / k
        c_ana = sum(
            1 for i in range(len(paras) - 1)
            if len(paras[i]) >= 5 and len(paras[i + 1]) >= 5
            and paras[i][:2] == paras[i + 1][:2]
            and not DIALOGUE_START_RE.match(paras[i])
        )
        r_ana = c_ana / k
        if (c_neg >= 4 and r_neg >= 1.15) or (c_ana >= 4 and r_ana >= 1.15):
            pts = min(14.0, max(r_neg - 0.90, r_ana - 0.90) * 16.0)
            risk += pts
            signals.append({
                "id": "symmetric_negation_or_anaphora",
                "family": "通用 LLM 修辞惯性",
                "title": f"高频否定对称句({r_neg:.2f}/千)或同头排比段({r_ana:.2f}/千)偏多",
                "value": round(max(r_neg, r_ana), 2),
                "human_elite_baseline": "否定对称 P95=0.76 / 同头排比 P95=0.78",
                "severity": "medium",
                "risk_points": round(pts, 1),
                "advice": "删去机械对称的“不是A而是B”与连续同开头排比段，直接陈述肯定事实。",
                "samples": _find_samples(pat_neg, paras),
            })

        # 10. 话语维度严重真空 + 理性节拍器感（长文 ≥2000 字且 S/I 极端归零，或节拍器句长 CV<0.60 配零感叹号）
        st_i_p = float(feats["state_I"]) * 100.0
        st_s_p = float(feats["state_S"]) * 100.0
        if n_chars >= 2000 and (st_i_p < 0.25 or st_s_p < 0.45):
            # 若同时伴随情绪标点过冷、高 AI 模板或句长偏平，则属于典型 AI 外部报幕/会议纪要；孤立出现则降权以防误伤纯辩论名作
            co_hits = (1 if excl_ellip_pk < 0.85 else 0) + (1 if float(feats["sent_cv"]) < 0.60 else 0) + (1 if risk >= 20.0 else 0)
            if co_hits >= 1:
                pts = 11.0 if co_hits >= 2 else 7.5
                risk += pts
                miss = "心理内省归零(I<0.25%)" if st_i_p < 0.25 else "环境感官几乎归零(S<0.45%，白屋子圆桌会议感)"
                signals.append({
                    "id": "discourse_vacuum",
                    "family": "AI 外部报幕 / 会议纪要感",
                    "title": f"话语维度严重真空：{miss}（I={st_i_p:.1f}%, S={st_s_p:.1f}%）",
                    "value": round(min(st_i_p, st_s_p), 2),
                    "human_elite_baseline": "人类精华 P5: I≥0.77%, S≥0.39%",
                    "severity": "high" if co_hits >= 2 else "medium",
                    "risk_points": round(pts, 1),
                    "advice": "补入真实人物心理折射或光线/声音/温度细节，避免全篇只剩外部信息推演。",
                    "samples": [],
                })

        # 11. 理性会议纪要复合腔（GPT 加约束版 S3/S4 核心指纹：句长偏平 CV<0.60 + 感叹省略死水<0.5 + 景物感官极薄 S<0.6%）
        if n_chars >= 2000 and float(feats["sent_cv"]) < 0.60 and excl_ellip_pk < 0.50 and st_s_p < 0.80:
            pts = 14.0
            risk += pts
            signals.append({
                "id": "gpt_sterile_meeting_minutes",
                "family": "GPT 加约束理性会议纪要味",
                "title": f"复合死水公文/会议纪要腔（CV={feats['sent_cv']:.2f} 偏平 + 感叹省略={excl_ellip_pk:.2f} 死水 + 景物仅 {st_s_p:.1f}%）",
                "value": round(float(feats["sent_cv"]), 3),
                "human_elite_baseline": "人类精华 P50: CV=0.67 / 感叹省略=6.25 / 景物=2.4%",
                "severity": "high",
                "risk_points": pts,
                "advice": "打破全篇理性分析+平直陈述的圆桌会议感：制造长短句骤切，允许人物说非理性气话，穿插环境感官与情绪波动。",
                "samples": [],
            })

        risk_score = round(min(100.0, risk), 1)
        risk_level = (
            "极高_典型重度AI腔" if risk_score >= 55 else
            "高_明显LLM写作味" if risk_score >= 34 else
            "中_轻度AI痕迹" if risk_score >= 16 else
            "低_自然人类语感"
        )
        signals.sort(key=lambda x: x["risk_points"], reverse=True)
        return {
            "chars": n_chars,
            "ai_flavor_risk_score": risk_score,
            "risk_level": risk_level,
            "triggered_count": len(signals),
            "matched_signals": signals,
            "summary": (
                "未检出显著现代 LLM 模板化 AI 味，文本自然度良好。"
                if not signals
                else f"检出 {len(signals)} 项现代 LLM 典型 AI 味特征（风险分 {risk_score}/100，等级：{risk_level}），优先修复 Top 项即可大幅去味。"
            ),
        }

    # =====================================================================
    # 工具 3：全维度零循环草稿实时体检与病句定位（核心主力工具）
    # =====================================================================
    def audit_draft(
        self,
        text: str,
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        reference_work: Optional[str] = None,
        is_opening: bool = False,
    ) -> dict:
        self._reload_decision_if_changed()
        feats = self.extract_draft_features(text)
        n_chars = feats["n_chars"]
        if n_chars < 150:
            return {"error": f"文本过短（仅 {n_chars} 字），请至少提供 300 字以上的轻小说草稿以获得稳定统计体检。"}

        paras: List[str] = feats["_paras"]
        states: List[str] = feats["_states"]
        inferred_rank = self.infer_archetype(feats)
        best_inferred = inferred_rank[0]

        ref = self.resolve_work(reference_work) if reference_work else None
        cid = self._resolve_category_id(category) or (ref["category_id"] if ref else None)

        if archetype_id is not None and archetype_id in self.archetypes:
            target_aid = archetype_id
            arch_source = "user_specified"
        elif ref is not None:
            target_aid = int(ref["archetype_id"])
            arch_source = f"from_reference:{ref['primary_title']}"
        else:
            target_aid = best_inferred["archetype_id"]
            arch_source = "auto_inferred_nearest"

        arch = self.archetypes[target_aid]
        eb = self.arch_elite_bands[target_aid]
        cliche_res = self.check_cliches_and_collocations(text, category=cid)
        ai_res = self.detect_ai_flavor(text, precomputed_feats=feats)

        # ---- 分项评分（0-100，严格围绕【普适铁律 + 当前原型精华区间 + 双引擎反AI味】，杜绝一刀切！） ----
        issues: List[dict] = []
        strengths: List[str] = []

        # 1) 信息密度与词汇丰富度 (25分)
        s_info = 25.0
        z_delta = feats["zlib_delta_vs_elite_pct"]
        if z_delta < -2.2:
            s_info -= min(10.0, abs(z_delta + 1.2) * 2.5)
            issues.append({
                "severity": "high", "dimension": "信息与词汇",
                "title": f"物理信息熵偏低（较同长度精华低 {abs(z_delta):.2f}%）",
                "detail": "文本重复结构偏多或有效信息稀释，类似去精华流水账。",
                "action": "合并冗余过渡句，用更具体的动作、名词与感官细节替换空泛修饰。",
            })
        elif z_delta >= -0.3:
            strengths.append(f"物理信息熵扎实（较同长度精华 {z_delta:+.2f}%）")

        mattr_low = eb["mattr_500"][0] - 0.015
        if feats["mattr_500"] < mattr_low:
            # 严重复读坍塌（跌破全库 665 部人类精华 P5=0.691 达 0.02+）突破原 10 分封顶，防复读机混入 S 级
            gap = mattr_low - feats["mattr_500"]
            if n_chars >= 1200 and feats["mattr_500"] < 0.67:
                s_info -= min(18.0, 9.0 + (0.67 - feats["mattr_500"]) * 95.0)
                sev_m = "high"
                det_m = "跌破 95% 人类精华底线(0.691)，呈现典型大模型高频词与句式复读。"
            else:
                s_info -= min(9.5, gap * 165.0)
                sev_m = "medium"
                det_m = "同一动词/形容词或句首主语在短距离内重复频次偏高。"
            issues.append({
                "severity": sev_m, "dimension": "信息与词汇",
                "title": f"局部词汇丰富度 MATTR 偏低（当前 {feats['mattr_500']:.3f}，本原型精华下限 {eb['mattr_500'][0]:.3f}）",
                "detail": det_m,
                "action": "通过具体动作与场景细节扩充用词，避免用生僻半文言词硬凑。",
            })
        elif feats["mattr_500"] >= eb["mattr_500"][1]:
            strengths.append(f"词汇丰富度达到本原型精华中位以上（MATTR={feats['mattr_500']:.3f}）")

        # 2) 段落结构、句法起伏与话语流转 (25分)
        s_rhythm = 25.0
        long_p = feats["para_long_share"] * 100.0
        short_p = feats["para_short_share"] * 100.0
        if long_p < max(2.0, eb["para_long_share"][0] * 0.7):
            s_rhythm -= 6.5
            issues.append({
                "severity": "high", "dimension": "节奏与段落",
                "title": f"缺少 81-160 字扎实中长段锚点（当前 {long_p:.1f}%，本原型精华推荐 {eb['para_long_share'][0]:.1f}%-{eb['para_long_share'][2]:.1f}%）",
                "detail": "12/12 赛道全胜铁律：缺乏扎实段落会使章节显得轻飘、像大纲碎段。",
                "action": "在情绪转折、心理展开或场景切入处合并 2-3 个碎段，写成 90-140 字完整镜头段。",
            })
        if short_p > eb["para_short_share"][2] + 8.0:
            s_rhythm -= 5.0
            issues.append({
                "severity": "medium", "dimension": "节奏与段落",
                "title": f"16-35 字机械短段偏多（当前 {short_p:.1f}%，本原型精华上限参考 {eb['para_short_share'][2]:.1f}%）",
                "detail": "过多等长碎段易造成流水账阅读疲劳。",
                "action": "拉开段落长度方差：短句加速 + 中长段定格交替。",
            })
        if feats["sent_cv"] < eb["sent_cv"][0] - 0.05:
            s_rhythm -= 5.5 if feats["sent_cv"] < 0.59 else 4.5
            issues.append({
                "severity": "high" if feats["sent_cv"] < 0.57 else "medium", "dimension": "节奏与段落",
                "title": f"句长起伏偏平（CV={feats['sent_cv']:.2f}，本原型精华目标 ≥{eb['sent_cv'][0]:.2f}）",
                "detail": "相邻句子长度过于均匀（节拍器感），缺少长短骤切的呼吸张力。",
                "action": "在长铺垫句(≥32字)后刻意衔接一句 ≤10 字短句收束。",
            })
        elif feats["sent_cv"] >= eb["sent_cv"][1]:
            strengths.append(f"句长起伏节奏出色（CV={feats['sent_cv']:.2f}）")

        # 心理内省 I & 景物氛围 S 检查（跨赛道铁律 + 同原型神作纠偏 + 长文归零重罚）
        st_i = feats["state_I"] * 100.0
        st_s = feats["state_S"] * 100.0
        if st_i < max(1.2, eb["state_I"][0] * 0.6):
            zero_i = n_chars >= 2000 and st_i < 0.35
            s_rhythm -= 7.0 if zero_i else 4.5
            issues.append({
                "severity": "high" if zero_i else "medium", "dimension": "话语功能",
                "title": f"心理内省段{'严重缺失' if zero_i else '偏少'}（当前 {st_i:.1f}%，本原型精华中位 {eb['state_I'][1]:.1f}%）",
                "detail": "跨 11/12 赛道核心分水岭：缺少动作/对话后的内心折射会显得人物纸片化或沦为外部镜头报幕。",
                "action": "在关键动作后补写 1-2 段视角人物的真实思辨、犹豫或反讽体悟（增强 A→I 与 I→I）。",
            })
        if st_s < max(0.8, eb["state_S"][0] * 0.5) and n_chars >= 600:
            zero_s = n_chars >= 2000 and st_s < 0.45
            s_rhythm -= 6.5 if zero_s else 4.0
            extra = "（注：在 #2 高能喜剧流内部，景物氛围停顿正是神作与水文第 1 大分水岭 d=+0.47！）" if target_aid == 2 else ""
            issues.append({
                "severity": "high" if zero_s else "medium", "dimension": "话语功能",
                "title": f"景物/环境氛围切镜{'严重真空' if zero_s else '偏少'}（当前 {st_s:.1f}%，本原型精华中位 {eb['state_S'][1]:.1f}%）",
                "detail": f"缺少环境光线、声响、温度锚点容易沦为“白屋子里的悬浮对话”{extra}",
                "action": "在场景转折或对白停顿处穿插 1-2 句具体感官环境描写，并顺势触发人物心境（S→I）。",
            })

        # 扫描连续碎段水文区间 & 连环纯干聊区间
        frag_runs = []
        run_start = None
        for idx, (p, st) in enumerate(zip(paras, states), 1):
            if st != "D" and len(p) <= 28:
                if run_start is None:
                    run_start = idx
            else:
                if run_start is not None and idx - run_start >= 5:
                    frag_runs.append({"paras": f"第{run_start}-{idx-1}段", "count": idx - run_start, "sample": paras[run_start - 1][:50]})
                run_start = None
        if run_start is not None and len(paras) + 1 - run_start >= 5:
            frag_runs.append({"paras": f"第{run_start}-{len(paras)}段", "count": len(paras) + 1 - run_start, "sample": paras[run_start - 1][:50]})
        if frag_runs:
            s_rhythm -= min(5.0, len(frag_runs) * 2.5)
            issues.append({
                "severity": "medium", "dimension": "节奏与段落",
                "title": f"检出 {len(frag_runs)} 处连续碎段叙述区间",
                "detail": "连续 5 段以上均为 ≤28 字短叙述段：" + "；".join(f"{r['paras']}({r['count']}段)" for r in frag_runs[:3]),
                "action": "将这些连续碎段按因果/镜头逻辑合并重组为有起伏的段落。",
            })

        # 3) 标点克制与对话节拍 (25分)
        s_punct = 25.0
        dlg_pct = feats["dialogue_ratio"] * 100.0
        dlg_hi = eb["dialogue_ratio"][2] + 9.0
        if dlg_pct > dlg_hi:
            s_punct -= min(8.0, (dlg_pct - dlg_hi) * 0.45)
            issues.append({
                "severity": "high", "dimension": "对话与标点",
                "title": f"对话占比偏高（当前 {dlg_pct:.1f}%，本原型精华参考 {eb['dialogue_ratio'][0]:.0f}%-{eb['dialogue_ratio'][2]:.0f}%）",
                "detail": "跨 11/12 赛道铁律：台词挤压叙述会导致画面感、动作感与心理深度下滑。",
                "action": "删去寒暄废话台词，把部分口头说明转化为动作描写或视角心理。",
            })
        excl_max = eb["excl_per_k"][2] + 1.5
        if feats["excl_per_k"] > excl_max:
            s_punct -= min(7.0, (feats["excl_per_k"] - excl_max) * 1.4)
            issues.append({
                "severity": "high", "dimension": "对话与标点",
                "title": f"感叹号过载（当前 {feats['excl_per_k']:.1f}/千字，本原型精华上限参考 {eb['excl_per_k'][2]:.1f}/千字）",
                "detail": "12/12 赛道全胜铁律：过度依赖感叹号制造廉价亢奋感。",
                "action": "仅在真正情绪破防/大喊瞬间保留 `!`，其余改用句号配冷峻动作或短句节拍。",
            })
        else:
            strengths.append(f"感叹号克制得当（{feats['excl_per_k']:.1f}/千字）")

        ellip_max = eb["ellipsis_per_k"][2] + 2.0
        if feats["ellipsis_per_k"] > ellip_max:
            s_punct -= min(5.0, (feats["ellipsis_per_k"] - ellip_max) * 0.9)
            issues.append({
                "severity": "medium", "dimension": "对话与标点",
                "title": f"省略号偏多（当前 {feats['ellipsis_per_k']:.1f}/千字，本原型精华上限参考 {eb['ellipsis_per_k'][2]:.1f}/千字）",
                "detail": "过多 `……` 会让节奏拖泥带水。",
                "action": "用具体沉默动作（垂下视线、手指摩挲杯沿、停顿两秒）替代一半以上省略号。",
            })
        if feats["punct_spam_per_k"] > 0.6:
            s_punct -= min(6.0, feats["punct_spam_per_k"] * 2.2)
            issues.append({
                "severity": "high", "dimension": "对话与标点",
                "title": f"检出连续情绪标点刷屏（{feats['punct_spam_per_k']:.1f}/千字，如 !! / ?!）",
                "detail": "跨 11/12 赛道明确劣化信号。",
                "action": "将 `!!`、`?!`、`……！` 简化为单标点，靠台词措辞本身传递冲击力。",
            })

        # 连环纯干聊检测（#0 辩论流放宽到 10 段，其他 7 段）
        bare_dlg_limit = 10 if target_aid == 0 else 7
        bare_runs = []
        d_start = None
        for idx, st in enumerate(states, 1):
            if st == "D":
                if d_start is None:
                    d_start = idx
            else:
                if d_start is not None and idx - d_start >= bare_dlg_limit:
                    bare_runs.append({"paras": f"第{d_start}-{idx-1}段", "count": idx - d_start})
                d_start = None
        if d_start is not None and len(states) + 1 - d_start >= bare_dlg_limit:
            bare_runs.append({"paras": f"第{d_start}-{len(states)}段", "count": len(states) + 1 - d_start})
        if bare_runs:
            s_punct -= min(5.0, len(bare_runs) * 2.5)
            issues.append({
                "severity": "medium", "dimension": "对话与标点",
                "title": f"检出 {len(bare_runs)} 处连环零穿插纯对话（≥{bare_dlg_limit}轮）",
                "detail": "区间：" + "、".join(f"{r['paras']}({r['count']}轮)" for r in bare_runs),
                "action": "每 3-5 轮对白穿插一次段内微动作、视线移动或环境声响。",
            })

        # 倒 U 型标点情绪温度检测：既防上限刷屏，也防长文死水公文腔（665 精华 P5=1.04）
        excl_ellip_sum = feats["excl_per_k"] + feats["ellipsis_per_k"]
        if n_chars >= 1500 and excl_ellip_sum < 0.85:
            s_punct -= 5.5 if excl_ellip_sum < 0.35 else 3.0
            issues.append({
                "severity": "high" if excl_ellip_sum < 0.35 else "medium", "dimension": "对话与标点",
                "title": f"情绪标点过冷/死水化（感叹+省略仅 {excl_ellip_sum:.2f}/千字，低于 95% 人类精华 1.04）",
                "detail": "现代大模型常见矫枉过正：整篇几乎全用句号，读感偏冷像公文或会议纪要。",
                "action": "切勿把感叹号和省略号清零；在真实情绪波动、语塞或意外瞬间自然保留少量 `!` 或 `……`。",
            })

        # 4) 双引擎洁净度 (25分 = 人类网文套话去味 + 现代 LLM AI 味专项扣分)
        hard_cnt = sum(h["count"] for h in cliche_res["hard_cliches"])
        water_cnt = len(cliche_res["overused_water_words"])
        gcol_cnt = len(cliche_res["genre_cliche_collocations"])
        ai_risk = float(ai_res.get("ai_flavor_risk_score", 0.0))
        # 仅在明显超标（risk >= 16）时联动扣分，防止轻微特征误伤人类名作
        ai_penalty = min(18.0, max(0.0, (ai_risk - 14.0) * 0.34))
        s_clean = max(0.0, 25.0 - hard_cnt * 3.5 - water_cnt * 2.2 - gcol_cnt * 2.5 - ai_penalty)
        if hard_cnt == 0 and water_cnt == 0 and gcol_cnt == 0 and ai_risk < 16.0:
            strengths.append("双引擎洁净度极佳（零廉价网文套话，且现代 LLM AI 味极低）")
        else:
            if hard_cnt > 0 or water_cnt > 0 or gcol_cnt > 0:
                issues.append({
                    "severity": "high" if hard_cnt >= 2 or water_cnt >= 3 else "medium",
                    "dimension": "去套话洁净度",
                    "title": f"命中 {hard_cnt} 处网文硬套话、{water_cnt} 项高频水词超标、{gcol_cnt} 处赛道陈旧搭配",
                    "detail": "详见 cliche_diagnostics 精确段落与词向量替代建议。",
                    "action": "逐处替换列出的套话原句，消灭廉价网文翻译腔。",
                })
            if ai_risk >= 16.0:
                top_ai = "；".join(x["title"] for x in ai_res.get("matched_signals", [])[:3])
                issues.append({
                    "severity": "high" if ai_risk >= 34.0 else "medium",
                    "dimension": "反LLM AI味雷达",
                    "title": f"检出现代 LLM 写作味（风险分 {ai_risk:.1f}/100，等级：{ai_res.get('risk_level')}）",
                    "detail": top_ai,
                    "action": "按 ai_flavor_diagnostics 中定位的句式逐项改写，消除模板比喻、冷淡悬停、公文腔或死水节奏。",
                })

        s_info = round(max(0.0, s_info), 1)
        s_rhythm = round(max(0.0, s_rhythm), 1)
        s_punct = round(max(0.0, s_punct), 1)
        s_clean = round(max(0.0, s_clean), 1)
        total_score = round(s_info + s_rhythm + s_punct + s_clean, 1)

        if ai_risk >= 55.0:
            grade = "C_明显AI腔或水感/需重写" if total_score < 68 else "B_含重度LLM AI味/需去味精修"
        elif ai_risk >= 34.0:
            grade = "C_明显AI腔或水感/需重写" if total_score < 64 else "B_含明显LLM AI味/需去味精修"
        else:
            grade = (
                "S_准精华级" if total_score >= 86 else
                "A_优良轻小说" if total_score >= 76 else
                "B_及格需精修" if total_score >= 64 else
                "C_明显网文水感/需重写"
            )

        # 开篇前 800 字专项评估
        opening_eval = None
        if is_opening:
            hk = feats["opening_hook"]
            hk_stat = self.opening_hooks.get(hk, {})
            warn = None
            if hk == "设定/背景切入":
                warn = "高危预警：纯设定/背景起手在全库精华命中率仅 6.4%，建议改用「独白/内省」或「具体场景动作」切入，把设定延后拆碎！"
            elif hk == "对话直入":
                warn = "轻度预警：无情境锚点的纯对话开篇 BGM 均分垫底(6.54)，建议在前 2 段内立刻补足光线/空间方位或视角人物内心吐槽！"
            opening_eval = {
                "detected_hook": hk,
                "corpus_elite_rate_pct": hk_stat.get("elite_rate_pct", 0.0),
                "corpus_avg_bgm": hk_stat.get("avg_bgm_score_v15", 0.0),
                "warning": warn or "开篇钩子处于高胜率区间（独白内省/动作直入/景物氛围）。",
            }

        # 清理内部临时字段
        public_metrics = {
            "chars": n_chars,
            "paragraphs": feats["n_paras"],
            "zlib_raw_pct": round(feats["zlib_ratio_raw"] * 100, 2),
            "zlib_delta_vs_same_len_elite_pct": feats["zlib_delta_vs_elite_pct"],
            "mattr_500": feats["mattr_500"],
            "sent_mean": feats["sent_mean"],
            "sent_p90": feats["sent_p90"],
            "sent_cv": feats["sent_cv"],
            "rhythm_snap_pct": round(feats["rhythm_snap_rate"] * 100, 2),
            "para_short_16_35_pct": round(short_p, 1),
            "para_long_81_160_pct": round(long_p, 1),
            "dialogue_pct": round(dlg_pct, 1),
            "avg_dlg_len": feats["avg_dlg_len"],
            "short_dlg_le8_pct": round(feats["short_dlg_share"] * 100, 1),
            "pov_first_pct": round(feats["pov_first_ratio"] * 100, 1),
            "excl_per_k": feats["excl_per_k"],
            "ellipsis_per_k": feats["ellipsis_per_k"],
            "punct_spam_per_k": feats["punct_spam_per_k"],
            "simile_per_k": feats["simile_per_k"],
            "rhet_q_per_k": feats["rhet_q_per_k"],
            "discourse_5_states_pct": {
                "D_对话": round(feats["state_D"] * 100, 1),
                "A_动作": round(feats["state_A"] * 100, 1),
                "I_心理": round(st_i, 1),
                "S_景物": round(st_s, 1),
                "E_设定": round(feats["state_E"] * 100, 1),
            },
        }

        return {
            "overall_score": total_score,
            "grade": grade,
            "sub_scores": {
                "info_and_vocab_25": s_info,
                "rhythm_and_discourse_25": s_rhythm,
                "punct_and_dialogue_25": s_punct,
                "cliche_cleanliness_25": s_clean,
            },
            "benchmark_used": {
                "target_archetype_id": target_aid,
                "target_archetype_name": arch["name"],
                "benchmark_source": arch_source,
                "category_id": cid,
                "draft_actually_closest_archetypes": inferred_rank[:3],
                "style_drift_detected": best_inferred["archetype_id"] != target_aid,
            },
            "strengths": strengths,
            "actionable_issues": sorted(issues, key=lambda x: 0 if x["severity"] == "high" else 1),
            "opening_evaluation": opening_eval,
            "cliche_diagnostics": cliche_res,
            "ai_flavor_diagnostics": ai_res,
            "metrics": public_metrics,
        }

    # =====================================================================
    # 工具 6：精华原文范例实时检索 (Few-Shot 文风参考)
    # =====================================================================
    def find_reference_excerpts(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        subset: str = "elite",
        min_bgm: float = 0.0,
        tag: Optional[str] = None,
        limit: int = 5,
        excerpt_chars: int = 650,
    ) -> dict:
        cid = self._resolve_category_id(category)
        lim = max(1, min(int(limit), 12))
        ex_len = max(200, min(int(excerpt_chars), 2000))

        cc = self._connect_ro(self.catalog_db_path)
        try:
            cc.execute(f"ATTACH DATABASE '{self.semantic_db_path}' AS sem")
            has_samples = os.path.exists(self.samples_db_path)
            if has_samples:
                cc.execute(f"ATTACH DATABASE '{self.samples_db_path}' AS smp")

            where = ["q.is_mtl = 0", "q.script_line_ratio < 0.22"]
            params: List[Any] = []
            if subset == "elite":
                where.append("q.is_elite = 1")
            elif subset == "rest":
                where.append("q.is_elite = 0")
            if cid:
                where.append("w.category_id = ?")
                params.append(cid)
            if archetype_id is not None:
                where.append("wa.archetype_id = ?")
                params.append(int(archetype_id))
            if min_bgm > 0:
                where.append("w.bgm_score >= ?")
                params.append(float(min_bgm))
            if tag:
                where.append("w.tags_text LIKE ?")
                params.append(f"%{tag.strip()}%")
            if query and query.strip():
                q = f"%{query.strip()}%"
                where.append("(w.primary_title LIKE ? OR w.aliases_json LIKE ? OR w.bgm_author LIKE ? OR w.tags_text LIKE ? OR w.opening_excerpt LIKE ?)")
                params.extend([q, q, q, q, q])

            sample_col = "smp.works_raw.sample_text" if has_samples else "w.opening_excerpt"
            sample_join = "LEFT JOIN smp.works_raw ON w.work_id = smp.works_raw.work_id" if has_samples else ""

            sql = f"""
                SELECT w.work_id, w.primary_title, w.category_id, w.category_name,
                       w.bgm_score, w.bgm_votes, w.bgm_author, w.tags_text, w.pov,
                       w.dialogue_ratio, w.excl_per_k, q.elite_subtype, q.mattr_500,
                       wa.archetype_id, wa.archetype_name,
                       l.sent_mean, l.sent_cv, l.state_I, l.state_S, l.opening_hook,
                       {sample_col} AS raw_excerpt
                FROM works w
                JOIN work_quality q ON w.work_id = q.work_id
                JOIN sem.work_archetypes wa ON w.work_id = wa.work_id
                JOIN sem.work_linguistics l ON w.work_id = l.work_id
                {sample_join}
                WHERE {' AND '.join(where)}
                ORDER BY q.is_elite DESC, w.bgm_bayes DESC, w.bgm_votes DESC, q.craft_score DESC
                LIMIT ?
            """
            params.append(lim)
            rows = cc.execute(sql, params).fetchall()
            items = []
            for r in rows:
                txt = html.unescape(r["raw_excerpt"] or "").strip()
                # 取正文自然段落拼接至目标长度，避免硬切半句
                out_p, acc = [], 0
                for p in [x.strip() for x in txt.split("\n") if x.strip()]:
                    out_p.append(p)
                    acc += len(p)
                    if acc >= ex_len:
                        break
                items.append({
                    "title": r["primary_title"],
                    "author": r["bgm_author"] or "未知",
                    "category": r["category_name"],
                    "archetype": f"#{r['archetype_id']} {r['archetype_name']}",
                    "bgm_score": r["bgm_score"],
                    "bgm_votes": r["bgm_votes"],
                    "elite_subtype": r["elite_subtype"],
                    "opening_hook": r["opening_hook"],
                    "style_fingerprint": {
                        "pov": r["pov"],
                        "dialogue_pct": round(r["dialogue_ratio"] * 100, 1),
                        "sent_mean": round(r["sent_mean"], 1),
                        "sent_cv": round(r["sent_cv"], 3),
                        "excl_per_k": round(r["excl_per_k"], 2),
                        "mattr": round(r["mattr_500"], 3),
                        "state_I_pct": round(r["state_I"] * 100, 1),
                        "state_S_pct": round(r["state_S"] * 100, 1),
                    },
                    "excerpt": "\n".join(out_p)[:ex_len + 120],
                })
            lite_no_text = (not has_samples) and all(not it["excerpt"] for it in items)
            result = {
                "count": len(items),
                "filters": {"query": query, "category": cid, "archetype_id": archetype_id, "subset": subset},
                "lite_mode_no_raw_text": lite_no_text,
                "excerpts": items,
            }
            if lite_no_text:
                result["note"] = (
                    "当前挂载的是零版权脱敏精简统计库（不含任何受版权保护原文）；已返回匹配作品的匿名代称与完整语言学风格指纹供参考。"
                    "如需检索原文片段，请通过 --data-root 或 LIGHTNOVEL_DATA_ROOT 指向自有本地合规语料库。"
                )
            return result
        finally:
            cc.close()

    # =====================================================================
    # 工具 7：名作/草稿文风指纹雷达对拍器
    # =====================================================================
    def compare_style_fingerprint(
        self,
        work_title_a: str,
        work_title_b: Optional[str] = None,
        draft_text: Optional[str] = None,
    ) -> dict:
        wa = self.resolve_work(work_title_a)
        if not wa:
            return {"error": f"未在 3,777 部文库中找到作品：{work_title_a}"}

        def _pack_work(w: dict) -> dict:
            return {
                "label": f"{w['primary_title']} (BGM {w['bgm_score']} / #{w['archetype_id']} {w['archetype_name']})",
                "dialogue_pct": round(w["dialogue_ratio"] * 100, 1),
                "pov_first_pct": round(w["pov_first_ratio"] * 100, 1),
                "sent_mean": round(w["sent_mean"], 1),
                "sent_cv": round(w["sent_cv"], 3),
                "long_para_pct": round(w["para_long_share"] * 100, 1),
                "short_para_pct": round(w["para_short_share"] * 100, 1),
                "excl_per_k": round(w["excl_per_k"], 2),
                "ellipsis_per_k": round(w["ellipsis_per_k"], 2),
                "mattr": round(w["mattr_500"], 3),
                "zlib_6k_pct": round(w["zlib_ratio"] * 100, 2),
                "simile_per_k": round(w["simile_per_k"], 2),
                "rhet_q_per_k": round(w["rhet_q_per_k"], 2),
                "v_n_ratio": round(w["v_n_ratio"], 3),
                "state_D_pct": round(w["state_D"] * 100, 1),
                "state_A_pct": round(w["state_A"] * 100, 1),
                "state_I_pct": round(w["state_I"] * 100, 1),
                "state_S_pct": round(w["state_S"] * 100, 1),
                "state_E_pct": round(w["state_E"] * 100, 1),
                "opening_hook": w["opening_hook"],
            }

        pa = _pack_work(wa)
        if draft_text and len(draft_text.strip()) >= 150:
            df = self.extract_draft_features(draft_text)
            inf = self.infer_archetype(df)[0]
            pb = {
                "label": f"你的草稿 ({df['n_chars']}字 / 最接近 #{inf['archetype_id']} {inf['name']})",
                "dialogue_pct": round(df["dialogue_ratio"] * 100, 1),
                "pov_first_pct": round(df["pov_first_ratio"] * 100, 1),
                "sent_mean": round(df["sent_mean"], 1),
                "sent_cv": round(df["sent_cv"], 3),
                "long_para_pct": round(df["para_long_share"] * 100, 1),
                "short_para_pct": round(df["para_short_share"] * 100, 1),
                "excl_per_k": round(df["excl_per_k"], 2),
                "ellipsis_per_k": round(df["ellipsis_per_k"], 2),
                "mattr": round(df["mattr_500"], 3),
                "zlib_6k_pct": round(df["zlib_ratio"] * 100, 2),
                "simile_per_k": round(df["simile_per_k"], 2),
                "rhet_q_per_k": round(df["rhet_q_per_k"], 2),
                "v_n_ratio": round(df["v_n_ratio"], 3),
                "state_D_pct": round(df["state_D"] * 100, 1),
                "state_A_pct": round(df["state_A"] * 100, 1),
                "state_I_pct": round(df["state_I"] * 100, 1),
                "state_S_pct": round(df["state_S"] * 100, 1),
                "state_E_pct": round(df["state_E"] * 100, 1),
                "opening_hook": df["opening_hook"],
            }
        elif work_title_b:
            wb = self.resolve_work(work_title_b)
            if not wb:
                return {"error": f"未在 3,777 部文库中找到对比作品：{work_title_b}"}
            pb = _pack_work(wb)
        else:
            # 默认与该作品所属原型的精华中位数对拍
            eb = self.arch_elite_bands[int(wa["archetype_id"])]
            pb = {
                "label": f"同原型精华中位 (#{wa['archetype_id']} {wa['archetype_name']})",
                "dialogue_pct": eb["dialogue_ratio"][1],
                "pov_first_pct": eb["pov_first_ratio"][1],
                "sent_mean": eb["sent_mean"][1],
                "sent_cv": eb["sent_cv"][1],
                "long_para_pct": eb["para_long_share"][1],
                "short_para_pct": eb["para_short_share"][1],
                "excl_per_k": eb["excl_per_k"][1],
                "ellipsis_per_k": eb["ellipsis_per_k"][1],
                "mattr": eb["mattr_500"][1],
                "zlib_6k_pct": eb["zlib_ratio"][1],
                "simile_per_k": eb["simile_per_k"][1],
                "rhet_q_per_k": eb["rhet_q_per_k"][1],
                "v_n_ratio": eb["v_n_ratio"][1],
                "state_D_pct": eb["state_D"][1],
                "state_A_pct": eb["state_A"][1],
                "state_I_pct": eb["state_I"][1],
                "state_S_pct": eb["state_S"][1],
                "state_E_pct": eb["state_E"][1],
                "opening_hook": "-",
            }

        diffs = []
        cmp_keys = [
            ("dialogue_pct", "对话占比(%)"), ("pov_first_pct", "第一人称(%)"),
            ("sent_mean", "平均句长(字)"), ("sent_cv", "句长起伏CV"),
            ("long_para_pct", "长段占比(%)"), ("excl_per_k", "感叹号(/千字)"),
            ("ellipsis_per_k", "省略号(/千字)"), ("mattr", "MATTR词汇丰富度"),
            ("zlib_6k_pct", "等效6k信息熵(%)"), ("simile_per_k", "比喻密度(/千字)"),
            ("state_I_pct", "心理内省段(%)"), ("state_S_pct", "景物氛围段(%)"),
        ]
        for k, lbl in cmp_keys:
            va, vb = float(pa[k]), float(pb[k])
            diffs.append({"metric": lbl, "a": va, "b": vb, "delta_b_minus_a": round(vb - va, 3)})

        return {"target_a": pa, "target_b": pb, "comparison_table": diffs}

    # =====================================================================
    # 工具 8：场景级话语 5 态节拍编排器
    # =====================================================================
    def suggest_discourse_rhythm(
        self,
        scene_type: str = "daily_banter",
        archetype_id: Optional[int] = None,
        category: Optional[str] = None,
    ) -> dict:
        key = (scene_type or "daily_banter").strip().lower()
        tpl = SCENE_RHYTHM_TEMPLATES.get(key)
        if not tpl:
            return {
                "error": f"不支持的 scene_type: {scene_type}",
                "available_scene_types": {k: v["name"] for k, v in SCENE_RHYTHM_TEMPLATES.items()},
            }
        cid = self._resolve_category_id(category)
        mk_scope = cid if (cid and (cid, "elite") in self.markov_mats) else "global"
        mat_e = self.markov_mats[(mk_scope, "elite")]
        mat_r = self.markov_mats[(mk_scope, "rest")]
        arch_note = None
        if archetype_id is not None and archetype_id in self.archetypes:
            eb = self.arch_elite_bands[archetype_id]
            arch_note = {
                "archetype": f"#{archetype_id} {self.archetypes[archetype_id]['name']}",
                "archetype_5_states_median_pct": {
                    "D": eb["state_D"][1], "A": eb["state_A"][1], "I": eb["state_I"][1],
                    "S": eb["state_S"][1], "E": eb["state_E"][1],
                },
            }

        return {
            "scene_type": key,
            "scene_name": tpl["name"],
            "recommended_paragraph_sequences": tpl["recommended_sequences"],
            "avoid_patterns": tpl["avoid_patterns"],
            "scene_target_5_state_mix": tpl["target_mix"],
            "archetype_calibration": arch_note,
            "corpus_markov_evidence": {
                "scope": mk_scope,
                "elite_key_transitions": {
                    "D→D(连环对白)": f"{mat_e[0][0]*100:.1f}%",
                    "D→A(动作打断对白)": f"{mat_e[0][1]*100:.1f}%",
                    "A→I(动作触发心理)": f"{mat_e[1][2]*100:.1f}% (去精 {mat_r[1][2]*100:.1f}%)",
                    "I→I(心理连贯深化)": f"{mat_e[2][2]*100:.1f}% (去精 {mat_r[2][2]*100:.1f}%)",
                    "S→I(借景抒情)": f"{mat_e[3][2]*100:.1f}% (去精 {mat_r[3][2]*100:.1f}%)",
                    "E→I(设定内化体悟)": f"{mat_e[4][2]*100:.1f}% (去精 {mat_r[4][2]*100:.1f}%)",
                },
            },
        }

    # =====================================================================
    # 工具 9：查询 6 大词性分槽词库 & 3 类句法强搭配
    # =====================================================================
    def query_pos_lexicon(
        self,
        slot: str = "dc",
        scope: str = "within_genre_meta",
        direction: str = "both",
        limit: int = 20,
    ) -> dict:
        lim = max(1, min(int(limit), 40))
        is_col = slot in ("vn", "adv", "an")
        tbl = "collocation_contrast" if is_col else "pos_lexicon_contrast"
        slot_col = "col_type" if is_col else "slot"
        w_col = "phrase" if is_col else "word"

        resolved_scope = scope
        if scope not in ("within_genre_meta", "global", "bgm_77_vs_62"):
            resolved_scope = self._resolve_category_id(scope) or "within_genre_meta"

        sc = self._connect_ro(self.semantic_db_path)
        try:
            res = {"slot": slot, "scope": resolved_scope, "type": "collocation" if is_col else "pos_slot"}
            for dr in (("elite", "rest") if direction == "both" else (direction,)):
                rows = sc.execute(
                    f"SELECT {w_col}, z_score, rate_a_10k, rate_b_10k, df_a, df_b FROM {tbl} "
                    f"WHERE scope=? AND {slot_col}=? AND direction=? ORDER BY rank LIMIT ?",
                    (resolved_scope, slot, dr, lim),
                ).fetchall()
                res[dr] = [
                    {
                        "term": r[0], "z": r[1],
                        "elite_per_10k": r[2], "rest_per_10k": r[3],
                        "cats_or_df_a": r[4], "df_b": r[5],
                    }
                    for r in rows
                ]
            return res
        finally:
            sc.close()
