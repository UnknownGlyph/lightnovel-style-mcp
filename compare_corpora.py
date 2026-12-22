# -*- coding: utf-8 -*-
"""
「精华 (elite) vs 去精华 (rest) vs 整体 (all)」三套语料对比与词义 Log-Odds 分析脚本。
特性：
- 全局 & 分 12 赛道三套量化文体对比（附 Cohen's d 效应量与 Welch t 检验 p 值）
- S / A / B / C 四档单调趋势校验
- 6 大写作语义槽位（光影/声响/嗅味触/微表情动作/抽象情绪/流水账水词）三套密度对比
- Monroe et al. (2008) 信息先验 Log-Odds Ratio (Z-score) 跨作品通用词汇对比
  * 通过单书词频截断 (capped TF) + 跨书最小文档频次 (min DF) 彻底剔除角色名/专有名词污染！
- 结果同步写入 metadata/catalog.db (comparison_metrics, lexicon_contrast 表)
  并导出 metadata/comparison_summary.json 与 metadata/comparison_report.md
"""

import collections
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

import numpy as np
from scipy import stats

from common import OUTPUT_ROOT_DEFAULT

# 6 大写作语义槽位细分词表（每千字密度对比）
SEMANTIC_SLOTS: Dict[str, List[str]] = {
    "视觉光影色彩": [
        "光晕", "微光", "残阳", "夕晖", "暮色", "曦光", "逆光", "剪影", "阴影", "暗影", "斑驳",
        "苍白", "绯红", "猩红", "绀青", "琉璃", "琥珀", "银白", "漆黑", "湛蓝", "澄澈", "朦胧",
        "氤氲", "眩目", "刺眼", "闪烁", "折射", "倒映", "泛黄", "褪色", "锈迹", "裂纹", "尘埃",
        "雾气", "薄雾", "水汽", "涟漪", "波纹", "霓虹", "轮廓", "辉光", "苍穹", "晚霞", "星屑",
    ],
    "听觉声响氛围": [
        "沙沙", "咔嚓", "喀哒", "叮当", "嗡鸣", "低鸣", "嘶嘶", "淅沥", "轰鸣", "回响", "回荡",
        "寂静", "静谧", "喧嚣", "嘈杂", "蝉鸣", "脚步声", "呼吸声", "心跳声", "滴答", "呜咽", "低语",
        "呢喃", "沙哑", "清脆", "低沉", "干涩", "沉闷", "刺耳", "悠扬", "骤停", "嘎吱", "窸窣",
    ],
    "嗅味触觉温度": [
        "铁锈", "硝烟", "血腥", "潮湿", "霉味", "清香", "幽香", "香气", "焦味", "苦涩", "甘甜",
        "酸涩", "辛辣", "醇厚", "松香", "青草", "泥土", "咸味", "茶香", "冰凉", "冰冷", "微凉",
        "炽热", "灼热", "滚烫", "温热", "暖意", "寒意", "刺骨", "黏腻", "粗糙", "光滑", "细腻",
        "柔软", "坚硬", "湿润", "干燥", "发麻", "僵硬", "麻木", "颤栗", "战栗", "冷汗", "体温",
    ],
    "微表情与肢体动作": [
        "眉梢", "眉头", "皱眉", "蹙眉", "挑眉", "眼角", "眼眸", "瞳孔", "睫毛", "垂眸", "抬眸",
        "抿唇", "咬唇", "嘴角", "唇瓣", "喉结", "吞咽", "耸肩", "侧首", "颔首", "攥紧", "握紧",
        "蜷缩", "颤抖", "痉挛", "僵住", "顿了顿", "停顿", "移开视线", "躲闪", "凝视", "注视",
        "摩挲", "轻叩", "敲击", "倚靠", "俯身", "踮脚", "发梢", "锁骨", "肩胛", "后颈", "耳根",
        "耳垂", "鼻尖", "下颌", "胸腔", "指尖", "掌心", "指腹", "脉搏",
    ],
    "抽象情绪直述(Tell)": [
        "开心", "高兴", "快乐", "愉快", "兴奋", "激动", "难过", "伤心", "悲伤", "痛苦", "生气",
        "愤怒", "气愤", "恼火", "害怕", "恐惧", "惊恐", "惊讶", "吃惊", "震惊", "震撼", "郁闷",
        "沮丧", "失望", "无聊", "烦躁", "紧张", "焦虑", "担心", "不安", "安心", "放心", "满足",
        "满意", "感动", "感激", "羞耻", "尴尬", "后悔", "遗憾", "委屈", "嫉妒", "羡慕", "讨厌",
        "厌恶", "绝望", "崩溃",
    ],
    "流水账与高频陈词": [
        "然后", "接着", "于是", "总之", "非常", "十分", "特别", "真的", "简直", "竟然", "居然",
        "顿时", "不禁", "不由得", "忍不住", "缓缓", "轻轻", "微微", "淡淡", "仿佛", "宛如",
        "似乎", "好像", "的样子", "的感觉", "开口说道", "一下子", "一瞬间", "紧接着", "随后",
        "立马", "立刻", "马上", "赶紧", "急忙", "连忙", "果然", "确实", "实在是", "太好了",
    ],
    "单调对话标签": [
        "说道", "说着", "问道", "回答道", "答道", "喊道", "叫道", "笑道", "叹道", "骂道", "冷笑道",
    ],
}

SLOT_RES = {
    name: re.compile("|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)))
    for name, words in SEMANTIC_SLOTS.items()
}

# Log-Odds 过滤：排除纯数字、英文碎词、常见译版异体虚词/噪声词、高频泛称
LO_STOP: Set[str] = set(
    "第一 第二 第三 第四 第五 第六 第七 第八 第九 第十 一卷 二卷 三卷 四卷 序章 终章 尾声 后记 "
    "章节 转自 台版 网译  录入 扫图 校对 插图 插画 译者 作者 出版社 文库 角川 东立 尖端 "
    "接着 接著 什么 什麼 这么 這麼 那么 那麼 怎么 怎麼 这样 這樣 那样 那樣 应该 應該 已经 已經 "
    "没有 沒有 还是 還是 虽然 雖然 但是 不过 不過 因为 因為 所以 如果 可是 只是 不是 就是 也是 "
    "一个 两个 三个 几个 那个 这个 哪个 自己 大家 我们 你们 他们 她们 它们 东西 事情 时候 地方 "
    "的话 来说 而言 之中 之后 之前 以上 以下 以外 以内 之间 之上 之下 方面 左右 上下 前后 里面 "
    "小姐 先生 大人 同学 老师 少年 少女 孩子 男人 女人 人类 人们 大家 家伙 别人 对方 两人 三人 "
    "知道 明白 了解 觉得 认为 以为 发现 看到 看见 听见 听到 想到 想起 记得 忘记 相信 希望 想要 "
    "开始 结束 继续 出现 发生 变成 成为 进行 感到 感觉 好像 似乎 仿佛 果然 确实 大概 也许 可能 "
    "突然 立刻 马上 终于 已经 依然 仍然 一直 总是 经常 从来 完全 几乎 稍微 一点 一下 一起 一边 "
    "一边 说道 回答 问道 询问 告诉 解释 说话 开口 声音 表情 眼神 脸色 样子 模样 气氛 情况 状态"
    .split()
)
# 排除含常见繁体异体字的单向译版偏差词
VARIANT_CHAR_FILTER = set("著裡麼為們說個會來對與這開關時後發學機國見動問無還進種實經頭長當體點從讓給師戰龍劍魔館園戀愛轉異臺妳佢姊")
PURE_HAN_RE = re.compile(r"^[\u4e00-\u9fff]{2,4}$")
VOL_TOKEN_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百千零〇两]+(?:卷|章|话|部|册|集|回|幕|节)?|"
    r"[一二三四五六七八九十]+(?:卷|章|话|册|集)|"
    r"上卷|中卷|下卷|前篇|后篇|外传|番外|短篇|短篇集|特典|完结|全一卷|文库|系列|物语)$"
)
# 单书专名/系列高频碎片黑名单（仅过滤已知著名角色/地名分词碎片）
PROPER_FRAG_STOP: Set[str] = set(
    "阿良 良木 战场原 忍野 羽川 晴明 安倍 桐人 亚丝娜 茵蒂克丝 当麻 美琴 昴 蕾姆 爱蜜莉雅 "
    "莉姆露 利姆露 萌王 达也 深雪 士道 狂三 夏娜 悠二 凉宫 春日 阿虚 折木 奉太郎 惠 伦也 "
    "比企谷 雪之下 由比滨 绫小路 堀北 路哥 贝尔 赫斯缇雅 赫萝 罗伦斯 奇诺 梅茵 鲁迪 洛琪希 "
    "猫猫 壬氏 秀丽 琳迪 咲太 麻衣 朋也 渚 冈部 椎名 和真 阿库娅 惠惠 达克妮丝 尚文 菲洛 "
    "安兹 雅儿贝德 司波 御坂 一方通行 临也 静雄 塞尔提 辛 蕾娜 宗介 泰莎 嘉依卡 格伦 希丝缇娜"
    .split()
)
# 两岸同义译词归一化（消除台版实体 vs 大陆网译的渠道词汇偏差！）
TW_TO_CN_MAP: Dict[str, str] = {
    "彷佛": "仿佛", "想像": "想象", "反覆": "反复", "网路": "网络", "国中": "初中", "国中生": "初中生", "国小": "小学",
    "公车": "公交车", "公尺": "米", "公分": "厘米", "公里": "千米", "计程车": "出租车",
    "脚踏车": "自行车", "机车": "摩托车", "软体": "软件", "硬体": "硬件", "萤幕": "屏幕",
    "资讯": "信息", "讯息": "消息", "简讯": "短信", "影片": "视频", "学姊": "学姐",
    "姊姊": "姐姐", "姊妹": "姐妹", "早安": "早上好", "超商": "便利店", "便利商店": "便利店",
    "身分": "身份", "外型": "外形", "机率": "概率", "品质": "质量", "水准": "水平",
    "数位": "数字", "雷射": "激光", "飞弹": "导弹", "伺服器": "服务器", "帐号": "账号",
    "课金": "氪金", "营运": "运营", "视窗": "窗口", "登入": "登录", "滑鼠": "鼠标",
    "记忆体": "内存", "计画": "计划", "纪录": "记录", "连络": "联系", "联络": "联系",
    "回覆": "回复", "启程": "出发", "脸书": "社交", "部落格": "博客", "数秒": "几秒",
    "垃圾桶": "垃圾桶", "塑胶": "塑料", "速食": "快餐", "便当": "盒饭", "马铃薯": "土豆",
    "番茄": "西红柿", "起司": "芝士", "奶油": "黄油", "优格": "酸奶", "布丁": "布丁",
    "吐司": "面包", "欧巴桑": "大妈", "欧吉桑": "大叔", "国度": "国家", "里面": "里面",
    "当中": "之中", "里头": "里面", "旁边": "一旁", "刚才": "刚刚", "原本": "本来",
    "没法": "没办法", "没辄": "没办法", "的确": "确实", "这么说": "这么说", "这样的话": "这样",
    "哪儿": "哪里", "这儿": "这里", "那儿": "那里", "啥": "什么", "咱": "我",
    "公尺外": "米外", "几公尺": "几米", "数十": "几十", "百公尺": "百米",
    "电车": "电车", "捷运": "地铁", "地下铁": "地铁", "月台": "站台", "行道树": "行道树",
    "人行道": "人行道", "警官": "警察", "刑警": "刑警", "礼拜": "星期", "礼拜天": "星期天",
    "周日": "星期天", "星期日": "星期天", "早上": "早晨", "夜晚": "晚上", "午后": "下午",
    "学园": "学院", "高校": "高中", "高中生": "高中生", "国高中": "中学",
    "台币": "钱", "日圆": "日元", "圆": "元", "零用钱": "零花钱",
    "一如往常": "和平常一样", "一如既往": "和平常一样", "莫名其妙": "莫名其妙",
    "话锋": "话锋", "不禁": "忍不住", "不由得": "忍不住", "似乎": "好像",
    "好像": "好像", "看起来": "看上去", "总觉得": "总觉得", "觉得": "觉得",
    "立刻": "马上", "随即": "马上", "顿时": "立刻", "赶紧": "连忙", "急忙": "连忙",
    "其实": "实际上", "不过": "但是", "可是": "但是", "然而": "但是", "虽然": "尽管",
    "的话": "的话", "之际": "之际", "透过": "通过", "藉由": "通过", "并且": "而且",
    "或是": "或者", "抑或": "或者", "甚至": "甚至", "尤其": "尤其", "特别": "特别",
    "十分": "非常", "相当": "非常", "格外": "非常", "极其": "非常", "极为": "非常",
    "稍微": "有点", "略微": "有点", "些许": "一点", "一点点": "一点",
    "造型": "外形", "模样": "样子", "长相": "相貌", "柜台": "柜台", "沙发": "沙发",
    "冷气": "空调", "暖气": "暖气", "冰箱": "冰箱", "瓦斯": "燃气", "莲蓬头": "花洒",
    "卫生纸": "纸巾", "面纸": "纸巾", "原子笔": "圆珠笔", "自动铅笔": "铅笔",
    "书包": "书包", "制服": "校服", "运动服": "校服", "泳衣": "泳装", "内衣": "内衣",
    "洋装": "连衣裙", "牛仔裤": "牛仔裤", "帆布鞋": "运动鞋", "球鞋": "运动鞋",
    "发饰": "头饰", "发圈": "发绳", "绑成": "扎成", "浏海": "刘海", "马尾": "马尾",
    "呆毛": "呆毛", "吐槽": "吐槽", "吐嘈": "吐槽", "搞笑": "搞笑", "笨蛋": "笨蛋",
    "混帐": "混账", "混蛋": "混蛋", "可恶": "可恶", "糟糕": "糟糕", "拜托": "拜托",
    "抱歉": "对不起", "不好意思": "对不起", "谢谢": "感谢", "多谢": "感谢",
    "没事": "没关系", "不要紧": "没关系", "没问题": "没关系",
    "大喊": "大叫", "喊道": "说道", "问道": "说道", "答道": "说道", "笑道": "说道",
    "轻声": "小声", "低声": "小声",
}
# 专门保留用于展示原始风格差别的词不合并（例如 眼眸 vs 眼睛、有如 vs 好像、之际、化为、述说、堪称、微笑、凝视）
for _keep in ("不禁", "不由得", "似乎", "随即", "顿时", "然而", "并且", "抑或", "相当", "格外", "极其", "极为", "略微", "些许", "轻声", "低声", "之际"):
    TW_TO_CN_MAP.pop(_keep, None)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    if pooled < 1e-9:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def log_odds_z(
    c_a: Dict[str, float],
    c_b: Dict[str, float],
    c_bg: Dict[str, float],
    min_df_a: int,
    min_df_b: int,
    df_a: Dict[str, int],
    df_b: Dict[str, int],
    prior_scale: float = 0.02,
) -> Tuple[List[Tuple[str, float, float, float, int, int]], List[Tuple[str, float, float, float, int, int]]]:
    """
    Monroe et al. (2008) 信息先验 Log-Odds Ratio with Dirichlet prior.
    返回 (a_preferred_top, b_preferred_top)，每项: (word, z_score, rate_a_per_10k, rate_b_per_10k, dfa, dfb)
    """
    na = sum(c_a.values())
    nb = sum(c_b.values())
    nbg = sum(c_bg.values())
    if na < 100 or nb < 100 or nbg < 100:
        return [], []
    # 将背景先验缩放到温和强度
    alpha_scale = max(1.0, (na + nb) * prior_scale) / nbg
    alpha0 = sum(v * alpha_scale for v in c_bg.values())

    vocab = set(c_a.keys()) | set(c_b.keys())
    pos = []
    neg = []
    for w in vocab:
        if w in LO_STOP or w in PROPER_FRAG_STOP or not PURE_HAN_RE.match(w):
            continue
        if VOL_TOKEN_RE.match(w):
            continue
        if any(ch in VARIANT_CHAR_FILTER for ch in w):
            continue
        da = df_a.get(w, 0)
        db = df_b.get(w, 0)
        if da < min_df_a and db < min_df_b:
            continue
        ya = c_a.get(w, 0.0)
        yb = c_b.get(w, 0.0)
        aw = max(0.05, c_bg.get(w, 0.0) * alpha_scale)
        num_a = ya + aw
        den_a = max(1e-6, na + alpha0 - num_a)
        num_b = yb + aw
        den_b = max(1e-6, nb + alpha0 - num_b)
        delta = math.log(num_a / den_a) - math.log(num_b / den_b)
        var = (1.0 / num_a) + (1.0 / num_b)
        z = delta / math.sqrt(var)
        ra = ya * 10000.0 / na
        rb = yb * 10000.0 / nb
        if z > 0 and da >= min_df_a:
            pos.append((w, round(z, 3), round(ra, 3), round(rb, 3), da, db))
        elif z < 0 and db >= min_df_b:
            neg.append((w, round(z, 3), round(ra, 3), round(rb, 3), da, db))

    pos.sort(key=lambda x: x[1], reverse=True)
    neg.sort(key=lambda x: x[1])
    return pos, neg


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    catalog_db = os.path.join(meta_dir, "catalog.db")
    samples_db = os.path.join(meta_dir, "samples.db")
    jieba_cache = os.path.join(meta_dir, "jieba_docs_cache.pkl")

    t0 = time.time()
    print("[1/4] 读取索引库、质量表、采样正文与 jieba 分词缓存...")
    cconn = sqlite3.connect(catalog_db)
    cconn.row_factory = sqlite3.Row
    rows = cconn.execute(
        """
        SELECT w.work_id, w.primary_title, w.category_id, w.category_name, w.category_folder,
               w.source_group, w.txt_count, w.est_total_chars, w.pov, w.pov_first_ratio,
               w.dialogue_ratio, w.avg_sentence_len, w.short_para_ratio,
               w.excl_per_k, w.quest_per_k, w.ellipsis_per_k, w.dash_per_k, w.confidence,
               q.quality_tier, q.is_elite, q.quality_score, q.fame_score, q.craft_score,
               q.edition_score, q.integrity_score, q.est_volumes,
               q.official_edition, q.has_proofread, q.web_fan_tl, q.is_mtl,
               q.mattr_500, q.idiom_per_k, q.sent_len_cv, q.short_sent_share, q.long_sent_share,
               q.sensory_per_k, q.abstract_emo_per_k, q.show_tell_ratio, q.bloat_per_k,
               q.said_per_k, q.para_start_rep, q.dlg_narr_switch, q.max_consec_dlg,
               q.script_line_ratio, q.tr_ese_per_k, q.punct_spam_per_k,
               w.bgm_id, w.bgm_score, w.bgm_bayes, w.bgm_votes, w.bgm_rank,
               w.bgm_fav_total, w.bgm_drop_rate, w.bgm_author, w.bgm_imprint
        FROM works w
        JOIN work_quality q ON w.work_id = q.work_id
        ORDER BY w.work_id
        """
    ).fetchall()
    n = len(rows)

    sconn = sqlite3.connect(samples_db)
    sample_map = dict(sconn.execute("SELECT work_id, sample_text FROM works_raw").fetchall())
    sconn.close()

    with open(jieba_cache, "rb") as f:
        jieba_docs = pickle.load(f)

    # 计算每部作品的 7 大语义槽位每千字密度
    print("[2/4] 计算 7 大写作语义槽位密度与三套统计学对比...")
    slot_vals: Dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in SEMANTIC_SLOTS}
    for i, r in enumerate(rows):
        txt = html.unescape(sample_map.get(r["work_id"], "") or "")
        k = max(len(txt) / 1000.0, 0.2)
        for sname, srx in SLOT_RES.items():
            slot_vals[sname][i] = len(srx.findall(txt)) / k

    elite_mask = np.array([r["is_elite"] == 1 for r in rows])
    rest_mask = ~elite_mask
    tier_arr = np.array([r["quality_tier"] for r in rows])
    cat_arr = np.array([r["category_id"] for r in rows])

    # 要对比的核心指标列表: (key, label, unit, higher_is_better_note)
    metric_specs = [
        ("quality_score", "综合质量分", "分", "↑"),
        ("craft_score", "计算文笔分(类内)", "分", "↑"),
        ("fame_score", "知名度/口碑分", "分", "↑"),
        ("edition_score", "版本精校分", "分", "↑"),
        ("est_volumes", "估算等效卷数", "卷", "↑"),
        ("est_total_chars", "估算平均字数", "万字", "scale=1e-4"),
        ("official_edition", "台版/实体书比例", "%", "scale=100"),
        ("has_proofread", "明确精校/校对比例", "%", "scale=100"),
        ("web_fan_tl", "野生网译/WEB比例", "%", "scale=100"),
        ("mattr_500", "MATTR词汇丰富度", "", "↑"),
        ("idiom_per_k", "四字熟语/成语密度", "/千字", "↑"),
        ("sent_len_cv", "句长节奏变异系数CV", "", "↑节奏起伏"),
        ("avg_sentence_len", "平均句长", "字", "风格"),
        ("short_sent_share", "短句(≤10字)占比", "%", "scale=100"),
        ("long_sent_share", "长句(≥38字)占比", "%", "scale=100"),
        ("dialogue_ratio", "对话字符占比", "%", "scale=100"),
        ("dlg_narr_switch", "对话-叙述交替率", "%", "scale=100"),
        ("short_para_ratio", "短段落(≤35字)占比", "%", "scale=100"),
        ("pov_first_ratio", "叙述第一人称代词比", "%", "scale=100"),
        ("sensory_per_k", "感官与微表情密度(Show)", "/千字", "↑"),
        ("abstract_emo_per_k", "抽象情绪直述(Tell)", "/千字", "↓"),
        ("show_tell_ratio", "具象描写比 Show/(Show+Tell)", "%", "scale=100"),
        ("bloat_per_k", "流水账/陈词水词密度", "/千字", "↓"),
        ("said_per_k", "单调对话标签(说道等)", "/千字", "↓"),
        ("para_start_rep", "非对话段首重复率", "%", "scale=100"),
        ("tr_ese_per_k", "机械日译腔密度", "/千字", "↓"),
        ("excl_per_k", "感叹号密度", "/千字", "风格"),
        ("quest_per_k", "问号密度", "/千字", "风格"),
        ("ellipsis_per_k", "省略号密度", "/千字", "风格"),
        ("dash_per_k", "破折号密度", "/千字", "风格"),
        ("punct_spam_per_k", "连续情绪标点刷屏", "/千字", "↓"),
        ("script_line_ratio", "疑似剧本拆包行占比", "%", "scale=100"),
    ]

    global_metrics = []
    for key, label, unit, hint in metric_specs:
        scale = 100.0 if hint == "scale=100" else (1e-4 if hint == "scale=1e-4" else 1.0)
        vals = np.array([float(r[key]) * scale for r in rows])
        ve, vr, va = vals[elite_mask], vals[rest_mask], vals
        me, mr, ma = float(np.mean(ve)), float(np.mean(vr)), float(np.mean(va))
        diff = me - mr
        rel_pct = (diff / mr * 100.0) if abs(mr) > 1e-6 else 0.0
        d = cohens_d(ve, vr)
        _, pval = stats.ttest_ind(ve, vr, equal_var=False)
        tier_means = {
            t: round(float(np.mean(vals[tier_arr == t])), 4) if np.any(tier_arr == t) else 0.0
            for t in ("S", "A", "B", "C")
        }
        global_metrics.append({
            "key": key, "label": label, "unit": unit,
            "elite_mean": round(me, 4), "rest_mean": round(mr, 4), "all_mean": round(ma, 4),
            "elite_median": round(float(np.median(ve)), 4),
            "rest_median": round(float(np.median(vr)), 4),
            "diff_elite_minus_rest": round(diff, 4),
            "rel_diff_pct": round(rel_pct, 2),
            "cohens_d": round(d, 4),
            "p_value": float(pval),
            "tiers": tier_means,
        })

    # 7 大语义槽位三套对比
    slot_comparison = []
    for sname, vals in slot_vals.items():
        ve, vr, va = vals[elite_mask], vals[rest_mask], vals
        me, mr, ma = float(np.mean(ve)), float(np.mean(vr)), float(np.mean(va))
        rel_pct = ((me - mr) / mr * 100.0) if abs(mr) > 1e-6 else 0.0
        d = cohens_d(ve, vr)
        _, pval = stats.ttest_ind(ve, vr, equal_var=False)
        slot_comparison.append({
            "slot": sname,
            "elite_mean": round(me, 3),
            "rest_mean": round(mr, 3),
            "all_mean": round(ma, 3),
            "diff": round(me - mr, 3),
            "rel_diff_pct": round(rel_pct, 2),
            "cohens_d": round(d, 4),
            "p_value": float(pval),
            "tiers": {t: round(float(np.mean(vals[tier_arr == t])), 3) for t in ("S", "A", "B", "C")},
        })

    # 12 大主分类各自的三套对比
    cats_meta = cconn.execute("SELECT category_id, folder, name, short_name FROM categories ORDER BY folder").fetchall()
    per_cat_comp = []
    cat_key_metrics = [
        "mattr_500", "idiom_per_k", "sent_len_cv", "avg_sentence_len", "dialogue_ratio",
        "sensory_per_k", "abstract_emo_per_k", "show_tell_ratio", "bloat_per_k",
        "said_per_k", "tr_ese_per_k", "para_start_rep", "official_edition", "craft_score",
    ]
    for cm in cats_meta:
        cid = cm["category_id"]
        cmask = (cat_arr == cid)
        em = cmask & elite_mask
        rm = cmask & rest_mask
        entry = {
            "category_id": cid,
            "folder": cm["folder"],
            "name": cm["name"],
            "short": cm["short_name"],
            "counts": {
                "all": int(np.sum(cmask)),
                "elite": int(np.sum(em)),
                "rest": int(np.sum(rm)),
                "S": int(np.sum(cmask & (tier_arr == "S"))),
                "A": int(np.sum(cmask & (tier_arr == "A"))),
                "B": int(np.sum(cmask & (tier_arr == "B"))),
                "C": int(np.sum(cmask & (tier_arr == "C"))),
            },
            "chars_yi": {
                "all": round(sum(rows[i]["est_total_chars"] for i in np.where(cmask)[0]) / 1e8, 3),
                "elite": round(sum(rows[i]["est_total_chars"] for i in np.where(em)[0]) / 1e8, 3),
                "rest": round(sum(rows[i]["est_total_chars"] for i in np.where(rm)[0]) / 1e8, 3),
            },
            "metrics": {},
        }
        for mk in cat_key_metrics:
            va = np.array([float(rows[i][mk]) for i in np.where(cmask)[0]])
            ve = np.array([float(rows[i][mk]) for i in np.where(em)[0]])
            vr = np.array([float(rows[i][mk]) for i in np.where(rm)[0]])
            entry["metrics"][mk] = {
                "elite": round(float(np.mean(ve)), 4) if len(ve) else 0.0,
                "rest": round(float(np.mean(vr)), 4) if len(vr) else 0.0,
                "all": round(float(np.mean(va)), 4) if len(va) else 0.0,
                "d": round(cohens_d(ve, vr), 3) if len(ve) >= 2 and len(vr) >= 2 else 0.0,
            }
        per_cat_comp.append(entry)

    # 3. 跨作品词义 Log-Odds Ratio（单书词频 cap=6，彻底防止单本名作角色名/专有名词污染！）
    print("[3/4] 计算全局与 12 赛道 Monroe Log-Odds Ratio 词义对比 (去专名/去异体字)...")
    t_lo = time.time()
    TF_CAP = 6.0
    g_ca: Dict[str, float] = collections.defaultdict(float)
    g_cb: Dict[str, float] = collections.defaultdict(float)
    g_bg: Dict[str, float] = collections.defaultdict(float)
    g_dfa: Dict[str, int] = collections.defaultdict(int)
    g_dfb: Dict[str, int] = collections.defaultdict(int)

    # 同步做 S vs C 极端对比、同为台版内部对照、以及【Bangumi高分神作(>=7.7,v>=30) vs 明确低分(<6.2,v>=15)】纯对照!
    sc_ca: Dict[str, float] = collections.defaultdict(float)
    sc_cb: Dict[str, float] = collections.defaultdict(float)
    sc_dfa: Dict[str, int] = collections.defaultdict(int)
    sc_dfb: Dict[str, int] = collections.defaultdict(int)

    hi_ca: Dict[str, float] = collections.defaultdict(float)
    hi_cb: Dict[str, float] = collections.defaultdict(float)
    hi_bg: Dict[str, float] = collections.defaultdict(float)
    hi_dfa: Dict[str, int] = collections.defaultdict(int)
    hi_dfb: Dict[str, int] = collections.defaultdict(int)

    tw_ca: Dict[str, float] = collections.defaultdict(float)
    tw_cb: Dict[str, float] = collections.defaultdict(float)
    tw_bg: Dict[str, float] = collections.defaultdict(float)
    tw_dfa: Dict[str, int] = collections.defaultdict(int)
    tw_dfb: Dict[str, int] = collections.defaultdict(int)

    cat_ca: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    cat_cb: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    cat_bg: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    cat_dfa: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    cat_dfb: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))

    for i, r in enumerate(rows):
        toks = jieba_docs[i].split()
        # 跳过头部书名+卷名加权拼接区（约前 45 个 token），确保 100% 纯正文词汇！
        body_toks = toks[45:] if len(toks) > 150 else toks
        # 应用两岸同义译词归一化
        norm_toks = [TW_TO_CN_MAP.get(w, w) for w in body_toks]
        wc = collections.Counter(norm_toks)
        cid = r["category_id"]
        is_e = (r["is_elite"] == 1)
        is_off = (r["official_edition"] == 1)
        tr = r["quality_tier"]
        for w, cnt in wc.items():
            if len(w) < 2 or len(w) > 4 or VOL_TOKEN_RE.match(w) or w in PROPER_FRAG_STOP:
                continue
            v = min(float(cnt), TF_CAP)
            g_bg[w] += v
            cat_bg[cid][w] += v
            if is_e:
                g_ca[w] += v
                g_dfa[w] += 1
                cat_ca[cid][w] += v
                cat_dfa[cid][w] += 1
            else:
                g_cb[w] += v
                g_dfb[w] += 1
                cat_cb[cid][w] += v
                cat_dfb[cid][w] += 1
            if is_off:
                tw_bg[w] += v
                if is_e:
                    tw_ca[w] += v
                    tw_dfa[w] += 1
                else:
                    tw_cb[w] += v
                    tw_dfb[w] += 1
            if tr == "S":
                sc_ca[w] += v
                sc_dfa[w] += 1
            elif tr == "C":
                sc_cb[w] += v
                sc_dfb[w] += 1
            if r["bgm_votes"] >= 30 and r["bgm_score"] >= 7.7 and r["is_mtl"] == 0 and r["script_line_ratio"] < 0.22:
                hi_ca[w] += v
                hi_bg[w] += v
                hi_dfa[w] += 1
            elif r["bgm_votes"] >= 15 and 0 < r["bgm_score"] < 6.2 and r["is_mtl"] == 0 and r["script_line_ratio"] < 0.22:
                hi_cb[w] += v
                hi_bg[w] += v
                hi_dfb[w] += 1

    # 全局精华 vs 去精华（要求在至少 25 部精华或 80 部去精华中出现，100% 通用写作词！）
    g_pos, g_neg = log_odds_z(g_ca, g_cb, g_bg, min_df_a=25, min_df_b=80, df_a=g_dfa, df_b=g_dfb)
    # 极端 S vs C（要求在至少 12 部 S 级或 50 部 C 级中出现）
    sc_pos, sc_neg = log_odds_z(sc_ca, sc_cb, g_bg, min_df_a=12, min_df_b=50, df_a=sc_dfa, df_b=sc_dfb)
    # 同为台版实体书内部对照（剥离网译渠道差异的纯文笔对照！）
    tw_pos, tw_neg = log_odds_z(tw_ca, tw_cb, tw_bg, min_df_a=20, min_df_b=60, df_a=tw_dfa, df_b=tw_dfb)
    # Bangumi 真实高分神作(>=7.7, v>=30) vs 真实差评作(<6.2, v>=15) 纯口碑对照！
    hi_pos, hi_neg = log_odds_z(hi_ca, hi_cb, hi_bg, min_df_a=14, min_df_b=20, df_a=hi_dfa, df_b=hi_dfb)

    per_cat_lex = {}
    for cm in cats_meta:
        cid = cm["category_id"]
        e_n = sum(1 for r in rows if r["category_id"] == cid and r["is_elite"] == 1)
        r_n = sum(1 for r in rows if r["category_id"] == cid and r["is_elite"] == 0)
        mda = max(4, int(e_n * 0.14))
        mdb = max(6, int(r_n * 0.08))
        cp, cn = log_odds_z(cat_ca[cid], cat_cb[cid], cat_bg[cid], mda, mdb, cat_dfa[cid], cat_dfb[cid])
        per_cat_lex[cid] = {
            "elite_top": cp[:25],
            "rest_top": cn[:25],
        }
    print(f"    Log-Odds 计算完成 ({time.time()-t_lo:.1f}s)")

    # 4. 写入 catalog.db 新表 (comparison_metrics, lexicon_contrast)
    print("[4/4] 写入 catalog.db 与 comparison_summary.json / comparison_report.md...")
    cconn.executescript(
        """
        DROP TABLE IF EXISTS comparison_metrics;
        CREATE TABLE comparison_metrics (
            scope TEXT NOT NULL,
            metric_key TEXT NOT NULL,
            metric_label TEXT NOT NULL,
            elite_mean REAL NOT NULL,
            rest_mean REAL NOT NULL,
            all_mean REAL NOT NULL,
            cohens_d REAL NOT NULL,
            p_value REAL,
            tier_s REAL,
            tier_a REAL,
            tier_b REAL,
            tier_c REAL,
            PRIMARY KEY (scope, metric_key)
        );

        DROP TABLE IF EXISTS lexicon_contrast;
        CREATE TABLE lexicon_contrast (
            scope TEXT NOT NULL,
            direction TEXT NOT NULL,
            rank INTEGER NOT NULL,
            word TEXT NOT NULL,
            z_score REAL NOT NULL,
            rate_a_10k REAL NOT NULL,
            rate_b_10k REAL NOT NULL,
            df_a INTEGER NOT NULL,
            df_b INTEGER NOT NULL,
            PRIMARY KEY (scope, direction, rank)
        );
        CREATE INDEX idx_lc_word ON lexicon_contrast(word);
        """
    )

    for gm in global_metrics:
        cconn.execute(
            "INSERT INTO comparison_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "global", gm["key"], gm["label"], gm["elite_mean"], gm["rest_mean"],
                gm["all_mean"], gm["cohens_d"], gm["p_value"],
                gm["tiers"]["S"], gm["tiers"]["A"], gm["tiers"]["B"], gm["tiers"]["C"],
            ),
        )
    for sc_item in slot_comparison:
        cconn.execute(
            "INSERT INTO comparison_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "semantic_slot", sc_item["slot"], sc_item["slot"],
                sc_item["elite_mean"], sc_item["rest_mean"], sc_item["all_mean"],
                sc_item["cohens_d"], sc_item["p_value"],
                sc_item["tiers"]["S"], sc_item["tiers"]["A"], sc_item["tiers"]["B"], sc_item["tiers"]["C"],
            ),
        )
    for pc in per_cat_comp:
        for mk, mv in pc["metrics"].items():
            cconn.execute(
                "INSERT INTO comparison_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (pc["category_id"], mk, mk, mv["elite"], mv["rest"], mv["all"], mv["d"], None, None, None, None, None),
            )

    def _ins_lex(scope: str, direction: str, items: list) -> None:
        cconn.executemany(
            "INSERT INTO lexicon_contrast VALUES (?,?,?,?,?,?,?,?,?)",
            [(scope, direction, rk, it[0], it[1], it[2], it[3], it[4], it[5]) for rk, it in enumerate(items, 1)],
        )

    _ins_lex("global_elite_vs_rest", "elite", g_pos[:120])
    _ins_lex("global_elite_vs_rest", "rest", g_neg[:120])
    _ins_lex("official_only_elite_vs_rest", "elite", tw_pos[:100])
    _ins_lex("official_only_elite_vs_rest", "rest", tw_neg[:100])
    _ins_lex("bgm_high77_vs_low62", "elite", hi_pos[:100])
    _ins_lex("bgm_high77_vs_low62", "rest", hi_neg[:100])
    _ins_lex("global_S_vs_C", "elite", sc_pos[:100])
    _ins_lex("global_S_vs_C", "rest", sc_neg[:100])
    for cid, dlex in per_cat_lex.items():
        _ins_lex(cid, "elite", dlex["elite_top"])
        _ins_lex(cid, "rest", dlex["rest_top"])

    cconn.commit()
    cconn.close()

    # 导出 JSON
    summary = {
        "counts": {
            "all": n,
            "elite": int(np.sum(elite_mask)),
            "rest": int(np.sum(rest_mask)),
            "S": int(np.sum(tier_arr == "S")),
            "A": int(np.sum(tier_arr == "A")),
            "B": int(np.sum(tier_arr == "B")),
            "C": int(np.sum(tier_arr == "C")),
        },
        "chars_yi": {
            "all": round(sum(r["est_total_chars"] for r in rows) / 1e8, 3),
            "elite": round(sum(r["est_total_chars"] for r in rows if r["is_elite"] == 1) / 1e8, 3),
            "rest": round(sum(r["est_total_chars"] for r in rows if r["is_elite"] == 0) / 1e8, 3),
        },
        "global_metrics": global_metrics,
        "semantic_slots": slot_comparison,
        "per_category": per_cat_comp,
        "global_log_odds": {
            "elite_top50": g_pos[:50],
            "rest_top50": g_neg[:50],
        },
        "official_only_log_odds": {
            "elite_top40": tw_pos[:40],
            "rest_top40": tw_neg[:40],
        },
        "bgm_high77_vs_low62_log_odds": {
            "high77_top40": hi_pos[:40],
            "low62_top40": hi_neg[:40],
        },
        "extreme_S_vs_C_log_odds": {
            "S_top40": sc_pos[:40],
            "C_top40": sc_neg[:40],
        },
        "per_category_log_odds": per_cat_lex,
    }
    with open(os.path.join(meta_dir, "comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 导出本地完整 Markdown 报告
    lines = [
        "# 轻小说「精华 vs 去精华 vs 整体」三套语料对比与词义分析报告",
        "",
        f"- **整体集 (`all`)**：**{summary['counts']['all']:,} 部**（{summary['chars_yi']['all']:.2f} 亿字，100.0%）",
        f"- **精华集 (`elite` = S+A)**：**{summary['counts']['elite']:,} 部**（{summary['counts']['elite']*100/n:.1f}%，**{summary['chars_yi']['elite']:.2f} 亿字**，占全库字数 **{summary['chars_yi']['elite']*100/summary['chars_yi']['all']:.1f}%**；其中 S 殿堂 `{summary['counts']['S']}` 部、A 精选 `{summary['counts']['A']}` 部）",
        f"- **去精华集 (`rest` = B+C)**：**{summary['counts']['rest']:,} 部**（{summary['counts']['rest']*100/n:.1f}%，{summary['chars_yi']['rest']:.2f} 亿字，占全库字数 {summary['chars_yi']['rest']*100/summary['chars_yi']['all']:.1f}%；其中 B 普通 `{summary['counts']['B']}` 部、C 粗糙/边缘 `{summary['counts']['C']}` 部）",
        "",
        "## 一、全局三套量化文体指标对比 & 四档单调趋势",
        "",
        "| 指标 | 精华 (`elite`) | 去精华 (`rest`) | 整体 (`all`) | 相对差异 Δ% | Cohen's d | S 殿堂 | A 精选 | B 普通 | C 粗糙 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gm in global_metrics:
        fmt = "{:.4f}" if gm["key"] in ("mattr_500", "sent_len_cv") else "{:.2f}"
        u = gm["unit"] if gm["unit"] in ("%", "分", "卷", "字") else ""
        t = gm["tiers"]
        lines.append(
            f"| {gm['label']} | {fmt.format(gm['elite_mean'])}{u} | {fmt.format(gm['rest_mean'])}{u} | "
            f"{fmt.format(gm['all_mean'])}{u} | {gm['rel_diff_pct']:+.1f}% | {gm['cohens_d']:+.3f} | "
            f"{fmt.format(t['S'])} | {fmt.format(t['A'])} | {fmt.format(t['B'])} | {fmt.format(t['C'])} |"
        )

    lines += [
        "",
        "## 二、7 大写作语义槽位密度对比（每千字）",
        "",
        "| 语义槽位 | 精华 | 去精华 | 整体 | 差异 Δ% | Cohen's d | S | A | B | C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc_item in slot_comparison:
        t = sc_item["tiers"]
        lines.append(
            f"| {sc_item['slot']} | {sc_item['elite_mean']:.2f} | {sc_item['rest_mean']:.2f} | "
            f"{sc_item['all_mean']:.2f} | {sc_item['rel_diff_pct']:+.1f}% | {sc_item['cohens_d']:+.3f} | "
            f"{t['S']:.2f} | {t['A']:.2f} | {t['B']:.2f} | {t['C']:.2f} |"
        )

    lines += [
        "",
        "## 三、12 大主分类「精华 vs 去精华 vs 整体」核心文笔对照",
        "",
        "| 主分类 | 精华/去精华/整体(部) | 精华字数占比 | MATTR (精/去/全) | 成语/k (精/去/全) | 感官/k (精/去/全) | 水词/k (精/去/全) | 句长CV (精/去/全) | 台版% (精/去/全) |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for pc in per_cat_comp:
        c = pc["counts"]
        m = pc["metrics"]
        c_share = pc["chars_yi"]["elite"] * 100.0 / max(pc["chars_yi"]["all"], 1e-6)
        lines.append(
            f"| {pc['short']} | {c['elite']}/{c['rest']}/{c['all']} | {c_share:.1f}% | "
            f"{m['mattr_500']['elite']:.3f}/{m['mattr_500']['rest']:.3f}/{m['mattr_500']['all']:.3f} | "
            f"{m['idiom_per_k']['elite']:.1f}/{m['idiom_per_k']['rest']:.1f}/{m['idiom_per_k']['all']:.1f} | "
            f"{m['sensory_per_k']['elite']:.1f}/{m['sensory_per_k']['rest']:.1f}/{m['sensory_per_k']['all']:.1f} | "
            f"{m['bloat_per_k']['elite']:.1f}/{m['bloat_per_k']['rest']:.1f}/{m['bloat_per_k']['all']:.1f} | "
            f"{m['sent_len_cv']['elite']:.2f}/{m['sent_len_cv']['rest']:.2f}/{m['sent_len_cv']['all']:.2f} | "
            f"{m['official_edition']['elite']*100:.0f}%/{m['official_edition']['rest']*100:.0f}%/{m['official_edition']['all']*100:.0f}% |"
        )

    lines += [
        "",
        "## 四、全局词义 Log-Odds Ratio 对比（已去专名/去繁体异体偏差）",
        "",
        "### 精华 (`elite`) 显著偏爱的跨作品高质词 Top 45",
        "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in g_pos[:45]),
        "",
        "### 去精华 (`rest`) 显著过度出现的平庸/泛滥词 Top 45",
        "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in g_neg[:45]),
        "",
        "### 同为台版/实体出版内部对照（剥离网译渠道差异的纯文笔词汇 Top 35）",
        "- **台版精华偏爱**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in tw_pos[:35]),
        "- **台版去精华偏爱**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in tw_neg[:35]),
        "",
        "### Bangumi 纯口碑极端对照：神作 (`score≥7.7, v≥30`) vs 明确低分 (`score<6.2, v≥15`) Top 35",
        "- **BGM ≥ 7.7 神作偏爱**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in hi_pos[:35]),
        "- **BGM < 6.2 低分作滥用**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in hi_neg[:35]),
        "",
        "### 极端对照：`S 殿堂` vs `C 粗糙边缘` Top 35",
        "- **S 殿堂显著偏爱**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in sc_pos[:35]),
        "- **C 粗糙显著偏爱**：" + "、".join(f"`{x[0]}`({x[1]:+.1f})" for x in sc_neg[:35]),
        "",
        "## 五、分 12 赛道词义对比（精华偏爱 vs 去精华偏爱 Top 12）",
        "",
    ]
    for cm in cats_meta:
        cid = cm["category_id"]
        dl = per_cat_lex[cid]
        lines.append(f"### {cm['folder']}")
        lines.append("- **精华偏爱**：" + ("、".join(f"`{x[0]}`({x[1]:+.1f})" for x in dl["elite_top"][:12]) or "（样本偏少）"))
        lines.append("- **去精华偏爱**：" + ("、".join(f"`{x[0]}`({x[1]:+.1f})" for x in dl["rest_top"][:12]) or "（样本偏少）"))
        lines.append("")

    rep_path = os.path.join(meta_dir, "comparison_report.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 控制台核心输出
    print(f"\n报告已写入: {rep_path} ({len(lines)} 行)")
    print("Top 20 精华偏爱词:", [x[0] for x in g_pos[:20]])
    print("Top 20 去精华偏爱词:", [x[0] for x in g_neg[:20]])
    print("Top 20 台版内-精华偏爱:", [x[0] for x in tw_pos[:20]])
    print("Top 20 台版内-去精华偏爱:", [x[0] for x in tw_neg[:20]])
    print("Top 20 BGM>=7.7神作偏爱:", [x[0] for x in hi_pos[:20]])
    print("Top 20 BGM<6.2低分滥用:", [x[0] for x in hi_neg[:20]])
    print("Top 20 S殿堂偏爱词:", [x[0] for x in sc_pos[:20]])
    print("Top 20 C粗糙偏爱词:", [x[0] for x in sc_neg[:20]])
    print(f"总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
