# -*- coding: utf-8 -*-
"""
本地轻小说语料库通用工具模块：
- 修复 ZIP 内 GBK 第二字节 0x5c 被替换为 '/' 导致的路径乱码
- 解析作品主书名、别名、卷号、自然排序键
- 自动识别文本编码并清洗搬运噪点行
"""

import json
import os
import re
import zipfile
from typing import Dict, List, Optional, Tuple

ZIP_DEFAULT_PATH = os.environ.get("LN_ARCHIVE_PATH", "./data/corpus_archive.zip")
OUTPUT_ROOT_DEFAULT = os.environ.get("LN_DATA_ROOT", "./data")

# 繁体/简体快速判别字集
TRAD_CHARS = set("這為們來個說話開關時會後裏發對與學機國見動問無還進種實經頭長當體點從麼讓給師戰龍劍魔書館園戀愛学園異世界轉生")
SIMP_CHARS = set("这为们来个说话开关时会后里发对与学机国见动问无还进种实经头长当体点从么让给师战龙剑魔书馆园恋爱")

# 中文数字转阿拉伯数字（用于卷序自然排序）
CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "千": 1000,
    "上": 1, "中": 2, "下": 3, "前": 1, "后": 2, "後": 2,
}

# 需要过滤的搬运/声明噪点行
def _load_extra_noise_patterns():
    """可选从本地 noise_patterns.local.json 加载额外清洗正则（不随开源仓库分发）。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_patterns.local.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return [re.compile(x, re.I) for x in json.load(f).get("patterns", [])]
        except Exception:
            return []
    return []


NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*[★☆※◆●■▲═─━\-=*]{4,}.*$"),
    re.compile(r"^\s*(?:https?://|www\.)\S+\s*$", re.I),
    re.compile(r"^\s*(?:台版|日版|港版|网络版|web版|文库版)?\s*转自\s*", re.I),
    re.compile(r"^\s*(?:制作|整理|排版|校对|初校|二校|精校|润色|修图|图源|翻译|译者|嵌字|发布)\s*[：:；;]", re.I),
    re.compile(r"仅供(?:个人|学习|交流|试阅)|严禁(?:用于)?商业用途|请在下载后24小时内删除|请支持正版|版权归(?:原)?作者", re.I),
    re.compile(r"^\s*[-—_=＝*★☆◆◇■□●○·・~～]{4,}\s*$"),
    re.compile(r"^\s*(?:插图|插画|彩插|封面|目录|CONTENTS|序|终章)?\s*\d{0,3}\s*$", re.I),
    re.compile(r"epub\s*制作|txt\s*整理", re.I),
] + _load_extra_noise_patterns()

# 头部元数据提取正则
AUTHOR_RE = re.compile(r"(?:^|\n)\s*(?:原?作者|著|文)\s*[：:]\s*([^\n\r/／|｜【】\[\]（）()]{1,28})")
ILLUST_RE = re.compile(r"(?:^|\n)\s*(?:插画|插图|绘|画)\s*[：:]\s*([^\n\r/／|｜【】\[\]（）()]{1,28})")
IMPRINT_RE = re.compile(
    r"(电击文库|電擊文庫|MF文库J|MF文庫J|富士见Fantasia文库|富士见文库|Fantasia文库|GA文库|GA文庫|"
    r"HJ文库|HJ文庫|Fami通文库|角川Sneaker文库|Sneaker文库|角川Beans文库|Beans文库|角川Ruby文库|"
    r"角川文库|GAGAGA文库|小学馆|Dash X文库|Super Dash文库|集英社Cobalt文库|Cobalt文库|"
    r"讲谈社轻文库|讲谈社BOX|讲谈社Taiga|星海社|一迅社文库|一迅社IRIS|OVERLAP文库|OVERLAP|"
    r"Hero文库|英雄文库|GC Novels|Monster文库|KADOKAWA|MediaWorks|Enterbrain|"
    r"台湾角川|尖端出版|东立出版|青文出版|四季出版|独步文化|皇冠文化|麦田出版|春天出版|"
    r"天闻角川|轻文库|创芸|铭显|鲜欢)",
    re.I,
)

# 版权目录单文件尾部的卷号范围后缀，如 （1-16）、(1~27)、（1-20缺17）
VOL_RANGE_SUFFIX_RE = re.compile(
    r"\s*[（(]\s*(?:\d+\s*[-~～]\s*\d+[^）)]*|全\d*卷?|短篇[^）)]*|web[^）)]*)\s*[）)]\s*$",
    re.I,
)

# 括号别名提取（支持成对中英文括号）
ALIAS_PAREN_RE = re.compile(r"[（(]([^（）()]{2,80})[）)]")


def decode_zip_name(info: zipfile.ZipInfo) -> str:
    """解码 ZIP 条目文件名，修复 GBK 双字节第二字节 0x5c 被替换为 0x2f('/') 的历史打包缺陷。"""
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437")
    out = bytearray()
    idx = 0
    n = len(raw)
    while idx < n:
        b = raw[idx]
        if b < 0x80:
            out.append(b)
            idx += 1
        elif idx + 1 < n:
            b2 = raw[idx + 1]
            if b2 == 0x2F:
                try:
                    bytes([b, 0x5C]).decode("gb18030")
                    out.append(b)
                    out.append(0x5C)
                    idx += 2
                    continue
                except Exception:
                    pass
            out.append(b)
            out.append(b2)
            idx += 2
        else:
            out.append(b)
            idx += 1
    try:
        return out.decode("gb18030")
    except Exception:
        return raw.decode("gb18030", errors="replace")


def decode_text_bytes(raw: bytes, allow_truncate_tail: bool = True) -> Tuple[str, str]:
    """智能解码中文文本字节流，避免局部读取时因尾部多字节截断误判为 utf-16。"""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="ignore"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        if len(raw) % 2 == 1:
            raw = raw[:-1]
        return raw.decode("utf-16", errors="ignore"), "utf-16"

    # 若为局部切片，丢弃末尾最多 4 个不完整字节以避免 utf-8/gb18030 报截断错
    probe = raw[:-4] if (allow_truncate_tail and len(raw) > 32) else raw
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            probe.decode(enc, errors="strict")
            return raw.decode(enc, errors="ignore"), enc
        except UnicodeDecodeError:
            pass

    # 若含少量坏字节，比较 utf-8 与 gb18030 的替换字符数
    t_u8 = raw.decode("utf-8", errors="replace")
    t_gb = raw.decode("gb18030", errors="replace")
    if t_u8.count("\ufffd") <= t_gb.count("\ufffd"):
        return t_u8.replace("\ufffd", ""), "utf-8-loose"
    return t_gb.replace("\ufffd", ""), "gb18030-loose"


def parse_title_and_aliases(raw_title: str) -> Tuple[str, List[str]]:
    """从原始目录/文件名拆出主书名和别名列表。"""
    cleaned = raw_title.strip()
    # 先剥离末尾卷号范围标记
    for _ in range(3):
        new_c = VOL_RANGE_SUFFIX_RE.sub("", cleaned).strip()
        if new_c == cleaned:
            break
        cleaned = new_c

    aliases: List[str] = []
    # 提取括号中的别名（排除纯数字/卷号）
    def _collect(match: re.Match) -> str:
        inner = match.group(1).strip()
        if re.fullmatch(r"[\d\s\-~～+＋缺卷册全话篇章部上下中前后.]+", inner):
            return ""
        aliases.append(inner)
        return ""

    primary = ALIAS_PAREN_RE.sub(_collect, cleaned).strip()
    if not primary:
        primary = cleaned
    return primary, aliases


def cn_to_int(s: str) -> Optional[int]:
    """将简单中文数字或阿拉伯数字转为整数，用于卷序排序。"""
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    current = 0
    for ch in s:
        val = CN_NUM_MAP.get(ch)
        if val is None:
            return None
        if val >= 10:
            if current == 0:
                current = 1
            total += current * val
            current = 0
        else:
            current = val
    return total + current


def volume_sort_key(filename: str) -> Tuple[int, int, str]:
    """生成分卷自然排序键，确保第一卷/正篇排在短篇/外传之前。"""
    base = os.path.splitext(os.path.basename(filename))[0]
    low = base.lower()
    if any(k in low for k in ("说明", "readme", "简介", "info")):
        return (9, 9999, base)
    if any(k in base for k in ("短篇", "外传", "番外", "特典", "SS", "ss", "IF", "web")):
        tier = 2
    else:
        tier = 0
    m = re.search(r"第\s*([0-9一二两三四五六七八九十百零〇]+)\s*[卷册部话集]", base)
    if m:
        num = cn_to_int(m.group(1))
        if num is not None:
            return (tier, num, base)
    m2 = re.match(r"^\s*([0-9]{1,3})(?:[~～\-]([0-9]{1,3}))?", base)
    if m2:
        return (tier, int(m2.group(1)), base)
    for k, v in (("上卷", 1), ("中卷", 2), ("下卷", 3), ("上", 1), ("中", 2), ("下", 3), ("全一卷", 1), ("单卷", 1)):
        if base.endswith(k) or f" {k}" in base:
            return (tier, v, base)
    return (1 if tier == 0 else tier, 5000, base)


def extract_head_metadata(raw_head: str) -> Dict[str, str]:
    """从文本开头提取作者、插画师、出版社/文库线索。"""
    cleaned_head = re.sub(r"★☆.*?☆★", "", raw_head, flags=re.I)
    cleaned_head = cleaned_head[:2000]
    meta: Dict[str, str] = {}
    m_a = AUTHOR_RE.search(cleaned_head)
    if m_a:
        val = m_a.group(1).strip(" 　\t:：-—")
        if 1 <= len(val) <= 24 and not any(x in val for x in ("轻小说", "转自", "排版", "校对")):
            meta["author"] = val
    m_i = ILLUST_RE.search(cleaned_head)
    if m_i:
        val = m_i.group(1).strip(" 　\t:：-—")
        if 1 <= len(val) <= 24 and not any(x in val for x in ("轻小说", "转自", "扫图")):
            meta["illustrator"] = val
    m_p = IMPRINT_RE.search(cleaned_head)
    if m_p:
        meta["imprint"] = m_p.group(1).strip()
    return meta


def clean_novel_text(text: str) -> Tuple[str, List[str]]:
    """清洗轻小说正文，去除搬运声明、分隔符与空行，返回合并正文及段落列表。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras: List[str] = []
    for line in text.split("\n"):
        s = line.strip(" \t\u3000\ufeff")
        if not s:
            continue
        if any(p.search(s) for p in NOISE_LINE_PATTERNS):
            continue
        # 跳过纯目录页的极短“第X章 ...”行（仅在前 30 段内较激进过滤）
        if len(paras) < 25 and len(s) <= 28 and re.match(r"^(第[0-9一二三四五六七八九十百]+[卷章话节幕回]|序章|序幕|尾声|终章|后记|间章|幕间|Prologue|Epilogue|Chapter\s*\d+)", s, re.I):
            continue
        paras.append(s)
    return "\n".join(paras), paras


def sanitize_windows_name(name: str, max_len: int = 120) -> str:
    """清理 Windows 非法路径字符与尾部点/空格，避免解压出错。"""
    illegal = r'<>:"/\|?*'
    out = []
    for ch in name:
        if ord(ch) < 32 or ch in illegal:
            out.append("_")
        else:
            out.append(ch)
    res = "".join(out).strip().rstrip(". ")
    if not res:
        res = "_unnamed"
    if len(res) > max_len:
        res = res[:max_len].rstrip(". ")
    # 避免 Windows 保留设备名
    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if res.upper() in reserved:
        res = f"_{res}"
    return res
