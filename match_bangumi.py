# -*- coding: utf-8 -*-
"""
将 catalog.db 中的 3,777 部轻小说精准匹配到 bangumi_books.db 官方离线快照条目。
特性：
- 内置轻量繁简归一 + 全角半角归一 + 副标题剥离
- 严格过滤漫画(platform=1001)/画集(1003)/公式设定集，优先锁定小说系列主条目(platform=1002, series=1)
- 单行本自动通过 subject-relations 上卷 (rollup) 到所属系列主条目
- 4 级匹配流水线：L1 精确全名 -> L2 核心主标题 -> L3 英文/专属子名 -> L4 TF-IDF 字符 2-3gram 模糊匹配(高阈值)
- 计算 Bangumi 贝叶斯加权分 (bgm_bayes)，写入 catalog.db 新表 bgm_matches 与 works 扩展列
"""

import collections
import ctypes
import difflib
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from common import OUTPUT_ROOT_DEFAULT


def _build_t2s_table() -> Dict[int, str]:
    """利用 Windows 原生 LCMapStringW 预构建全 CJK 零错位繁简转换表，并补充台港/日文新字体异体。"""
    tbl: Dict[int, str] = {}
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            LCMAP_SIMPLIFIED_CHINESE = 0x02000000
            chars = "".join(chr(cp) for cp in range(0x4E00, 0x9FFF))
            buf = ctypes.create_unicode_buffer(len(chars) + 16)
            n = k32.LCMapStringW(0x0804, LCMAP_SIMPLIFIED_CHINESE, chars, len(chars), buf, len(buf))
            if n == len(chars):
                mapped = buf.value
                for a, b in zip(chars, mapped):
                    if a != b:
                        tbl[ord(a)] = b
        except Exception:
            pass
    extra = {
        "於": "于", "姊": "姐", "妳": "你", "臺": "台", "裡": "里", "裏": "里", "著": "着",
        "麼": "么", "菓": "果", "桜": "樱", "黒": "黑", "竜": "龙", "姫": "姬", "嬢": "娘",
        "読": "读", "売": "卖", "伝": "传", "転": "转", "剣": "剑", "戦": "战", "悪": "恶",
        "聖": "圣", "獣": "兽", "霊": "灵", "変": "变", "鉄": "铁", "駅": "站", "辺": "边",
        "沢": "泽", "絵": "绘", "続": "续", "終": "终", "楽": "乐", "薬": "药", "帰": "归",
        "広": "广", "実": "实", "対": "对", "観": "观", "関": "关", "覚": "觉", "響": "响",
        "砕": "碎", "弐": "贰", "偽": "伪", "償": "偿", "優": "优", "傷": "伤", "夢": "梦",
        "涙": "泪", "満": "满", "滅": "灭", "焼": "烧", "煙": "烟", "独": "独", "獄": "狱",
        "発": "发", "県": "县", "経": "经", "総": "总", "緑": "绿", "線": "线", "編": "编",
        "縁": "缘", "繋": "系", "繊": "纤", "聴": "听", "脳": "脑", "華": "华", "蔵": "藏",
        "蛍": "萤", "衛": "卫", "装": "装", "訳": "译", "証": "证", "豊": "丰", "軽": "轻",
        "輪": "轮", "輝": "辉", "遅": "迟", "過": "过", "達": "达", "違": "违", "遠": "远",
        "選": "选", "酔": "醉", "医": "医", "醸": "酿", "釈": "释", "録": "录", "鋼": "钢",
        "鎮": "镇", "闘": "斗", "雑": "杂", "離": "离", "難": "难", "顔": "颜", "願": "愿",
        "類": "类", "飲": "饮", "駆": "驱", "騒": "骚", "験": "验", "髪": "发", "鶏": "鸡",
        "麦": "麦", "麺": "面", "黙": "默", "齢": "龄", "斎": "斋", "斉": "齐", "恆": "恒",
        "爲": "为", "眞": "真", "卽": "即", "旣": "既", "彷": "仿", "彿": "佛", "藉": "借",
        "慾": "欲", "託": "托", "註": "注", "計": "计", "劃": "划", "紀": "纪", "錄": "录",
        "連": "连", "絡": "络", "迴": "回", "週": "周", "佈": "布", "佔": "占", "採": "采",
        "蹟": "迹", "跡": "迹", "蹤": "踪", "夥": "伙", "豔": "艳", "貓": "猫", "羣": "群",
        "峯": "峰", "嶽": "岳", "巖": "岩", "祕": "秘", "僱": "雇", "妝": "妆", "牠": "它", "祂": "他",
    }
    for k, v in extra.items():
        tbl[ord(k)] = v
    return tbl


_T2S_DICT: Dict[int, str] = _build_t2s_table()

# 常见译名小词替换（仅用于匹配键，不改展示名）
MATCH_PHRASE_NORM = [
    ("钢弹", "高达"), ("辛香料", "香辛料"), ("冰菓", "冰果"), ("亚里亚", "亚莉亚"),
    ("玛莉亚", "玛利亚"), ("玛丽亚", "玛利亚"), ("柴卡", "嘉依卡"), ("艾琳", "艾莉"),
    ("物语系列", "物语"), ("官方小说", ""), ("轻小说版", ""),
]

PUNCT_STRIP_RE = re.compile(r"[\s`~!@#$%^&*()\-_=+\[\]{}\\|;:'\",.<>/?·・‧•∙⋅—─―～！？。，、：；「」『』《》【】（）“”‘’☆★♪♡♥×✕÷…・]+")
SUBTITLE_SPLIT_RE = re.compile(r"[～~—─―:：]")
VOL_SUFFIX_RE = re.compile(
    r"(?:\s*[（(]\s*\d+\s*[）)]|\s+第?[0-9一二三四五六七八九十]+[卷册部话集]?|\s*\d{1,2}\s*|[上下中前後]卷?)$"
)
NON_MAIN_RE = re.compile(
    r"(?:画集|設定集|设定集|公式|ガイドブック|ファンブック|アンソロジー|コミック|漫画版|漫改|"
    r"ビジュアル|イラスト|ドラマCD|同人|完全読本|解说书|导读|art\s*works|fan\s*book)",
    re.I,
)
ENG_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\s.&'\-:]{3,}")


def t2s(s: str) -> str:
    return unicodedata.normalize("NFKC", s).translate(_T2S_DICT)


def norm_key(s: str) -> str:
    x = t2s(s).lower()
    for a, b in MATCH_PHRASE_NORM:
        x = x.replace(a, b)
    return PUNCT_STRIP_RE.sub("", x)


def core_key(s: str) -> str:
    s2 = t2s(s).strip()
    parts = [p.strip() for p in SUBTITLE_SPLIT_RE.split(s2) if p.strip()]
    head = parts[0] if parts else s2
    head = re.sub(r"系列$", "", head).strip()
    return norm_key(head)


def strip_vol_key(s: str) -> str:
    s2 = VOL_SUFFIX_RE.sub("", t2s(s).strip()).strip()
    return norm_key(s2)


# 极少数知名作品在 [SOURCE_SITE] 与 Bangumi 标题差异较大的手工 ID/检索别名补充
def _load_manual_aliases() -> Dict[str, List[str]]:
    """可选从本地 title_aliases.local.json 加载自定义标题检索别名映射。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "title_aliases.local.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


MANUAL_SEARCH_ALIASES: Dict[str, List[str]] = _load_manual_aliases()

def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    bgm_db = os.path.join(meta_dir, "bangumi_books.db")
    cat_db = os.path.join(meta_dir, "catalog.db")

    t0 = time.time()
    print("[1/5] 加载 bangumi_books.db 小说条目与系列关联...")
    bconn = sqlite3.connect(bgm_db)
    bconn.row_factory = sqlite3.Row
    # 加载所有非纯漫画/非画集的书籍（platform=1002 小说，或 platform=0 且有小说线索）
    # 为防止部分经典轻小说/轻文学在 Bangumi platform=0 但未打小说标签，同时加载 platform=0 且非漫画标签的条目
    all_books = bconn.execute(
        """
        SELECT * FROM bgm_books
        WHERE platform = 1002
           OR (platform = 0 AND is_novel_hint = 1)
           OR (platform = 0 AND votes >= 5)
        """
    ).fetchall()
    # 建 id -> row
    book_by_id: Dict[int, sqlite3.Row] = {}
    for b in all_books:
        # 剔除明确标注漫画/画集的 platform=0 条目
        if b["platform"] == 0 and not b["is_novel_hint"]:
            tgs = b["tags_json"]
            if '"漫画"' in tgs or '"畫集"' in tgs or '"画集"' in tgs or '"同人志"' in tgs:
                continue
        book_by_id[b["subject_id"]] = b

    # 加载系列关联：child -> parent series (relation_type=1002 表示“系列”父条目)
    parent_of: Dict[int, List[int]] = collections.defaultdict(list)
    for sid, rid, rtype in bconn.execute("SELECT subject_id, related_id, relation_type FROM bgm_relations").fetchall():
        if rtype == 1002 and sid in book_by_id and rid in book_by_id:
            parent_of[sid].append(rid)
        elif rtype == 1003 and sid in book_by_id and rid in book_by_id:
            parent_of[rid].append(sid)
    bconn.close()
    print(f"    有效小说/文学候选条目: {len(book_by_id):,} 条，系列映射: {len(parent_of):,} 条 ({time.time()-t0:.1f}s)")

    print("[2/5] 构建多键倒排索引 (精确键 / 核心主标题键 / 去卷号键)...")
    t1 = time.time()
    exact_idx: Dict[str, List[int]] = collections.defaultdict(list)
    core_idx: Dict[str, List[int]] = collections.defaultdict(list)
    novol_idx: Dict[str, List[int]] = collections.defaultdict(list)

    # 用于 L4 模糊召回的候选池（优先系列主条目 + 独立单行本 + 高投票条目）
    fuzzy_ids: List[int] = []
    fuzzy_strs: List[str] = []

    for sid, b in book_by_id.items():
        names = []
        if b["name_cn"]:
            names.append(b["name_cn"])
        if b["name"]:
            names.append(b["name"])
        for al in json.loads(b["aliases_json"]):
            if al:
                names.append(al)

        seen_e: Set[str] = set()
        seen_c: Set[str] = set()
        seen_nv: Set[str] = set()
        for nm in names:
            ek = norm_key(nm)
            if len(ek) >= 2 and ek not in seen_e:
                exact_idx[ek].append(sid)
                seen_e.add(ek)
            ck = core_key(nm)
            if len(ck) >= 4 and ck != ek and ck not in seen_c:
                core_idx[ck].append(sid)
                seen_c.add(ck)
            nvk = strip_vol_key(nm)
            if len(nvk) >= 4 and nvk != ek and nvk not in seen_nv:
                novol_idx[nvk].append(sid)
                seen_nv.add(nvk)

        # 模糊召回池：系列主条目 或 无父系列的单卷 或 votes>=8（含中文名与中文别名）
        if b["series"] == 1 or (sid not in parent_of and (b["votes"] >= 2 or b["fav_total"] >= 5)) or b["votes"] >= 15:
            cand_disp = []
            if b["name_cn"]:
                cand_disp.append(b["name_cn"])
            if b["name"] and b["name"] != b["name_cn"]:
                cand_disp.append(b["name"])
            for al in json.loads(b["aliases_json"])[:4]:
                if al and re.search(r"[\u4e00-\u9fff]", al):
                    cand_disp.append(al)
            seen_fk: Set[str] = set()
            for disp in cand_disp:
                if NON_MAIN_RE.search(disp):
                    continue
                nk = norm_key(disp)
                if len(nk) >= 3 and nk not in seen_fk:
                    fuzzy_ids.append(sid)
                    fuzzy_strs.append(nk)
                    seen_fk.add(nk)

    print(f"    exact={len(exact_idx):,} | core={len(core_idx):,} | fuzzy_pool={len(fuzzy_ids):,} ({time.time()-t1:.1f}s)")

    def rollup_series(sid: int) -> Tuple[int, bool]:
        """若命中单行本，尽量上卷到同为小说的系列主条目。"""
        b = book_by_id[sid]
        if b["series"] == 1:
            return sid, False
        parents = parent_of.get(sid, [])
        best_p = None
        best_v = -1
        for pid in parents:
            pb = book_by_id.get(pid)
            if not pb or pb["platform"] not in (1002, 0):
                continue
            if pb["series"] == 1:
                if pb["votes"] > best_v:
                    best_v = pb["votes"]
                    best_p = pid
        if best_p is not None:
            pb = book_by_id[best_p]
            # 若该单行本本身已是高共识独立名篇(如伤物语/倾物语等 votes>=120 且有评分)，保留自身精准评分！
            if b["votes"] >= 120 and b["score"] > 0 and b["rank"] > 0:
                return sid, False
            # 否则只要父系列有合理投票（或两者都没什么票），优先采用系列主条目
            if pb["votes"] >= max(5, b["votes"] * 0.35) or b["votes"] < 8:
                return best_p, True
        return sid, False

    def rank_candidate(sid: int, local_is_multi: bool) -> float:
        b = book_by_id[sid]
        sc = 0.0
        if b["platform"] == 1002:
            sc += 35.0
        if b["is_novel_hint"]:
            sc += 12.0
        if b["series"] == 1:
            sc += 28.0 if local_is_multi else 10.0
        elif sid not in parent_of:
            sc += 12.0 if not local_is_multi else 2.0
        if NON_MAIN_RE.search((b["name_cn"] or "") + " " + (b["name"] or "")):
            sc -= 50.0
        if b["nsfw"]:
            sc -= 8.0
        # 投票数与收藏数对数加成（在多个同名/同核心条目中优先主正篇）
        sc += 6.5 * math.log1p(b["votes"]) + 2.5 * math.log1p(b["fav_total"])
        if b["rank"] > 0:
            sc += 6.0
        return sc

    def pick_best(cands: List[int], local_is_multi: bool) -> Tuple[int, bool]:
        # 先去重并考虑上卷
        rolled: Dict[int, bool] = {}
        for cid in set(cands):
            rid, was_roll = rollup_series(cid)
            # 若原条目和上卷后条目都出现，记录最优
            if rid not in rolled:
                rolled[rid] = was_roll
            else:
                rolled[rid] = rolled[rid] and was_roll
        best_id = max(rolled.keys(), key=lambda x: rank_candidate(x, local_is_multi))
        return best_id, rolled[best_id]

    print("[3/5] 对 3,777 部轻小说执行 L1–L3 精确/核心/英文匹配...")
    t2 = time.time()
    cconn = sqlite3.connect(cat_db)
    cconn.row_factory = sqlite3.Row
    works = cconn.execute(
        "SELECT work_id, primary_title, raw_title, aliases_json, txt_count, est_total_chars, source_group, category_id FROM works ORDER BY work_id"
    ).fetchall()

    matches: Dict[int, Tuple[int, str, float, bool]] = {}  # work_id -> (sid, level, sim, rolled)
    unmatched_works: List[sqlite3.Row] = []

    for w in works:
        wid = w["work_id"]
        pt = w["primary_title"]
        rt = w["raw_title"]
        aliases = json.loads(w["aliases_json"])
        manual_al = MANUAL_SEARCH_ALIASES.get(pt, [])
        all_names = manual_al + [pt] + aliases + ([rt] if rt != pt else [])
        local_multi = (w["txt_count"] >= 2) or (w["est_total_chars"] >= 240_000)

        # L1: 精确完全匹配
        c1: List[int] = []
        for nm in all_names:
            ek = norm_key(nm)
            if ek in exact_idx:
                c1.extend(exact_idx[ek])
        if c1:
            # 过滤纯画集/设定集
            clean_c1 = [x for x in c1 if not NON_MAIN_RE.search((book_by_id[x]["name_cn"] or "") + (book_by_id[x]["name"] or ""))]
            pool = clean_c1 or c1
            bid, rl = pick_best(pool, local_multi)
            matches[wid] = (bid, "L1_exact", 1.0, rl)
            continue

        # L2: 核心主标题 / 去卷号匹配（核心长度 >= 4，防止2-3字撞车）
        c2: List[int] = []
        for nm in all_names:
            ck = core_key(nm)
            if len(ck) >= 4:
                if ck in exact_idx:
                    c2.extend(exact_idx[ck])
                if ck in core_idx:
                    c2.extend(core_idx[ck])
            nvk = strip_vol_key(nm)
            if len(nvk) >= 4 and nvk in novol_idx:
                c2.extend(novol_idx[nvk])
        if c2:
            clean_c2 = [x for x in c2 if not NON_MAIN_RE.search((book_by_id[x]["name_cn"] or "") + (book_by_id[x]["name"] or ""))]
            if clean_c2:
                bid, rl = pick_best(clean_c2, local_multi)
                # 核验长度比防止超短核心误撞完全不同副标题
                bdisp = norm_key(book_by_id[bid]["name_cn"] or book_by_id[bid]["name"])
                lkey = norm_key(pt)
                sim = difflib.SequenceMatcher(None, lkey, bdisp).ratio()
                if sim >= 0.45 or core_key(pt) == core_key(book_by_id[bid]["name_cn"] or book_by_id[bid]["name"]):
                    matches[wid] = (bid, "L2_core", round(max(sim, 0.80), 3), rl)
                    continue

        # L3: 英文子串精确匹配 (长度 >= 6 字母数字)
        c3: List[int] = []
        for nm in all_names:
            for em in ENG_TOKEN_RE.findall(nm):
                ek = norm_key(em)
                if len(ek) >= 6 and ek in exact_idx:
                    c3.extend(exact_idx[ek])
        if c3:
            clean_c3 = [x for x in c3 if not NON_MAIN_RE.search((book_by_id[x]["name_cn"] or "") + (book_by_id[x]["name"] or ""))]
            if clean_c3:
                bid, rl = pick_best(clean_c3, local_multi)
                matches[wid] = (bid, "L3_eng", 0.90, rl)
                continue

        unmatched_works.append(w)

    print(f"    L1-L3 已命中: {len(matches)} / {len(works)} ({len(matches)*100/len(works):.1f}%)，剩余待模糊匹配: {len(unmatched_works)} ({time.time()-t2:.1f}s)")

    # L4: 字符 2-3gram TF-IDF 批量模糊召回 + 严格 SequenceMatcher 核验（禁止蹭已精确认领的正篇 ID）
    print("[4/5] 对剩余作品执行 L4 高阈值 TF-IDF 字符模糊匹配...")
    claimed_exact_sids: Set[int] = {v[0] for v in matches.values()}
    t3 = time.time()
    if unmatched_works and fuzzy_strs:
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=1, dtype=np.float32)
        M_bgm = vec.fit_transform(fuzzy_strs)

        q_queries = []
        q_wids = []
        for w in unmatched_works:
            aliases = json.loads(w["aliases_json"])
            names = [w["primary_title"]] + aliases
            for nm in names:
                nk = norm_key(nm)
                if len(nk) >= 4:
                    q_queries.append(nk)
                    q_wids.append((w["work_id"], (w["txt_count"] >= 2) or (w["est_total_chars"] >= 240_000)))

        if q_queries:
            M_q = vec.transform(q_queries)
            # 分批矩阵乘避免内存峰值
            best_fuzzy: Dict[int, Tuple[float, int, bool]] = {}
            bs = 200
            for s in range(0, len(q_queries), bs):
                e = min(len(q_queries), s + bs)
                sims = (M_q[s:e] @ M_bgm.T).toarray()
                for ri in range(e - s):
                    row_s = sims[ri]
                    top_k = np.argpartition(row_s, -10)[-10:]
                    qk = q_queries[s + ri]
                    wid, lmulti = q_wids[s + ri]
                    for ci in top_k:
                        cos = float(row_s[ci])
                        if cos < 0.42:
                            continue
                        bk = fuzzy_strs[ci]
                        # 长度差异过大直接拒判（除长标题包含短核心>=7字）
                        min_l, max_l = min(len(qk), len(bk)), max(len(qk), len(bk))
                        seq = difflib.SequenceMatcher(None, qk, bk).ratio()
                        contains_ok = (min_l >= 7 and (qk in bk or bk in qk))
                        # 自适应严格阈值：短/中标题防“中古货”撞“中二病”，长标题允许轻微译词差
                        if max_l <= 8:
                            ok = (seq >= 0.86 and cos >= 0.68)
                        elif max_l <= 13:
                            ok = (seq >= 0.80 and cos >= 0.60) or (contains_ok and min_l / max_l >= 0.72)
                        else:
                            ok = (seq >= 0.72 and cos >= 0.54) or (contains_ok and min_l / max_l >= 0.65)
                        if not ok:
                            continue
                        sid = fuzzy_ids[ci]
                        rsid, was_r = rollup_series(sid)
                        # 禁止 L4_fuzzy 蹭已被 L1-L3 精确认领的正篇 subject_id（防外传/手游衍生误蹭正篇高分！）
                        if rsid in claimed_exact_sids:
                            continue
                        comb = seq * 0.65 + cos * 0.35 + (0.04 if book_by_id[rsid]["series"] == 1 else 0.0)
                        prev = best_fuzzy.get(wid)
                        if prev is None or comb > prev[0]:
                            best_fuzzy[wid] = (comb, rsid, was_r)

            # 若多个 L4_fuzzy 作品竞争同一个 subject_id，只保留相似度最高的一部
            sid_winner: Dict[int, Tuple[float, int, bool]] = {}
            for wid, (comb, rsid, was_r) in best_fuzzy.items():
                cur = sid_winner.get(rsid)
                if cur is None or comb > cur[0]:
                    sid_winner[rsid] = (comb, wid, was_r)
            for rsid, (comb, wid, was_r) in sid_winner.items():
                matches[wid] = (rsid, "L4_fuzzy", round(min(0.95, comb), 3), was_r)

    lvl_cnt = collections.Counter(v[1] for v in matches.values())
    print(f"    L4 完成 ({time.time()-t3:.1f}s) | 总命中: {len(matches)} / {len(works)} ({len(matches)*100/len(works):.1f}%)")
    print(f"    各级分布: {dict(lvl_cnt)}")

    # 计算匹配集上的 Bangumi 投票加权先验均值 C 与贝叶斯加权分 bgm_bayes (m=30)
    scored_votes = [(book_by_id[v[0]]["score"], book_by_id[v[0]]["votes"]) for v in matches.values() if book_by_id[v[0]]["votes"] > 0 and book_by_id[v[0]]["score"] > 0]
    tot_v = sum(v for _, v in scored_votes)
    prior_C = (sum(sc * v for sc, v in scored_votes) / tot_v) if tot_v > 0 else 6.85
    # 再算作品等权均值用于对比参考
    unw_C = float(np.mean([sc for sc, v in scored_votes if v >= 10])) if scored_votes else 6.65
    # 用等权均值 6.65~6.75 作为贝叶斯收缩中心更公正（否则几部万票神作会把先验拉到 7.6 导致冷门无票书虚高！）
    prior_m = 25.0
    print(f"    Bangumi 轻小说库先验: 投票加权均值={prior_C:.3f}, 作品等权均值(v>=10)={unw_C:.3f} (采用 C={unw_C:.3f}, m={prior_m:.0f})")

    print("[5/5] 写入 catalog.db (bgm_matches 表 + works 扩展列)...")
    cconn.executescript(
        """
        DROP TABLE IF EXISTS bgm_matches;
        CREATE TABLE bgm_matches (
            work_id INTEGER PRIMARY KEY,
            subject_id INTEGER NOT NULL,
            bgm_url TEXT NOT NULL,
            match_level TEXT NOT NULL,
            match_sim REAL NOT NULL,
            rolled_to_series INTEGER NOT NULL,
            bgm_name TEXT NOT NULL,
            bgm_name_cn TEXT NOT NULL,
            bgm_platform INTEGER NOT NULL,
            bgm_series INTEGER NOT NULL,
            bgm_date TEXT NOT NULL,
            bgm_author TEXT NOT NULL,
            bgm_publisher TEXT NOT NULL,
            bgm_imprint TEXT NOT NULL,
            bgm_score REAL NOT NULL,
            bgm_bayes REAL NOT NULL,
            bgm_votes INTEGER NOT NULL,
            bgm_rank INTEGER NOT NULL,
            bgm_high_ratio REAL NOT NULL,
            bgm_low_ratio REAL NOT NULL,
            bgm_fav_wish INTEGER NOT NULL,
            bgm_fav_done INTEGER NOT NULL,
            bgm_fav_doing INTEGER NOT NULL,
            bgm_fav_on_hold INTEGER NOT NULL,
            bgm_fav_dropped INTEGER NOT NULL,
            bgm_fav_total INTEGER NOT NULL,
            bgm_drop_rate REAL NOT NULL,
            bgm_score_details_json TEXT NOT NULL,
            bgm_tags_json TEXT NOT NULL,
            FOREIGN KEY (work_id) REFERENCES works(work_id)
        );
        CREATE INDEX idx_bgm_m_sid ON bgm_matches(subject_id);
        CREATE INDEX idx_bgm_m_score ON bgm_matches(bgm_score DESC);
        CREATE INDEX idx_bgm_m_bayes ON bgm_matches(bgm_bayes DESC);
        CREATE INDEX idx_bgm_m_votes ON bgm_matches(bgm_votes DESC);
        CREATE INDEX idx_bgm_m_rank ON bgm_matches(bgm_rank);
        """
    )

    existing_cols = {r[1] for r in cconn.execute("PRAGMA table_info(works)").fetchall()}
    for col, cdef in [
        ("bgm_id", "INTEGER DEFAULT 0"),
        ("bgm_score", "REAL DEFAULT 0"),
        ("bgm_bayes", "REAL DEFAULT 0"),
        ("bgm_votes", "INTEGER DEFAULT 0"),
        ("bgm_rank", "INTEGER DEFAULT 0"),
        ("bgm_fav_total", "INTEGER DEFAULT 0"),
        ("bgm_drop_rate", "REAL DEFAULT 0"),
        ("bgm_author", "TEXT DEFAULT ''"),
        ("bgm_imprint", "TEXT DEFAULT ''"),
        ("bgm_date", "TEXT DEFAULT ''"),
    ]:
        if col not in existing_cols:
            cconn.execute(f"ALTER TABLE works ADD COLUMN {col} {cdef}")

    cconn.execute(
        "UPDATE works SET bgm_id=0, bgm_score=0, bgm_bayes=0, bgm_votes=0, bgm_rank=0, bgm_fav_total=0, bgm_drop_rate=0, bgm_author='', bgm_imprint='', bgm_date=''"
    )

    ins_rows = []
    upd_rows = []
    for wid, (sid, lvl, sim, rl) in matches.items():
        b = book_by_id[sid]
        sc = float(b["score"])
        vt = int(b["votes"])
        bayes = ((vt * sc + prior_m * unw_C) / (vt + prior_m)) if (vt > 0 and sc > 0) else 0.0
        ins_rows.append((
            wid, sid, f"https://bgm.tv/subject/{sid}", lvl, sim, 1 if rl else 0,
            b["name"], b["name_cn"], b["platform"], b["series"], b["date"],
            b["author"], b["publisher"], b["imprint"],
            round(sc, 2), round(bayes, 4), vt, int(b["rank"]),
            b["high_ratio"], b["low_ratio"],
            b["fav_wish"], b["fav_done"], b["fav_doing"], b["fav_on_hold"], b["fav_dropped"],
            b["fav_total"], b["drop_rate"], b["score_details_json"], b["tags_json"],
        ))
        upd_rows.append((
            sid, round(sc, 2), round(bayes, 4), vt, int(b["rank"]),
            b["fav_total"], b["drop_rate"], b["author"], b["imprint"], b["date"], wid,
        ))

    cconn.executemany(
        "INSERT INTO bgm_matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ins_rows,
    )
    cconn.executemany(
        """
        UPDATE works SET bgm_id=?, bgm_score=?, bgm_bayes=?, bgm_votes=?, bgm_rank=?,
                         bgm_fav_total=?, bgm_drop_rate=?, bgm_author=?, bgm_imprint=?, bgm_date=?
        WHERE work_id=?
        """,
        upd_rows,
    )
    cconn.commit()

    # 打印统计与分档分布，便于确定最优 Bangumi 精华阈值
    print("\n================ Bangumi 匹配统计 ================")
    total_w = len(works)
    v_ge_1 = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes >= 1").fetchone()[0]
    v_ge_10 = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes >= 10").fetchone()[0]
    v_ge_30 = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes >= 30").fetchone()[0]
    v_ge_50 = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes >= 50").fetchone()[0]
    v_ge_100 = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes >= 100").fetchone()[0]
    has_rank = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_rank > 0").fetchone()[0]
    has_author = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_author != ''").fetchone()[0]
    has_imprint = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_imprint != ''").fetchone()[0]
    cp_hit = cconn.execute("SELECT COUNT(*) FROM works WHERE source_group!='normal' AND bgm_id>0").fetchone()[0]
    print(f"总匹配: {len(matches)}/{total_w} ({len(matches)*100/total_w:.1f}%) | 补充归档命中: {cp_hit}/98")
    print(f"有评分(v>=1): {v_ge_1} | v>=10: {v_ge_10} | v>=30: {v_ge_30} | v>=50: {v_ge_50} | v>=100: {v_ge_100} | 有全站排名: {has_rank}")
    print(f"补全真实作者: {has_author} 部 | 补全真实文库: {has_imprint} 部")

    print("\n--- Bangumi 评分 × 投票数矩阵 ---")
    for v_th in (20, 30, 50, 100, 200):
        row_s = []
        for s_th in (8.0, 7.7, 7.5, 7.3, 7.1, 7.0, 6.8, 6.5):
            cnt = cconn.execute("SELECT COUNT(*) FROM bgm_matches WHERE bgm_votes>=? AND bgm_score>=?", (v_th, s_th)).fetchone()[0]
            row_s.append(f">={s_th}:{cnt:>3}")
        print(f"  v>={v_th:<3}: " + " | ".join(row_s))

    print("\n--- Top 20 Bangumi 贝叶斯分最高作品 ---")
    for r in cconn.execute("""
        SELECT w.primary_title, m.bgm_name_cn, m.bgm_score, m.bgm_bayes, m.bgm_votes, m.bgm_rank, m.bgm_author, m.match_level
        FROM works w JOIN bgm_matches m ON w.work_id=m.work_id
        ORDER BY m.bgm_bayes DESC LIMIT 20
    """):
        print(f"  bayes={r[3]:.3f} score={r[2]:.2f} v={r[4]:>5} rank={r[5]:>4} [{r[7]:<8}] {r[0]}  (作者:{r[6]})")

    print("\n--- 随机抽查 15 条 L4_fuzzy 匹配核验精度 ---")
    for r in cconn.execute("""
        SELECT w.primary_title, m.bgm_name_cn, m.bgm_name, m.match_sim, m.bgm_score, m.bgm_votes
        FROM works w JOIN bgm_matches m ON w.work_id=m.work_id
        WHERE m.match_level='L4_fuzzy' ORDER BY m.bgm_votes DESC LIMIT 15
    """):
        print(f"  sim={r[3]:.2f} s={r[4]:.1f} v={r[5]:>4} | 本地:{r[0]}  <==>  BGM:{r[1] or r[2]}")

    print("\n--- 未命中的补充归档或体量 Top 15 ---")
    for r in cconn.execute("""
        SELECT primary_title, source_group, est_total_chars FROM works
        WHERE bgm_id=0 ORDER BY (source_group!='normal') DESC, est_total_chars DESC LIMIT 15
    """):
        print(f"  [{r[1]:<17}] {r[2]/1e4:>5.0f}w | {r[0]}")

    cconn.close()
    print(f"\n总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
