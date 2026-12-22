# -*- coding: utf-8 -*-
"""
步骤 1：流式扫描 [CORPUS_ARCHIVE].zip，构建全量作品元数据、卷清单、清洗采样正文与文体指标缓存 (samples.db)。
不修改原始 ZIP，单次执行约 15~40 秒。
"""

import collections
import json
import os
import re
import sqlite3
import sys
import time
import zipfile
from typing import Dict, List, Tuple

from common import (
    OUTPUT_ROOT_DEFAULT,
    SIMP_CHARS,
    TRAD_CHARS,
    ZIP_DEFAULT_PATH,
    clean_novel_text,
    decode_text_bytes,
    decode_zip_name,
    extract_head_metadata,
    parse_title_and_aliases,
    volume_sort_key,
)

# 对话提取正则（覆盖日轻直角引号与中文弯引号）
DIALOGUE_RE = re.compile(r"「[^「」\n]{1,600}」|『[^『』\n]{1,600}』|“[^“”\n]{1,600}”")
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")

# 人称代词正则（仅在去除对话后的叙述段统计）
FIRST_PERSON_RE = re.compile(r"我|俺|咱|吾辈|在下|本人|余")
THIRD_PERSON_RE = re.compile(r"他|她|祂")
FEMALE_SELF_RE = re.compile(r"人家|妾身|小女子|本小姐|本宫|奴家")

# 命名与称谓文化圈特征正则
WESTERN_DOT_NAME_RE = re.compile(r"[\u4e00-\u9fff]{1,5}[·・][\u4e00-\u9fff]{1,5}")
WESTERN_TRANS_RE = re.compile(
    r"(?:阿尔|亚尔|莱因|克莱|艾莉|艾尔|莉莉|塞巴|卢克|弗兰|雷欧|路西|米歇|菲奥|夏洛|维克|爱丽丝|"
    r"尤里|卡特|罗兰|格雷|汉斯|伊丽|玛丽|安娜|索菲|露西|杰克|威廉|亨利|理查|奥斯|西尔|芙蕾|诺亚|"
    r"米莉|克罗|梅尔|贝尔|迪亚|希尔|赛琳|艾米|拉菲|里昂|阿斯|吉尔|凯尔|蕾娜|莎拉|达克|海因|巴尔)"
)
JP_SCHOOL_TITLE_RE = re.compile(r"(?:同学|学姐|学姊|学妹|学长|前辈|后辈|老师|社长|会长|班长|委员长|保健室|教职员)")
JP_SUFFIX_RE = re.compile(r"[\u4e00-\u9fff]{1,4}(?:君|酱|桑|氏|殿)")
NOBLE_TITLE_RE = re.compile(r"(?:殿下|陛下|阁下|伯爵|公爵|侯爵|子爵|男爵|王太子|皇太子|王妃|皇妃|王女|公主|王子|骑士团|千金|大小姐|夫人|侍女|女仆|管家|执事|领主)")
CN_ARCHAIC_RE = re.compile(r"(?:公子|姑娘|娘娘|嫔妃|皇上|太监|微臣|奴婢|王爷|太守|丞相|县令|皇宫|后宫|妃子|贵妃|尚书|侍郎|府邸|客栈|镖局|江湖|大侠|衙门|弟子|掌门|仙人|道士|师父|师兄|师姐|陛下|圣上|朝廷|朕|臣妾|本宫)")
NON_SPACE_RE = re.compile(r"\S")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def compute_stylometry(paras: List[str], full_clean: str) -> Dict[str, float]:
    """从清洗后的正文采样计算轻小说文体与文化圈数值指标。"""
    total_chars = len(NON_SPACE_RE.findall(full_clean))
    if total_chars == 0:
        return {
            "sample_chars": 0,
            "dialogue_ratio": 0.0,
            "pov_first_ratio": 0.5,
            "pov": "未知",
            "avg_sentence_len": 0.0,
            "short_para_ratio": 0.0,
            "excl_per_k": 0.0,
            "quest_per_k": 0.0,
            "ellipsis_per_k": 0.0,
            "dash_per_k": 0.0,
            "western_name_per_k": 0.0,
            "jp_school_per_k": 0.0,
            "jp_suffix_per_k": 0.0,
            "noble_title_per_k": 0.0,
            "cn_archaic_per_k": 0.0,
            "female_self_per_k": 0.0,
            "trad_ratio": 0.0,
            "name_style": "未知",
        }

    # 对话占比与去除对话后的叙述文本
    dlg_chars = 0
    for m in DIALOGUE_RE.finditer(full_clean):
        dlg_chars += len(m.group(0))
    dialogue_ratio = min(1.0, dlg_chars / total_chars)

    narration = DIALOGUE_RE.sub(" ", full_clean)
    # 排除以引号开头但被截断/未闭合的行
    narr_lines = [p for p in paras if not p.startswith(("「", "『", "“", '"'))]
    narr_for_pov = DIALOGUE_RE.sub(" ", "\n".join(narr_lines)) if narr_lines else narration

    fp_cnt = len(FIRST_PERSON_RE.findall(narr_for_pov))
    tp_cnt = len(THIRD_PERSON_RE.findall(narr_for_pov))
    if fp_cnt + tp_cnt >= 10:
        pov_first_ratio = fp_cnt / (fp_cnt + tp_cnt)
    else:
        pov_first_ratio = 0.5

    if pov_first_ratio >= 0.56:
        pov = "第一人称"
    elif pov_first_ratio <= 0.28:
        pov = "第三人称"
    else:
        pov = "混合视角"

    # 句长与短段比例
    sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(full_clean.replace("\n", "")) if len(s.strip()) >= 2]
    avg_sent_len = (sum(len(s) for s in sents) / len(sents)) if sents else 0.0
    short_para_ratio = (sum(1 for p in paras if len(p) <= 35) / len(paras)) if paras else 0.0

    k = total_chars / 1000.0
    excl_per_k = (full_clean.count("！") + full_clean.count("!")) / k
    quest_per_k = (full_clean.count("？") + full_clean.count("?")) / k
    ellipsis_per_k = (len(re.findall(r"…{1,2}|\.{3,}", full_clean))) / k
    dash_per_k = (len(re.findall(r"—{2}|─{2}", full_clean))) / k

    w_dot = len(WESTERN_DOT_NAME_RE.findall(full_clean))
    w_trans = len(WESTERN_TRANS_RE.findall(full_clean))
    western_name_per_k = (w_dot * 2.0 + w_trans) / k
    jp_school_per_k = len(JP_SCHOOL_TITLE_RE.findall(full_clean)) / k
    jp_suffix_per_k = len(JP_SUFFIX_RE.findall(full_clean)) / k
    noble_title_per_k = len(NOBLE_TITLE_RE.findall(full_clean)) / k
    cn_archaic_per_k = len(CN_ARCHAIC_RE.findall(full_clean)) / k
    female_self_per_k = len(FEMALE_SELF_RE.findall(narr_for_pov)) / k

    # 简繁检测
    trad_c = sum(1 for ch in full_clean if ch in TRAD_CHARS)
    simp_c = sum(1 for ch in full_clean if ch in SIMP_CHARS)
    trad_ratio = (trad_c / (trad_c + simp_c)) if (trad_c + simp_c) > 20 else 0.0

    # 文化圈人名风格粗判
    if cn_archaic_per_k >= 2.2 and cn_archaic_per_k > western_name_per_k * 0.8:
        name_style = "中式古风"
    elif western_name_per_k >= 3.2 and western_name_per_k > (jp_school_per_k + jp_suffix_per_k) * 1.1:
        name_style = "西幻/外文译名"
    elif (jp_school_per_k + jp_suffix_per_k) >= 2.0:
        name_style = "日系现代/和风"
    elif western_name_per_k >= 1.8:
        name_style = "西幻/混合译名"
    else:
        name_style = "日系/通用"

    return {
        "sample_chars": total_chars,
        "dialogue_ratio": round(dialogue_ratio, 4),
        "pov_first_ratio": round(pov_first_ratio, 4),
        "pov": pov,
        "avg_sentence_len": round(avg_sent_len, 2),
        "short_para_ratio": round(short_para_ratio, 4),
        "excl_per_k": round(excl_per_k, 2),
        "quest_per_k": round(quest_per_k, 2),
        "ellipsis_per_k": round(ellipsis_per_k, 2),
        "dash_per_k": round(dash_per_k, 2),
        "western_name_per_k": round(western_name_per_k, 2),
        "jp_school_per_k": round(jp_school_per_k, 2),
        "jp_suffix_per_k": round(jp_suffix_per_k, 2),
        "noble_title_per_k": round(noble_title_per_k, 2),
        "cn_archaic_per_k": round(cn_archaic_per_k, 2),
        "female_self_per_k": round(female_self_per_k, 2),
        "trad_ratio": round(trad_ratio, 4),
        "name_style": name_style,
    }


def read_zip_slice(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int, skip_bytes: int = 0) -> bytes:
    """从 ZIP 条目顺序读取局部字节，避免解压整文件。"""
    with zf.open(info, "r") as f:
        if skip_bytes > 0:
            rem = skip_bytes
            while rem > 0:
                chunk = f.read(min(rem, 65536))
                if not chunk:
                    return b""
                rem -= len(chunk)
        return f.read(max_bytes)


def init_db(db_path: str) -> sqlite3.Connection:
    """初始化特征采样缓存 SQLite 数据库。"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        """
        CREATE TABLE works_raw (
            work_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
            encoding TEXT NOT NULL,
            author_hint TEXT,
            illustrator_hint TEXT,
            imprint_hint TEXT,
            sample_chars INTEGER NOT NULL,
            dialogue_ratio REAL NOT NULL,
            pov_first_ratio REAL NOT NULL,
            pov TEXT NOT NULL,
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
            female_self_per_k REAL NOT NULL,
            trad_ratio REAL NOT NULL,
            name_style TEXT NOT NULL,
            sample_text TEXT NOT NULL,
            opening_excerpt TEXT NOT NULL
        );

        CREATE TABLE work_files (
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_id INTEGER NOT NULL,
            zip_raw_filename TEXT NOT NULL,
            decoded_path TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            ext TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            sort_order INTEGER NOT NULL,
            FOREIGN KEY (work_id) REFERENCES works_raw(work_id)
        );
        CREATE INDEX idx_wf_work ON work_files(work_id);
        """
    )
    return conn


def main() -> None:
    zip_path = sys.argv[1] if len(sys.argv) > 1 else ZIP_DEFAULT_PATH
    out_root = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_ROOT_DEFAULT
    db_path = os.path.join(out_root, "metadata", "samples.db")

    t0 = time.time()
    print(f"[1/3] 扫描压缩包: {zip_path}")
    groups: Dict[Tuple[str, str], List[Tuple[zipfile.ZipInfo, str, str]]] = collections.defaultdict(list)
    meta_files = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            decoded = decode_zip_name(info)
            parts = decoded.split("/")
            top = parts[0]
            if top in ("!!!说明", "被版权内容"):
                meta_files.append((decoded, info.file_size))
                continue
            if top == "!!!因版权问题被屏蔽的小说":
                if len(parts) >= 3 and parts[1] == "!!未完结或无人跟进":
                    sub = parts[2]
                    if len(parts) > 3:
                        raw_title = sub
                        rel_path = "/".join(parts[3:])
                    else:
                        raw_title = os.path.splitext(sub)[0]
                        rel_path = sub
                    groups[("copyright_ongoing", raw_title)].append((info, decoded, rel_path))
                elif len(parts) >= 2:
                    sub = parts[1]
                    if len(parts) > 2:
                        raw_title = sub
                        rel_path = "/".join(parts[2:])
                    else:
                        raw_title = os.path.splitext(sub)[0]
                        rel_path = sub
                    groups[("copyright_done", raw_title)].append((info, decoded, rel_path))
            else:
                raw_title = top
                rel_path = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
                groups[("normal", raw_title)].append((info, decoded, rel_path))

        print(f"    共识别独立作品 {len(groups)} 部，辅助非小说文件 {len(meta_files)} 个。")
        conn = init_db(db_path)
        cur = conn.cursor()

        sorted_keys = sorted(groups.keys(), key=lambda x: (x[0], x[1]))
        enc_counter = collections.Counter()
        author_hits = 0
        imprint_hits = 0
        trad_works = 0
        total_txt_bytes_all = 0
        total_est_chars_all = 0

        print("[2/3] 流式采样正文与计算文体指标...")
        for idx, (src_group, raw_title) in enumerate(sorted_keys, 1):
            entries = groups[(src_group, raw_title)]
            entries.sort(key=lambda e: volume_sort_key(e[2]))

            primary_title, aliases = parse_title_and_aliases(raw_title)
            txt_entries = [
                e for e in entries
                if os.path.splitext(e[2])[1].lower() == ".txt"
                and os.path.basename(e[2]).lower() not in ("说明.txt", "readme.txt")
            ]
            # 若全被排除则退回所有 txt
            if not txt_entries:
                txt_entries = [e for e in entries if os.path.splitext(e[2])[1].lower() == ".txt"]

            total_bytes = sum(e[0].file_size for e in entries)
            txt_bytes = sum(e[0].file_size for e in txt_entries)
            non_txt_count = sum(1 for e in entries if os.path.splitext(e[2])[1].lower() != ".txt")
            vol_names = [os.path.splitext(os.path.basename(e[2]))[0] for e in txt_entries]

            # 选取代表性分卷进行多点采样（首卷 + 中间卷 + 末卷）
            sample_chunks: List[str] = []
            sample_raw_bytes = 0
            sample_decoded_chars = 0
            used_enc = "utf-8"
            head_meta: Dict[str, str] = {}

            if len(txt_entries) == 1:
                info0 = txt_entries[0][0]
                fsize = info0.file_size
                raw_a = read_zip_slice(zf, info0, min(54000, fsize), 0)
                t_a, used_enc = decode_text_bytes(raw_a, allow_truncate_tail=(fsize > 54000))
                head_meta = extract_head_metadata(t_a)
                sample_chunks.append(t_a)
                sample_raw_bytes += len(raw_a)
                sample_decoded_chars += len(NON_SPACE_RE.findall(t_a))
                # 单文件超过 500KB 时额外采一段中段，覆盖版权全集大文件
                if fsize > 500_000:
                    skip = min(int(fsize * 0.25), 400_000)
                    raw_b = read_zip_slice(zf, info0, 27000, skip)
                    t_b, _ = decode_text_bytes(raw_b, allow_truncate_tail=True)
                    sample_chunks.append(t_b)
                    sample_raw_bytes += len(raw_b)
                    sample_decoded_chars += len(NON_SPACE_RE.findall(t_b))
            elif len(txt_entries) == 2:
                for vi, cap in ((0, 48000), (1, 30000)):
                    inf = txt_entries[vi][0]
                    rb = read_zip_slice(zf, inf, min(cap, inf.file_size), 0)
                    tx, enc = decode_text_bytes(rb, allow_truncate_tail=(inf.file_size > cap))
                    if vi == 0:
                        used_enc = enc
                        head_meta = extract_head_metadata(tx)
                    sample_chunks.append(tx)
                    sample_raw_bytes += len(rb)
                    sample_decoded_chars += len(NON_SPACE_RE.findall(tx))
            elif len(txt_entries) >= 3:
                mid_idx = len(txt_entries) // 2
                picks = [(0, 45000), (mid_idx, 24000), (len(txt_entries) - 1, 21000)]
                for vi, cap in picks:
                    inf = txt_entries[vi][0]
                    rb = read_zip_slice(zf, inf, min(cap, inf.file_size), 0)
                    tx, enc = decode_text_bytes(rb, allow_truncate_tail=(inf.file_size > cap))
                    if vi == 0:
                        used_enc = enc
                        head_meta = extract_head_metadata(tx)
                    sample_chunks.append(tx)
                    sample_raw_bytes += len(rb)
                    sample_decoded_chars += len(NON_SPACE_RE.findall(tx))

            enc_counter[used_enc] += 1
            if "author" in head_meta:
                author_hits += 1
            if "imprint" in head_meta:
                imprint_hits += 1

            all_paras: List[str] = []
            cleaned_parts: List[str] = []
            for ch in sample_chunks:
                c_txt, c_paras = clean_novel_text(ch)
                if c_txt:
                    cleaned_parts.append(c_txt)
                    all_paras.extend(c_paras)

            full_clean = "\n".join(cleaned_parts)
            stylo = compute_stylometry(all_paras, full_clean)
            if stylo["trad_ratio"] > 0.35:
                trad_works += 1

            # 用真实采样非空白字符/字节比估算整部作品字数
            if sample_raw_bytes > 0 and sample_decoded_chars > 0:
                chars_per_byte = sample_decoded_chars / sample_raw_bytes
                est_total_chars = int(txt_bytes * chars_per_byte)
            else:
                est_total_chars = int(txt_bytes / 3.0)

            total_txt_bytes_all += txt_bytes
            total_est_chars_all += est_total_chars

            # 截断保存代表性文本（每段均衡取，上限 13,500 字符），供快速分类与词义探针使用
            if len(cleaned_parts) == 1:
                stored_sample = cleaned_parts[0][:13500]
            elif len(cleaned_parts) == 2:
                stored_sample = cleaned_parts[0][:8500] + "\n" + cleaned_parts[1][:5000]
            elif len(cleaned_parts) >= 3:
                stored_sample = (
                    cleaned_parts[0][:7000]
                    + "\n"
                    + cleaned_parts[1][:3500]
                    + "\n"
                    + cleaned_parts[2][:3000]
                )
            else:
                stored_sample = ""

            opening_excerpt = (cleaned_parts[0][:400].replace("\n", " ")) if cleaned_parts else ""

            cur.execute(
                """
                INSERT INTO works_raw (
                    source_group, raw_title, primary_title, aliases_json, volume_names_json,
                    file_count, txt_count, non_txt_count, total_bytes, txt_bytes, est_total_chars,
                    encoding, author_hint, illustrator_hint, imprint_hint,
                    sample_chars, dialogue_ratio, pov_first_ratio, pov, avg_sentence_len,
                    short_para_ratio, excl_per_k, quest_per_k, ellipsis_per_k, dash_per_k,
                    western_name_per_k, jp_school_per_k, jp_suffix_per_k, noble_title_per_k,
                    cn_archaic_per_k, female_self_per_k, trad_ratio, name_style,
                    sample_text, opening_excerpt
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    src_group,
                    raw_title,
                    primary_title,
                    json.dumps(aliases, ensure_ascii=False),
                    json.dumps(vol_names, ensure_ascii=False),
                    len(entries),
                    len(txt_entries),
                    non_txt_count,
                    total_bytes,
                    txt_bytes,
                    est_total_chars,
                    used_enc,
                    head_meta.get("author"),
                    head_meta.get("illustrator"),
                    head_meta.get("imprint"),
                    stylo["sample_chars"],
                    stylo["dialogue_ratio"],
                    stylo["pov_first_ratio"],
                    stylo["pov"],
                    stylo["avg_sentence_len"],
                    stylo["short_para_ratio"],
                    stylo["excl_per_k"],
                    stylo["quest_per_k"],
                    stylo["ellipsis_per_k"],
                    stylo["dash_per_k"],
                    stylo["western_name_per_k"],
                    stylo["jp_school_per_k"],
                    stylo["jp_suffix_per_k"],
                    stylo["noble_title_per_k"],
                    stylo["cn_archaic_per_k"],
                    stylo["female_self_per_k"],
                    stylo["trad_ratio"],
                    stylo["name_style"],
                    stored_sample,
                    opening_excerpt,
                ),
            )
            work_id = cur.lastrowid

            file_rows = [
                (
                    work_id,
                    inf.filename,
                    decoded,
                    rel_path,
                    os.path.splitext(rel_path)[1].lower(),
                    inf.file_size,
                    so,
                )
                for so, (inf, decoded, rel_path) in enumerate(entries, 1)
            ]
            cur.executemany(
                """
                INSERT INTO work_files (work_id, zip_raw_filename, decoded_path, rel_path, ext, file_size, sort_order)
                VALUES (?,?,?,?,?,?,?)
                """,
                file_rows,
            )

            if idx % 500 == 0 or idx == len(sorted_keys):
                conn.commit()
                elapsed = time.time() - t0
                print(f"    进度: {idx}/{len(sorted_keys)} ({elapsed:.1f}s)")

        conn.commit()
        conn.close()

    db_mb = os.path.getsize(db_path) / (1024 * 1024)
    print("[3/3] 采样完成！")
    print(f"    数据库: {db_path} ({db_mb:.1f} MB)")
    print(f"    总耗时: {time.time() - t0:.1f}s")
    print(f"    编码分布: {dict(enc_counter)}")
    print(f"    提取到作者线索: {author_hits} 部 | 出版社/文库线索: {imprint_hits} 部 | 偏繁体作品: {trad_works} 部")
    print(f"    TXT 总字节: {total_txt_bytes_all / (1024**3):.3f} GB | 估算总字数: {total_est_chars_all / 1e8:.2f} 亿字")


if __name__ == "__main__":
    main()
