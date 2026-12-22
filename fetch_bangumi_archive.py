# -*- coding: utf-8 -*-
"""
下载 Bangumi 官方开源 Archive 快照 (bangumi/Archive)，
仅流式提取全部书籍条目 (type == 1) 写入本地轻量数据库：
    ./data\metadata\bangumi_books.db
同时保存条目 id、日文名、中文名、别名、平台(小说/漫画/画集)、series 标记、
发售日、作者/文库/出版社、评分、投票数、1-10分分布、排名、收藏/抛弃数、读者标签。
"""

import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List

from common import OUTPUT_ROOT_DEFAULT

LATEST_URL = "https://raw.githubusercontent.com/bangumi/Archive/master/aux/latest.json"
UA = "lightnovel-kit/1.0 (https://github.com/UnknownGlyph/lightnovel-style-mcp)"

INFOBOX_LINE_RE = re.compile(r"^\|([^=＝{}\[\]]+)=([\s\S]*)$")
ALIAS_ITEM_RE = re.compile(r"\[(?:[^|\]]+\|)?([^\]]+)\]")


def parse_infobox(infobox: str) -> Dict[str, object]:
    """解析 Bangumi MediaWiki 风格 infobox，提取别名、作者、出版社、文库、册数等。"""
    aliases: List[str] = []
    author = ""
    publisher = ""
    imprint = ""
    if not infobox:
        return {"aliases": aliases, "author": author, "publisher": publisher, "imprint": imprint}

    lines = infobox.replace("\r\n", "\n").split("\n")
    in_alias_block = False
    for raw_line in lines:
        s = raw_line.strip()
        if not s:
            continue
        if in_alias_block:
            if s.startswith("}"):
                in_alias_block = False
                continue
            for m in ALIAS_ITEM_RE.finditer(s):
                val = m.group(1).strip()
                if val:
                    aliases.append(val)
            continue
        if s.startswith("|"):
            m = INFOBOX_LINE_RE.match(s)
            if not m:
                continue
            key = m.group(1).strip()
            val = m.group(2).strip()
            if key in ("别名", "別名"):
                if val.startswith("{"):
                    in_alias_block = True
                    for am in ALIAS_ITEM_RE.finditer(val):
                        av = am.group(1).strip()
                        if av:
                            aliases.append(av)
                elif val:
                    aliases.append(val)
            elif key in ("作者", "原作", "文") and not author:
                if not val.startswith("{"):
                    author = val[:40]
            elif key in ("出版社", "发行") and not publisher:
                if not val.startswith("{"):
                    publisher = val[:50]
            elif key in ("文库", "文庫", "连载杂志", "书系") and not imprint:
                if not val.startswith("{"):
                    imprint = val[:50]
    return {"aliases": aliases[:25], "author": author, "publisher": publisher, "imprint": imprint}


def download_file(url: str, dst: str, expected_size: int = 0) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and expected_size > 0 and os.path.getsize(dst) == expected_size:
        print(f"    已存在完整快照文件，跳过下载: {dst} ({expected_size/1024/1024:.1f} MB)")
        return
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    downloaded = 0
    last_log = t0
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fout:
        total = int(resp.headers.get("Content-Length", expected_size or 0))
        while True:
            chunk = resp.read(524288)
            if not chunk:
                break
            fout.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_log >= 4.0:
                speed = downloaded / max(now - t0, 0.1) / (1024 * 1024)
                pct = (downloaded * 100.0 / total) if total else 0.0
                print(f"    下载进度: {downloaded/1024/1024:.1f} / {total/1024/1024:.1f} MB ({pct:.1f}%, {speed:.1f} MB/s)", flush=True)
                last_log = now
    os.replace(tmp, dst)
    print(f"    下载完成: {downloaded/1024/1024:.1f} MB, 耗时 {time.time()-t0:.1f}s")


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    cache_dir = os.path.join(meta_dir, "bangumi_cache")
    db_path = os.path.join(meta_dir, "bangumi_books.db")

    print("[1/3] 获取 Bangumi Archive 最新快照元数据...")
    req = urllib.request.Request(LATEST_URL, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        latest = json.loads(r.read().decode("utf-8"))
    dl_url = latest["browser_download_url"]
    size = int(latest.get("size", 0))
    fname = latest.get("name") or os.path.basename(dl_url)
    created_at = latest.get("created_at", "")
    print(f"    快照: {fname} | 日期: {created_at} | 大小: {size/1024/1024:.1f} MB")

    zip_dst = os.path.join(cache_dir, fname)
    print("[2/3] 下载快照...")
    download_file(dl_url, zip_dst, expected_size=size)

    print("[3/3] 流式解析 subject.jsonlines，提取全部书籍 (type=1) 写入 bangumi_books.db...")
    t0 = time.time()
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executescript(
        """
        CREATE TABLE meta_info (k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE bgm_books (
            subject_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            name_cn TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            platform INTEGER NOT NULL,
            series INTEGER NOT NULL,
            nsfw INTEGER NOT NULL,
            date TEXT NOT NULL,
            author TEXT NOT NULL,
            publisher TEXT NOT NULL,
            imprint TEXT NOT NULL,
            score REAL NOT NULL,
            votes INTEGER NOT NULL,
            rank INTEGER NOT NULL,
            score_details_json TEXT NOT NULL,
            high_ratio REAL NOT NULL,
            low_ratio REAL NOT NULL,
            fav_wish INTEGER NOT NULL,
            fav_done INTEGER NOT NULL,
            fav_doing INTEGER NOT NULL,
            fav_on_hold INTEGER NOT NULL,
            fav_dropped INTEGER NOT NULL,
            fav_total INTEGER NOT NULL,
            drop_rate REAL NOT NULL,
            tags_json TEXT NOT NULL,
            is_novel_hint INTEGER NOT NULL
        );
        CREATE TABLE bgm_relations (
            subject_id INTEGER NOT NULL,
            related_id INTEGER NOT NULL,
            relation_type INTEGER NOT NULL
        );
        """
    )
    conn.execute("INSERT INTO meta_info VALUES ('archive_name', ?)", (fname,))
    conn.execute("INSERT INTO meta_info VALUES ('archive_created_at', ?)", (created_at,))

    total_lines = 0
    book_count = 0
    novel_count = 0
    batch = []

    # Bangumi 书籍 platform 枚举常见值: 1001=漫画, 1002=小说, 1003=画集, 0=其他
    platform_counter: Dict[int, int] = {}

    with zipfile.ZipFile(zip_dst, "r") as zf:
        names = zf.namelist()
        print("    压缩包条目:", names)
        subj_name = next((x for x in names if x.endswith("subject.jsonlines")), None)
        if not subj_name:
            raise RuntimeError(f"未找到 subject.jsonlines: {names}")

        with zf.open(subj_name, "r") as sf:
            for raw_line in sf:
                total_lines += 1
                obj = json.loads(raw_line)
                if obj.get("type") != 1:
                    continue
                book_count += 1
                plat = int(obj.get("platform") or 0)
                platform_counter[plat] = platform_counter.get(plat, 0) + 1

                ib = parse_infobox(obj.get("infobox") or "")
                sd = obj.get("score_details") or {}
                votes = sum(int(sd.get(str(k), 0)) for k in range(1, 11))
                high_v = sum(int(sd.get(str(k), 0)) for k in (8, 9, 10))
                low_v = sum(int(sd.get(str(k), 0)) for k in (1, 2, 3, 4))
                high_r = (high_v / votes) if votes > 0 else 0.0
                low_r = (low_v / votes) if votes > 0 else 0.0

                fav = obj.get("favorite") or {}
                fw = int(fav.get("wish", 0))
                fd = int(fav.get("done", 0))
                fdo = int(fav.get("doing", 0))
                fh = int(fav.get("on_hold", 0))
                fdr = int(fav.get("dropped", 0))
                ftot = fw + fd + fdo + fh + fdr
                active = fd + fdo + fdr
                drop_r = (fdr / active) if active >= 10 else 0.0

                raw_tags = obj.get("tags") or []
                top_tags = [[t.get("name", ""), int(t.get("count", 0))] for t in raw_tags[:18] if t.get("name")]
                tag_str = " ".join(t[0] for t in top_tags)
                is_novel = 1 if (
                    plat == 1002
                    or "轻小说" in tag_str
                    or "小说" in tag_str
                    or "轻文学" in tag_str
                    or "文库" in ib["imprint"]
                    or "文庫" in ib["imprint"]
                ) else 0
                if is_novel:
                    novel_count += 1

                batch.append((
                    int(obj["id"]),
                    obj.get("name") or "",
                    obj.get("name_cn") or "",
                    json.dumps(ib["aliases"], ensure_ascii=False),
                    plat,
                    1 if obj.get("series") else 0,
                    1 if obj.get("nsfw") else 0,
                    obj.get("date") or "",
                    ib["author"],
                    ib["publisher"],
                    ib["imprint"],
                    float(obj.get("score") or 0.0),
                    votes,
                    int(obj.get("rank") or 0),
                    json.dumps(sd, ensure_ascii=False),
                    round(high_r, 4),
                    round(low_r, 4),
                    fw, fd, fdo, fh, fdr, ftot,
                    round(drop_r, 4),
                    json.dumps(top_tags, ensure_ascii=False),
                    is_novel,
                ))
                if len(batch) >= 5000:
                    conn.executemany(
                        "INSERT INTO bgm_books VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
                    batch.clear()
        if batch:
            conn.executemany(
                "INSERT INTO bgm_books VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
            batch.clear()

        # 顺便保存书籍的系列/单行本关联 (subject-relations.jsonlines) 便于把单行本映射到系列主条目
        rel_name = next((x for x in names if x.endswith("subject-relations.jsonlines")), None)
        book_ids = {r[0] for r in conn.execute("SELECT subject_id FROM bgm_books").fetchall()}
        rel_cnt = 0
        if rel_name:
            rbatch = []
            with zf.open(rel_name, "r") as rf:
                for raw_line in rf:
                    ro = json.loads(raw_line)
                    sid = int(ro.get("subject_id", 0))
                    rid = int(ro.get("related_subject_id", 0))
                    rtype = int(ro.get("relation_type", 0))
                    # 1002=系列, 1003=单行本 (保留所有书籍间关键关联)
                    if rtype in (1002, 1003) and sid in book_ids and rid in book_ids:
                        rbatch.append((sid, rid, rtype))
                        rel_cnt += 1
                        if len(rbatch) >= 10000:
                            conn.executemany("INSERT INTO bgm_relations VALUES (?,?,?)", rbatch)
                            rbatch.clear()
            if rbatch:
                conn.executemany("INSERT INTO bgm_relations VALUES (?,?,?)", rbatch)

    conn.executescript(
        """
        CREATE INDEX idx_bgm_plat ON bgm_books(platform);
        CREATE INDEX idx_bgm_series ON bgm_books(series);
        CREATE INDEX idx_bgm_novel ON bgm_books(is_novel_hint);
        CREATE INDEX idx_bgm_votes ON bgm_books(votes DESC);
        CREATE INDEX idx_rel_sid ON bgm_relations(subject_id);
        """
    )
    conn.commit()
    conn.close()

    # 删除体积较大的完整 dump.zip 节省空间？保留在 bangumi_cache 供复查，或打印大小
    print(f"    解析完成 ({time.time()-t0:.1f}s)!")
    print(f"    全站总条目: {total_lines:,} | 书籍条目(type=1): {book_count:,} | 小说类线索: {novel_count:,} | 系列关联: {rel_cnt:,}")
    print(f"    platform 分布: {platform_counter}")
    print(f"    bangumi_books.db 大小: {os.path.getsize(db_path)/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
