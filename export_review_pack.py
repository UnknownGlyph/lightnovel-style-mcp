# -*- coding: utf-8 -*-
"""
生成人工审阅包（不修改现有分类与三套硬链接语料）：
- ./data\review\01_待重点审阅_边界候选.csv
- ./data\review\02_全量精华665_按分类排序.csv
- ./data\review\03_未匹配Bangumi_中长篇.csv
- ./data\review\review_panel.html  (离线单文件可视化审阅器，支持一键导出 overrides JSON)
"""

import csv
import json
import os
import sqlite3
import sys

from common import OUTPUT_ROOT_DEFAULT
from taxonomy import CATEGORIES

CAT_CHOICES = [(c["id"], c["folder"], c["short"]) for c in CATEGORIES]


def write_review_csv(path: str, rows: list) -> None:
    cols = [
        "人工_改档位(S/A/B/C)",
        "人工_改主分类(id)",
        "人工_备注",
        "审阅分组",
        "work_id",
        "quality_tier",
        "elite_subtype",
        "category_id",
        "category_name",
        "primary_title",
        "bgm_author",
        "bgm_score",
        "bgm_no_hate_score",
        "bgm_votes",
        "bgm_high_ratio_pct",
        "bgm_score_std",
        "bgm_drop_rate_pct",
        "bgm_rank",
        "craft_score",
        "mattr_500",
        "est_wan_chars",
        "txt_count",
        "official_edition",
        "confidence",
        "selection_reason",
        "bgm_url",
        "tags_text",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def build_html(items: list, out_path: str) -> None:
    cat_opts = json.dumps(CAT_CHOICES, ensure_ascii=False)
    data_json = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    html_str = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>轻小说分类与精华人工审阅器 (3,777 部)</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --line:#334155; --txt:#e2e8f0; --muted:#94a3b8; --acc:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif; background:var(--bg); color:var(--txt); font-size:13px; }}
  header {{ position:sticky; top:0; z-index:20; background:#0b1220ee; backdrop-filter:blur(8px); border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  h1 {{ font-size:15px; margin:0 12px 0 0; color:#fff; white-space:nowrap; }}
  input, select, button {{ background:var(--card); color:var(--txt); border:1px solid var(--line); border-radius:6px; padding:5px 8px; font-size:12px; }}
  button {{ cursor:pointer; }}
  button.primary {{ background:#0284c7; border-color:#0ea5e9; color:#fff; font-weight:600; }}
  button.primary:hover {{ background:#0369a1; }}
  button.warn {{ background:#92400e; border-color:#f59e0b; color:#fff; }}
  .stats {{ padding:6px 16px; background:#111b2e; border-bottom:1px solid var(--line); color:var(--muted); display:flex; gap:16px; flex-wrap:wrap; font-size:12px; }}
  .stats b {{ color:#fff; }}
  table {{ width:100%; border-collapse:collapse; }}
  th, td {{ border-bottom:1px solid #1f2d42; padding:6px 8px; text-align:left; vertical-align:middle; }}
  th {{ position:sticky; top:50px; background:#162033; color:#cbd5e1; font-weight:600; cursor:pointer; user-select:none; white-space:nowrap; }}
  tr:hover {{ background:#182438; }}
  tr.dirty {{ background:#1e293b; outline:1px solid #f59e0b66; }}
  .tier-btn {{ padding:2px 6px; margin-right:2px; border-radius:4px; font-weight:700; font-size:11px; opacity:.45; }}
  .tier-btn.active {{ opacity:1; color:#fff; }}
  .t-S.active {{ background:#b45309; border-color:#fbbf24; }}
  .t-A.active {{ background:#15803d; border-color:#4ade80; }}
  .t-B.active {{ background:#1d4ed8; border-color:#60a5fa; }}
  .t-C.active {{ background:#64748b; border-color:#cbd5e1; }}
  .badge {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; background:#0f172a; border:1px solid var(--line); color:#cbd5e1; white-space:nowrap; }}
  .b-A2 {{ border-color:#f59e0b; color:#fcd34d; }}
  .b-A3 {{ border-color:#a855f7; color:#d8b4fe; }}
  .b-A4 {{ border-color:#10b981; color:#6ee7b7; }}
  .b-S {{ border-color:#fbbf24; color:#fde68a; }}
  a {{ color:var(--acc); text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .pager {{ padding:12px 16px; display:flex; gap:10px; align-items:center; justify-content:center; }}
  .muted {{ color:var(--muted); font-size:11px; }}
  .title-cell {{ max-width:310px; }}
</style>
</head>
<body>
<header>
  <h1>轻小说人工审阅器</h1>
  <input id="q" placeholder="搜书名 / 作者 / 标签..." style="width:190px">
  <select id="fPreset">
    <option value="focus">重点边界 (推荐先看)</option>
    <option value="all">全部 3,777 部</option>
    <option value="elite">当前精华 (S+A)</option>
    <option value="rest">当前去精华 (B+C)</option>
    <option value="A2">仅 A2_争议高赞 (高争议高赞类)</option>
    <option value="A3">仅 A3_名家作者</option>
    <option value="A4">仅 A4/A5 文笔奖项与保底</option>
    <option value="hot_rest">去精华中高票 (≥60票)</option>
    <option value="craft_rest">去精华中高文笔 (craft≥24)</option>
    <option value="unmatched">未匹配 BGM 中长篇 (≥30万字)</option>
    <option value="dirty">仅看我已修改</option>
  </select>
  <select id="fCat"><option value="">全部分类 (12)</option></select>
  <select id="fSort">
    <option value="votes">按 BGM 票数↓</option>
    <option value="score">按 BGM 评分↓</option>
    <option value="std">按争议方差 std↓</option>
    <option value="high">按 8-10高赞人数↓</option>
    <option value="craft">按计算文笔分↓</option>
    <option value="chars">按字数↓</option>
    <option value="conf_asc">按分类置信度↑</option>
  </select>
  <button class="primary" onclick="exportElite()">导出 elite_overrides.json</button>
  <button class="primary" onclick="exportCat()">导出 manual_overrides.json</button>
  <button class="warn" onclick="clearChanges()">清空修改</button>
</header>
<div class="stats" id="statsBar"></div>
<table>
  <thead>
    <tr>
      <th>档位 (点击切换)</th>
      <th>原通道</th>
      <th>主分类 (可直接改)</th>
      <th>书名 / 开头摘要</th>
      <th>作者</th>
      <th>BGM分(去低)</th>
      <th>票数 / 8-10%</th>
      <th>方差std</th>
      <th>文笔 / MATTR</th>
      <th>万字(卷)</th>
      <th>置信度</th>
    </tr>
  </thead>
  <tbody id="tb"></tbody>
</table>
<div class="pager">
  <button onclick="prevPage()">上一页</button>
  <span id="pageInfo"></span>
  <button onclick="nextPage()">下一页</button>
</div>
<script>
const CATS = {cat_opts};
const DATA = {data_json};
const BY_ID = Object.fromEntries(DATA.map(d => [d.id, d]));
const STORE_KEY = 'ln_review_changes_v1';
let changes = JSON.parse(localStorage.getItem(STORE_KEY) || '{{"tier":{{}},"cat":{{}}}}');
let page = 1, pageSize = 80, filtered = [];

const fCat = document.getElementById('fCat');
CATS.forEach(([id, folder, short]) => {{
  const o = document.createElement('option');
  o.value = id; o.textContent = folder;
  fCat.appendChild(o);
}});

function saveChanges() {{ localStorage.setItem(STORE_KEY, JSON.stringify(changes)); }}
function curTier(d) {{ return changes.tier[d.pt] || d.t; }}
function curCat(d) {{ return changes.cat[d.pt] || d.cid; }}
function isDirty(d) {{ return Boolean(changes.tier[d.pt] || changes.cat[d.pt]); }}

function setTierById(id, nt) {{
  const d = BY_ID[id]; if (!d) return;
  if (nt === d.t) delete changes.tier[d.pt];
  else changes.tier[d.pt] = nt;
  saveChanges(); render();
}}
function setCatById(id, nc) {{
  const d = BY_ID[id]; if (!d) return;
  if (nc === d.cid) delete changes.cat[d.pt];
  else changes.cat[d.pt] = nc;
  saveChanges(); render();
}}
function clearChanges() {{
  if (!confirm('确认清空浏览器中暂存的全部审阅修改？')) return;
  changes = {{tier:{{}}, cat:{{}}}};
  saveChanges(); render();
}}

function applyFilter() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  const pr = document.getElementById('fPreset').value;
  const fc = document.getElementById('fCat').value;
  const fs = document.getElementById('fSort').value;

  filtered = DATA.filter(d => {{
    if (fc && curCat(d) !== fc) return false;
    if (q && !(d.pt.toLowerCase().includes(q) || d.au.toLowerCase().includes(q) || d.tg.toLowerCase().includes(q))) return false;
    const ct = curTier(d);
    if (pr === 'elite') return ct === 'S' || ct === 'A';
    if (pr === 'rest') return ct === 'B' || ct === 'C';
    if (pr === 'A2') return d.st === 'A2_争议高赞';
    if (pr === 'A3') return d.st === 'A3_名家作者';
    if (pr === 'A4') return d.st === 'A4_文笔奖项' || d.st === 'A5_赛道保底';
    if (pr === 'hot_rest') return d.el === 0 && d.v >= 60;
    if (pr === 'craft_rest') return d.el === 0 && d.cs >= 24 && d.v >= 15;
    if (pr === 'unmatched') return d.bid === 0 && d.wc >= 30;
    if (pr === 'dirty') return isDirty(d);
    if (pr === 'focus') {{
      return ['A2_争议高赞','A3_名家作者','A4_文笔奖项','A5_赛道保底'].includes(d.st)
          || (d.el === 0 && d.v >= 80)
          || (d.el === 0 && d.cs >= 25.0 && d.v >= 25)
          || (d.bid === 0 && d.wc >= 80);
    }}
    return true;
  }});

  filtered.sort((a,b) => {{
    if (fs === 'votes') return b.v - a.v || b.s - a.s;
    if (fs === 'score') return b.s - a.s || b.v - a.v;
    if (fs === 'std') return b.sd - a.sd || b.v - a.v;
    if (fs === 'high') return b.hc - a.hc || b.v - a.v;
    if (fs === 'craft') return b.cs - a.cs || b.m - a.m;
    if (fs === 'chars') return b.wc - a.wc;
    if (fs === 'conf_asc') return a.cf - b.cf || b.v - a.v;
    return 0;
  }});
  page = 1;
  render();
}}

function render() {{
  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  if (page > totalPages) page = totalPages;
  const slice = filtered.slice((page-1)*pageSize, page*pageSize);

  let eCnt = 0;
  DATA.forEach(d => {{ const t = curTier(d); if (t==='S'||t==='A') eCnt++; }});
  const tMod = Object.keys(changes.tier).length;
  const cMod = Object.keys(changes.cat).length;
  document.getElementById('statsBar').innerHTML =
    `<span>当前筛选: <b>${{filtered.length}}</b> 部</span>` +
    `<span>预计精华 (S+A): <b>${{eCnt}}</b> / ${{DATA.length}} (${{(eCnt*100/DATA.length).toFixed(1)}}%)</span>` +
    `<span>已改档位: <b style="color:#fbbf24">${{tMod}}</b></span>` +
    `<span>已改分类: <b style="color:#38bdf8">${{cMod}}</b></span>` +
    `<span class="muted">修改自动暂存在本地浏览器；导出 JSON 后运行 <code>python apply_review.py</code> 一键生效。</span>`;

  const catSelHtml = (id, curC) => {{
    let h = `<select onchange="setCatById(${{id}},this.value)">`;
    for (const [cid, , sh] of CATS) {{
      h += `<option value="${{cid}}"${{cid===curC?' selected':''}}>${{sh}}</option>`;
    }}
    return h + '</select>';
  }};

  const tb = document.getElementById('tb');
  tb.innerHTML = slice.map(d => {{
    const ct = curTier(d), cc = curCat(d), dirty = isDirty(d);
    const bCls = d.st.startsWith('S') ? 'b-S' : d.st.startsWith('A2') ? 'b-A2' : d.st.startsWith('A3') ? 'b-A3' : d.st.startsWith('A4') ? 'b-A4' : '';
    const bgmLink = d.bid ? `<a href="https://bgm.tv/subject/${{d.bid}}" target="_blank">${{esc(d.pt)}}</a>` : esc(d.pt);
    const btns = ['S','A','B','C'].map(x =>
      `<button class="tier-btn t-${{x}} ${{ct===x?'active':''}}" onclick="setTierById(${{d.id}},'${{x}}')">${{x}}</button>`
    ).join('');
    return `<tr class="${{dirty?'dirty':''}}">
      <td style="white-space:nowrap">${{btns}}</td>
      <td><span class="badge ${{bCls}}">${{esc(d.st)}}</span></td>
      <td>${{catSelHtml(d.id, cc)}}</td>
      <td class="title-cell"><div>${{bgmLink}}</div><div class="muted">${{esc(d.tg.slice(0,38))}}</div></td>
      <td class="muted">${{esc(d.au.slice(0,14))}}</td>
      <td style="white-space:nowrap">${{d.v ? `<b>${{d.s.toFixed(1)}}</b> <span class="muted">(${{d.nh.toFixed(1)}})</span>` : '<span class="muted">-</span>'}}</td>
      <td style="white-space:nowrap">${{d.v ? `${{d.v}} <span class="muted">(${{Math.round(d.hr*100)}}%/${{d.hc}})</span>` : '-'}}</td>
      <td>${{d.v ? d.sd.toFixed(2) : '-'}}</td>
      <td style="white-space:nowrap">${{d.cs.toFixed(1)}} <span class="muted">/ ${{d.m.toFixed(3)}}</span></td>
      <td style="white-space:nowrap">${{d.wc.toFixed(0)}}w <span class="muted">(${{d.vc}})</span></td>
      <td class="muted">${{d.cf.toFixed(2)}}</td>
    </tr>`;
  }}).join('');
  document.getElementById('pageInfo').textContent = `第 ${{page}} / ${{totalPages}} 页`;
}}

function esc(s) {{ return String(s||'').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}
function prevPage() {{ if (page>1) {{ page--; render(); window.scrollTo(0,0); }} }}
function nextPage() {{ page++; render(); window.scrollTo(0,0); }}

function dlJson(obj, name) {{
  const blob = new Blob([JSON.stringify(obj, null, 2)], {{type:'application/json;charset=utf-8'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click();
}}
function exportElite() {{
  const out = {{}};
  for (const [pt, t] of Object.entries(changes.tier)) {{
    out[pt] = {{tier: t, subtype: t + '_人工审阅', reason: '人工审阅覆写'}};
  }}
  dlJson(out, 'elite_overrides.json');
}}
function exportCat() {{
  const out = {{}};
  for (const [pt, cid] of Object.entries(changes.cat)) {{
    out[pt] = {{category: cid}};
  }}
  dlJson(out, 'manual_overrides_new.json');
}}

['q','fPreset','fCat','fSort'].forEach(id => {{
  document.getElementById(id).addEventListener(id==='q'?'input':'change', applyFilter);
}});
applyFilter();
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_str)


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    db_path = os.path.join(out_root, "metadata", "catalog.db")
    rev_dir = os.path.join(out_root, "review")
    os.makedirs(rev_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT w.work_id, w.primary_title, w.category_id, w.category_name, w.category_folder,
               w.txt_count, w.est_total_chars, w.confidence, w.tags_text,
               w.bgm_id, w.bgm_score, w.bgm_votes, w.bgm_rank, w.bgm_drop_rate, w.bgm_author,
               q.quality_tier, q.elite_subtype, q.is_elite, q.selection_reason,
               q.bgm_no_hate_score, q.bgm_score_std, q.bgm_high_count,
               q.craft_score, q.mattr_500, q.official_edition,
               COALESCE(m.bgm_high_ratio, 0.0) AS bgm_high_ratio,
               COALESCE(m.bgm_url, '') AS bgm_url
        FROM works w
        JOIN work_quality q ON w.work_id = q.work_id
        LEFT JOIN bgm_matches m ON w.work_id = m.work_id
        ORDER BY w.work_id
        """
    ).fetchall()
    conn.close()

    def to_csv_row(r, grp: str) -> dict:
        return {
            "人工_改档位(S/A/B/C)": "",
            "人工_改主分类(id)": "",
            "人工_备注": "",
            "审阅分组": grp,
            "work_id": r["work_id"],
            "quality_tier": r["quality_tier"],
            "elite_subtype": r["elite_subtype"],
            "category_id": r["category_id"],
            "category_name": r["category_name"],
            "primary_title": r["primary_title"],
            "bgm_author": r["bgm_author"],
            "bgm_score": r["bgm_score"] if r["bgm_votes"] else "",
            "bgm_no_hate_score": round(r["bgm_no_hate_score"], 2) if r["bgm_votes"] else "",
            "bgm_votes": r["bgm_votes"],
            "bgm_high_ratio_pct": round(r["bgm_high_ratio"] * 100, 1) if r["bgm_votes"] else "",
            "bgm_score_std": round(r["bgm_score_std"], 2) if r["bgm_votes"] else "",
            "bgm_drop_rate_pct": round(r["bgm_drop_rate"] * 100, 1) if r["bgm_votes"] else "",
            "bgm_rank": r["bgm_rank"] or "",
            "craft_score": r["craft_score"],
            "mattr_500": r["mattr_500"],
            "est_wan_chars": round(r["est_total_chars"] / 1e4, 1),
            "txt_count": r["txt_count"],
            "official_edition": r["official_edition"],
            "confidence": r["confidence"],
            "selection_reason": r["selection_reason"],
            "bgm_url": r["bgm_url"],
            "tags_text": r["tags_text"],
        }

    focus_rows = []
    elite_rows = []
    unmatched_rows = []
    html_items = []

    for r in rows:
        st = r["elite_subtype"]
        wc = r["est_total_chars"] / 1e4
        if st in ("A2_争议高赞", "A3_名家作者", "A4_文笔奖项", "A5_赛道保底"):
            focus_rows.append(to_csv_row(r, f"已捞回-{st}"))
        elif r["is_elite"] == 0 and r["bgm_votes"] >= 80:
            focus_rows.append(to_csv_row(r, "未入选-高票(≥80)"))
        elif r["is_elite"] == 0 and r["craft_score"] >= 25.0 and r["bgm_votes"] >= 25:
            focus_rows.append(to_csv_row(r, "未入选-高文笔(≥25)"))

        if r["is_elite"] == 1:
            elite_rows.append(to_csv_row(r, r["category_folder"]))
        if r["bgm_id"] == 0 and (wc >= 30.0 or r["txt_count"] >= 3):
            unmatched_rows.append(to_csv_row(r, "未匹配BGM中长篇"))

        html_items.append({
            "id": r["work_id"],
            "pt": r["primary_title"],
            "cid": r["category_id"],
            "t": r["quality_tier"],
            "st": st,
            "el": r["is_elite"],
            "bid": r["bgm_id"],
            "s": round(float(r["bgm_score"]), 2),
            "nh": round(float(r["bgm_no_hate_score"]), 2),
            "v": int(r["bgm_votes"]),
            "hr": round(float(r["bgm_high_ratio"]), 3),
            "hc": int(r["bgm_high_count"]),
            "sd": round(float(r["bgm_score_std"]), 2),
            "cs": round(float(r["craft_score"]), 1),
            "m": round(float(r["mattr_500"]), 3),
            "wc": round(wc, 1),
            "vc": int(r["txt_count"]),
            "cf": round(float(r["confidence"]), 2),
            "au": r["bgm_author"] or "",
            "tg": r["tags_text"] or "",
        })

    focus_rows.sort(key=lambda x: (x["审阅分组"], -int(x["bgm_votes"]), -float(x["craft_score"])))
    elite_rows.sort(key=lambda x: (x["审阅分组"], -int(x["bgm_votes"])))
    unmatched_rows.sort(key=lambda x: -float(x["est_wan_chars"]))

    p1 = os.path.join(rev_dir, "01_待重点审阅_边界候选.csv")
    p2 = os.path.join(rev_dir, "02_全量精华665_按分类排序.csv")
    p3 = os.path.join(rev_dir, "03_未匹配Bangumi_中长篇.csv")
    ph = os.path.join(rev_dir, "review_panel.html")
    write_review_csv(p1, focus_rows)
    write_review_csv(p2, elite_rows)
    write_review_csv(p3, unmatched_rows)
    build_html(html_items, ph)

    print(f"已生成审阅包: {rev_dir}")
    print(f"  01_待重点审阅_边界候选.csv : {len(focus_rows)} 部")
    print(f"  02_全量精华665_按分类排序.csv: {len(elite_rows)} 部")
    print(f"  03_未匹配Bangumi_中长篇.csv : {len(unmatched_rows)} 部")
    print(f"  review_panel.html          : {len(html_items)} 部 ({os.path.getsize(ph)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
