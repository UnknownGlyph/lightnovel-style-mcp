# -*- coding: utf-8 -*-
"""
多维度语义分析阶段 3：生成离线交互式「多视角语义分析与人工最终裁决工作台」及本地详报 (export_semantic_workbench.py)

产物：
- ./data\semantic\semantic_workbench.html  (100% 离线单文件交互式工作台，可导出 mcp_style_decision.json)
- ./data\semantic\semantic_report.md       (完整结构化 Markdown 语义分析与候选裁决方案详报)
"""

import json
import os
import sys
from typing import Dict, List

from common import OUTPUT_ROOT_DEFAULT

SLOT_LABELS = {
    "v": "动词 (v)",
    "a": "形容词 (a)",
    "n": "通用名词 (n)",
    "dc": "副词/连词 (d/c)",
    "oe": "拟声/叹词 (o/e)",
    "il": "成语/习语 (i/l)",
}
COL_LABELS = {
    "vn": "动宾搭配 (v+n)",
    "adv": "状动搭配 (a/d+v)",
    "an": "定名搭配 (a+n)",
}

# 5 套面向下一阶段 MCP 的候选裁决方案定义
CANDIDATE_SCHEMES = [
    {
        "id": "scheme_A_decoupled_matrix",
        "tag": "推荐 · 最抗循环",
        "title": "方案 A：「文风原型 × 题材语汇」正交解耦矩阵",
        "subtitle": "18 项跨赛道普适铁律（底线） + 7 大无监督文风原型（动态切换 9 项分叉参数） + 12 赛道词库/词向量",
        "fit": "希望一个 MCP 同时写好《Sample_Epic》《Sample_Youth》《Sample_Fast》等全流派，绝不拿单一模板抹杀个性。",
        "pros": [
            "完全遵循防循环交叉验证：只把 18 项三视角全一致指标作硬底线，9 项风格分叉全部交给所选原型动态切换。",
            "自带「同原型神作 vs 水文」纠偏参数（如写高能喜剧时强化景物呼吸停顿与句长起伏，写极速白描时强化长段锚点）。",
            "词库、句法搭配、100 维词向量严格按题材与原型分层检索，避免推理词污染异世界。",
        ],
        "cons": [
            "写作前需多选一个维度（题材 + 文风原型），MCP 配置项比单一方案略多。",
        ],
        "defaults": {
            "rule_mode": "universal_plus_archetype",
            "fork_policy": "by_archetype",
            "lexicon_scope": "within_genre_meta_plus_category",
            "blacklist_strictness": "balanced",
            "embedding_source": "elite_with_contrast",
            "opening_guidance": "soft_recommend",
            "enabled_archetypes": [5, 3, 1, 6, 0, 2, 4],
        },
    },
    {
        "id": "scheme_B_modern_commercial",
        "tag": "高张力现代青春流",
        "title": "方案 B：「高张力现代商业 / 青春内省流」",
        "subtitle": "锚定 A2 争议高赞（高争议高赞样本组）+ #1 第一人称心理内省 + #6 均衡群像 + #2 高能喜剧精华子集",
        "fit": "主打校园恋爱、青春心理拉扯、现代群像与轻智斗，看重现代轻小说读感、吐槽机锋、短台词节拍与角色鲜活度。",
        "pros": [
            "释放强句长起伏 (CV≥0.70)、长短骤切、明喻构式 (≥1.8/千字) 与超短台词节拍，读感明快不沉闷。",
            "允许适度拟声词、反问吐槽与自嘲缓冲语气，不被传统严肃文学标准压成“老干部腔”。",
            "同时严控标点刷屏、连环口水对话与廉价套话，兼顾商业爽感与高质感文笔。",
        ],
        "cons": [
            "偏第一人称与心理张力，若写宏大硬核史诗/冷峻群像战记会显得过于主观。",
        ],
        "defaults": {
            "rule_mode": "universal_plus_toptier_a2",
            "fork_policy": "modern_high_tension",
            "lexicon_scope": "within_genre_meta_plus_category",
            "blacklist_strictness": "balanced",
            "embedding_source": "elite_with_contrast",
            "opening_guidance": "prefer_monologue_or_action",
            "enabled_archetypes": [1, 6, 2, 4],
        },
    },
    {
        "id": "scheme_C_literary_epic",
        "tag": "BGM≥7.7 / 殿堂文学",
        "title": "方案 C：「殿堂共识 / 电影镜头与文学质感流」",
        "subtitle": "锚定 BGM≥7.7 S 级殿堂作 + #3 长句精密叙事 + #5 纯叙述散文 + #6 高密实词均衡流",
        "fit": "主打硬核奇幻、科幻机战、悬疑推理、文艺治愈或严肃群像，追求高信息熵、长段推演与电影级镜头余韵。",
        "pros": [
            "拉满物理信息熵 (≥49.6%)、MATTR (≥0.77)、实词/名词密度与 81-160 字扎实段落。",
            "严控对话占比 (20-26%)、感叹号 (≤2.3/千字) 与拟声词，强化 S→I 借景抒情与 E→I 设定内化。",
            "开篇优先引导「独白/内省切入」(精华率 29.9%) 或「景物/氛围切入」(BGM 均分 6.88)。",
        ],
        "cons": [
            "用于写搞笑日常/轻喜剧/快节奏爽文时节奏会偏慢、偏沉重。",
        ],
        "defaults": {
            "rule_mode": "universal_plus_toptier_s",
            "fork_policy": "literary_restrained",
            "lexicon_scope": "bgm_77_vs_62",
            "blacklist_strictness": "strict",
            "embedding_source": "elite_only",
            "opening_guidance": "prefer_monologue_or_scene",
            "enabled_archetypes": [5, 3, 1, 6],
        },
    },
    {
        "id": "scheme_D_negative_guard_only",
        "tag": "零风格绑架 · 纯去味",
        "title": "方案 D：「最小干预 · 纯负向避雷去味流」",
        "subtitle": "不设正向指标配额，只拦截跨 12 赛道实证的廉价网文套话、标点刷屏、碎段水文，并做语义近邻替换",
        "fit": "最担心 AI 被指标教条化写得生硬匠气，只想把“AI 味 + 廉价轻小说流水账味”精准剔除，保留全部创作自由。",
        "pros": [
            "循环论证风险绝对为零：不强迫 AI 凑任何正向指标，只消灭统计学跨 8-11 赛道确认的劣化模式。",
            "聚焦高回报痛点：拦截「非常抱歉 / 失去意识 / 眯起眼睛 / 难道说 / 急忙 / 顿时 / 不禁」等高频套话，并用精华词向量提供更具体/内敛的替换词。",
            "开发最轻量，对任何题材与个人文风几乎零副作用。",
        ],
        "cons": [
            "只托住下限、去劣质味，不会主动引导 AI 模仿某位名家或特定流派的节奏结构。",
        ],
        "defaults": {
            "rule_mode": "negative_guard_only",
            "fork_policy": "free",
            "lexicon_scope": "within_genre_meta",
            "blacklist_strictness": "strict",
            "embedding_source": "elite_with_contrast",
            "opening_guidance": "warn_bad_only",
            "enabled_archetypes": [5, 3, 1, 6, 0, 2, 4],
        },
    },
    {
        "id": "scheme_E_custom",
        "tag": "完全自主裁决",
        "title": "方案 E：「自定义组合裁决」",
        "subtitle": "在工作台各标签页逐条勾选 58 项指标、7 大原型、避雷黑名单与推荐白名单，生成你的个人专属规范",
        "fit": "你对某些具体指标（例如对话率、第一人称、感叹号容忍度或特定词搭配）已有明确直觉，想亲手定型最终规则。",
        "pros": [
            "100% 人工主导，每一条进入下一阶段 MCP 的规则与词条都由你亲自确认。",
            "支持从上述任意方案一键预填充，再做细粒度增删改。",
        ],
        "cons": [
            "需花 3-5 分钟在工作台各页签审阅勾选。",
        ],
        "defaults": {
            "rule_mode": "custom",
            "fork_policy": "by_archetype",
            "lexicon_scope": "within_genre_meta_plus_category",
            "blacklist_strictness": "balanced",
            "embedding_source": "elite_with_contrast",
            "opening_guidance": "soft_recommend",
            "enabled_archetypes": [5, 3, 1, 6, 0, 2, 4],
        },
    },
]


def build_workbench_html(summary: dict, out_path: str) -> None:
    """构建 100% 离线单文件交互式语义分析与人工最终裁决工作台。"""
    # 精简嵌入给前端的 JSON（保留全部 58 指标、7 原型+内部对照、24 NMF、16 词向量、马尔可夫、开篇钩子、跨赛道/全局/BGM77/12 赛道词库）
    payload = {
        "counts": summary["counts"],
        "pca_var_explained": summary["pca_var_explained"],
        "kmeans_silhouettes": summary["kmeans_silhouettes"],
        "metrics": summary["metric_cross_validation"],
        "archetypes": summary["style_archetypes"],
        "within_arch": summary["within_archetype_contrast"],
        "nmf": summary["nmf_topics"],
        "markov": summary["markov"],
        "opening_hooks": summary["opening_hooks"],
        "embeddings": summary["embedding_neighbors"],
        "pos_lexicon": summary["pos_lexicon"],
        "collocations": summary["collocations"],
        "categories": summary["categories"],
        "schemes": CANDIDATE_SCHEMES,
        "slot_labels": SLOT_LABELS,
        "col_labels": COL_LABELS,
    }
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # 防止 script 标签提前闭合
    data_json = data_json.replace("</", "<\\/")

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>轻小说多视角语义分析与人工最终裁决工作台 (3,777 部)</title>
<style>
  :root {{
    --bg:#0b1120; --panel:#111a2e; --card:#17223a; --line:#293956;
    --txt:#e2e8f0; --muted:#94a3b8; --acc:#38bdf8; --acc2:#818cf8;
    --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; --pink:#f472b6;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif; background:var(--bg); color:var(--txt); font-size:13px; line-height:1.5; }}
  header {{ position:sticky; top:0; z-index:40; background:#09101fee; backdrop-filter:blur(10px); border-bottom:1px solid var(--line); padding:10px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }}
  .brand {{ display:flex; align-items:center; gap:10px; }}
  .brand h1 {{ margin:0; font-size:16px; color:#fff; letter-spacing:.3px; }}
  .pill {{ font-size:11px; padding:2px 8px; border-radius:999px; background:#1e293b; border:1px solid var(--line); color:#cbd5e1; }}
  .pill.accent {{ border-color:#0284c7; color:#7dd3fc; background:#0c233a; }}
  .actions {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  button, select, input {{ background:var(--card); color:var(--txt); border:1px solid var(--line); border-radius:6px; padding:6px 10px; font-size:12px; }}
  button {{ cursor:pointer; transition:.15s; }}
  button:hover {{ border-color:var(--acc); }}
  button.primary {{ background:#0284c7; border-color:#38bdf8; color:#fff; font-weight:600; }}
  button.primary:hover {{ background:#0369a1; }}
  button.good {{ background:#15803d; border-color:#4ade80; color:#fff; font-weight:600; }}
  button.warn {{ background:#92400e; border-color:#f59e0b; color:#fff; }}
  nav.tabs {{ display:flex; gap:4px; padding:8px 18px 0; background:var(--panel); border-bottom:1px solid var(--line); flex-wrap:wrap; }}
  .tab-btn {{ background:transparent; border:1px solid transparent; border-bottom:none; border-radius:8px 8px 0 0; padding:8px 14px; color:var(--muted); font-weight:600; }}
  .tab-btn.active {{ background:var(--bg); border-color:var(--line); color:#fff; position:relative; top:1px; }}
  main {{ padding:16px 18px 48px; max-width:1540px; margin:0 auto; }}
  .pane {{ display:none; }}
  .pane.active {{ display:block; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ color:var(--muted); font-size:11px; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:#fff; margin:2px 0; }}
  .kpi .sub {{ font-size:11px; color:#94a3b8; }}
  .note-box {{ background:#0f1d36; border:1px solid #1e3a5f; border-left:4px solid var(--acc); border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:12px; color:#cbd5e1; }}
  .toolbar {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel); border-radius:10px; overflow:hidden; border:1px solid var(--line); }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #1d2b44; text-align:left; vertical-align:middle; }}
  th {{ background:#152036; color:#cbd5e1; font-size:12px; font-weight:600; white-space:nowrap; }}
  tr:hover td {{ background:#16233b; }}
  .v-badge {{ display:inline-block; padding:2px 7px; border-radius:5px; font-size:11px; font-weight:600; white-space:nowrap; }}
  .v-UNIVERSAL_铁律 {{ background:#052e16; border:1px solid #22c55e; color:#86efac; }}
  .v-TOP_TIER_顶尖进阶 {{ background:#172554; border:1px solid #3b82f6; color:#93c5fd; }}
  .v-STYLE_FORK_风格分叉 {{ background:#451a03; border:1px solid #f59e0b; color:#fcd34d; }}
  .v-CONFOUNDED_题材混淆 {{ background:#450a0a; border:1px solid #ef4444; color:#fca5a5; }}
  .v-MODERATE_温和相关 {{ background:#1e1b4b; border:1px solid #818cf8; color:#c7d2fe; }}
  .v-NEUTRAL_中性自由项 {{ background:#1e293b; border:1px solid #475569; color:#94a3b8; }}
  .num {{ font-variant-numeric:tabular-nums; text-align:right; white-space:nowrap; }}
  .pos {{ color:#4ade80; font-weight:600; }}
  .neg {{ color:#fb7185; font-weight:600; }}
  .zero {{ color:#94a3b8; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }}
  .grid-3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .card.selected {{ border-color:var(--acc); box-shadow:0 0 0 1px var(--acc) inset; background:#12213d; }}
  .card h3 {{ margin:0 0 6px; font-size:14px; color:#fff; display:flex; align-items:center; justify-content:space-between; gap:8px; }}
  .bar-wrap {{ height:7px; background:#0f172a; border-radius:4px; overflow:hidden; margin-top:3px; }}
  .bar-fill {{ height:100%; border-radius:4px; }}
  .chip {{ display:inline-flex; align-items:center; gap:5px; padding:3px 8px; margin:3px; border-radius:6px; font-size:12px; background:var(--card); border:1px solid var(--line); cursor:pointer; user-select:none; }}
  .chip:hover {{ border-color:var(--acc); }}
  .chip.wl {{ background:#06371e; border-color:#22c55e; color:#bbf7d0; }}
  .chip.bl {{ background:#450a0a; border-color:#ef4444; color:#fecaca; }}
  .chip .z {{ font-size:10px; color:var(--muted); }}
  .scheme-card {{ cursor:pointer; transition:.15s; display:flex; flex-direction:column; gap:8px; }}
  .scheme-card:hover {{ border-color:var(--acc); }}
  .scheme-card ul {{ margin:4px 0 0 16px; padding:0; font-size:12px; color:#cbd5e1; }}
  .scheme-card li {{ margin-bottom:3px; }}
  .matrix-tbl td, .matrix-tbl th {{ text-align:center; padding:6px; font-size:12px; }}
  .heat {{ border-radius:4px; padding:2px 5px; display:inline-block; min-width:46px; }}
  .sub-title {{ font-size:14px; font-weight:700; color:#fff; margin:18px 0 8px; border-left:3px solid var(--acc); padding-left:8px; }}
  .dec-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; margin-top:12px; }}
  .dec-item {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }}
  .dec-item label {{ display:block; font-weight:600; color:#fff; margin-bottom:6px; font-size:12px; }}
  .dec-item select, .dec-item textarea {{ width:100%; }}
  pre.json-preview {{ background:#070c17; border:1px solid var(--line); border-radius:8px; padding:12px; max-height:340px; overflow:auto; font-size:11px; color:#93c5fd; }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>轻小说多视角语义分析与人工最终裁决工作台</h1>
    <span class="pill accent" id="hdrCounts"></span>
    <span class="pill" id="hdrDecisionStatus"></span>
  </div>
  <div class="actions">
    <button class="good" id="btnGoDecision">前往最终裁决面板</button>
    <button class="primary" id="btnExportJson">导出 mcp_style_decision.json</button>
    <button class="warn" id="btnReset">恢复默认</button>
  </div>
</header>

<nav class="tabs" id="tabBar">
  <button class="tab-btn active" data-tab="t_cv">1. 防循环指标交叉验证 (58项)</button>
  <button class="tab-btn" data-tab="t_arch">2. 7大无监督文风原型 &amp; 内部神作对照</button>
  <button class="tab-btn" data-tab="t_lex">3. 词性分槽词库 &amp; 句法强搭配</button>
  <button class="tab-btn" data-tab="t_sem">4. 24维NMF语义场 / 词向量 / 转移与开篇</button>
  <button class="tab-btn" data-tab="t_decide">5. 多套候选方案 &amp; 人工最终裁决</button>
</nav>

<main>
  <!-- TAB 1: 防循环指标交叉验证 -->
  <section class="pane active" id="t_cv">
    <div class="kpi-row" id="kpiRow"></div>
    <div class="note-box">
      <b>防循环论证说明：</b>每项语言学指标同时接受 4 个独立视角检验——① 宏观三套（精华 665 vs 去精华 3,112 vs 整体 3,777）；② <b>12 赛道内控制题材 Stratified Meta-d</b>（防止推理/青春占比差异冒充文笔）；③ <b>BGM≥7.7 顶尖神作 vs &lt;6.2 平庸作</b>；④ <b>A2 争议高赞样本组 vs C 低分平庸作</b>。只有 4 视角全一致才判为「UNIVERSAL 铁律」；凡方向对立的均标注「STYLE_FORK 风格分叉」，绝不一刀切！你可以勾选每条指标是否纳入下一阶段 MCP 质检。
    </div>
    <div class="toolbar">
      <select id="cvVerdict">
        <option value="">全部判决分类 (58)</option>
        <option value="UNIVERSAL_铁律">仅 UNIVERSAL_铁律 (18)</option>
        <option value="TOP_TIER_顶尖进阶">仅 TOP_TIER_顶尖进阶 (11)</option>
        <option value="STYLE_FORK_风格分叉">仅 STYLE_FORK_风格分叉 (9)</option>
        <option value="MODERATE_温和相关">仅 MODERATE_温和相关 (6)</option>
        <option value="NEUTRAL_中性自由项">仅 NEUTRAL_中性自由项 (14)</option>
      </select>
      <select id="cvGroup"><option value="">全部语言学维度</option></select>
      <input id="cvSearch" placeholder="搜索指标名..." style="width:180px">
      <button id="btnSelectUniv">只勾选 18 项普适铁律</button>
      <button id="btnSelectUnivTop">勾选 铁律 + 顶尖进阶 (29)</button>
      <button id="btnClearMetrics">清空指标勾选</button>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:42px">纳入</th>
          <th>防循环判决</th>
          <th>维度</th>
          <th>指标名称</th>
          <th class="num">精华(665)</th>
          <th class="num">去精(3112)</th>
          <th class="num">整体(3777)</th>
          <th class="num">全局 d</th>
          <th class="num">同赛道 Meta-d</th>
          <th>12赛道同向</th>
          <th class="num">BGM≥7.7 vs &lt;6.2</th>
          <th class="num">A2(高争议高赞样本) vs C</th>
          <th class="num">S殿堂 / A2 / C均值</th>
        </tr>
      </thead>
      <tbody id="cvTbody"></tbody>
    </table>
  </section>

  <!-- TAB 2: 7 大无监督文风原型 -->
  <section class="pane" id="t_arch">
    <div class="note-box">
      <b>完全无监督发现（零 Bangumi 分数、零题材词参与）：</b>仅基于 35 维纯语言学形式特征做 RobustScale + PCA(12维解释 71.6% 方差) + K-Means(k=7)，自然聚出 7 大日轻文风原型，事后投射 Bangumi 评分与代表作验证。右侧同步展示<b>「同原型内部：神作 vs 同原型平庸作」</b>的 Top 区分度——破解“某些流派均分低就不能写”的误区！点击卡片复选框决定未来 MCP 支持哪些原型。
    </div>
    <div class="grid-2" id="archGrid"></div>
  </section>

  <!-- TAB 3: 6 词性分槽词库 & 3 类句法搭配 -->
  <section class="pane" id="t_lex">
    <div class="note-box">
      <b>去题材混淆词库：</b>默认展示 <b>「跨 12 赛道控制题材后的 Stouffer Meta-Z 纯文笔词库」</b>（括号内数字为该词在 12 个赛道中同向胜出的赛道数），彻底剥离异世界/校园题材占比混淆！你也可以切换查看全局、BGM≥7.7 极限对照或任意单个赛道。<b>单击词条</b>可在「默认 → 纳入推荐白名单(绿) → 纳入避雷黑名单(红)」间循环切换，直接写入最终裁决 JSON！
    </div>
    <div class="toolbar">
      <label style="color:var(--muted)">对照视角：</label>
      <select id="lexScope">
        <option value="within_genre_meta">跨12赛道控制题材纯文笔 (推荐 · 去题材混淆)</option>
        <option value="global">全局三套对照 (精华 vs 去精)</option>
        <option value="bgm_77_vs_62">极限口碑对照 (BGM≥7.7 vs &lt;6.2)</option>
      </select>
      <select id="lexCat" style="display:none"></select>
      <button id="btnToggleCatMode">切换查看 12 赛道内部词库</button>
      <button id="btnAutoSeedLists">一键预载跨赛道高频避雷黑名单 (Top 35)</button>
      <span class="pill" id="lexPickCount"></span>
    </div>
    <div class="sub-title">6 大词性分槽对照（已剔除人名/地名/专名，单书截断 cap=6）</div>
    <div class="grid-2" id="posGrid"></div>
    <div class="sub-title">3 类句法强搭配对照（动宾 v+n / 状动 a·d+v / 定名 a+n，单书截断 cap=3）</div>
    <div class="grid-3" id="colGrid"></div>
  </section>

  <!-- TAB 4: NMF 语义场 / 词向量 / 马尔可夫 / 开篇钩子 -->
  <section class="pane" id="t_sem">
    <div class="sub-title">视角 3B：100 维轻小说专属 PPMI-SVD 双语料词向量近邻对照（同一概念：精华怎么写 vs 去精华怎么写）</div>
    <div class="grid-2" id="embGrid"></div>

    <div class="sub-title">视角 4：话语 5 态 (D对话 / A动作 / I心理 / S景物 / E设定) 5×5 马尔可夫转移矩阵 &amp; 开篇前 800 字钩子</div>
    <div class="toolbar">
      <label style="color:var(--muted)">矩阵范围：</label>
      <select id="mkScope"><option value="global">全局视角对比 (S殿堂 / A2高争议高赞样本 / 精华 / 去精)</option></select>
    </div>
    <div class="grid-2" id="mkGrid"></div>

    <div class="sub-title">开篇前 800 字黄金钩子胜率统计</div>
    <table>
      <thead><tr><th>开篇起手模式</th><th class="num">全库占比</th><th class="num">精华占比</th><th class="num">去精占比</th><th class="num">精华命中率</th><th class="num">BGM 均分(≥15票)</th><th class="num">样本数</th></tr></thead>
      <tbody id="hookTbody"></tbody>
    </table>

    <div class="sub-title">视角 3A：完全无监督 24 维 NMF 语义场（零词典、零 Bangumi 发现；注意 T18 暴露台版“著”用字差异，已标注防误用）</div>
    <table>
      <thead><tr><th>Topic</th><th class="num">精华富集 Lift</th><th class="num">主导精华率</th><th class="num">主导BGM均分</th><th>核心语义词 (Top 10)</th><th>主导代表作</th></tr></thead>
      <tbody id="nmfTbody"></tbody>
    </table>
  </section>

  <!-- TAB 5: 多套候选方案 & 人工最终裁决 -->
  <section class="pane" id="t_decide">
    <div class="note-box">
      <b>人工最终裁决台：</b>请先从以下 <b>5 套候选写作范式方案</b> 中点选一套作为基线（会自动预填右侧细粒度参数，也可切换为「方案 E」完全自定义），再审阅 7 个关键决策点，点击右上角或下方按钮导出 <code>mcp_style_decision.json</code>。将导出文件发回或存入 <code>./data\semantic\mcp_style_decision.json</code>，下一阶段我将严格按你的裁决构建轻小说写作 MCP Server！
    </div>
    <div class="grid-3" id="schemeGrid"></div>

    <div class="sub-title">细粒度人工裁决开关（可覆盖上方方案任意一项）</div>
    <div class="dec-grid">
      <div class="dec-item">
        <label>1. 核心质检强度（规则引擎定位）</label>
        <select id="d_rule_mode">
          <option value="universal_plus_archetype">18 项普适铁律 + 按文风原型动态阈值 (推荐)</option>
          <option value="universal_plus_toptier_a2">铁律 + 顶尖进阶（偏向 A2 现代高张力/高争议高赞样本）</option>
          <option value="universal_plus_toptier_s">铁律 + 顶尖进阶（偏向 S 级殿堂文学）</option>
          <option value="negative_guard_only">纯负向避雷去味（零正向指标约束）</option>
          <option value="custom">仅使用我在 Tab 1 手动勾选的指标</option>
        </select>
      </div>
      <div class="dec-item">
        <label>2. 9 项「风格分叉指标」处理策略（第一人称/动名比/拟声词等）</label>
        <select id="d_fork_policy">
          <option value="by_archetype">按所选无监督文风原型动态切换（绝不一刀切）</option>
          <option value="modern_high_tension">统一偏现代高张力（允许第一人称、短促节拍与轻拟声）</option>
          <option value="literary_restrained">统一偏文学克制（高名词实词、低拟声、偏冷静镜头）</option>
          <option value="free">完全放开，MCP 不对这 9 项发警告</option>
        </select>
      </div>
      <div class="dec-item">
        <label>3. 词库与搭配检索口径</label>
        <select id="d_lexicon_scope">
          <option value="within_genre_meta_plus_category">跨赛道纯文笔基线 + 当前所写赛道专属词库（推荐）</option>
          <option value="within_genre_meta">仅跨 12 赛道通用纯文笔词库</option>
          <option value="bgm_77_vs_62">仅 BGM≥7.7 顶尖神作极限对照词库</option>
          <option value="global">全局精华 vs 去精华词库</option>
        </select>
      </div>
      <div class="dec-item">
        <label>4. 负向廉价套话黑名单严格度</label>
        <select id="d_blacklist_strictness">
          <option value="balanced">平衡（高密度出现才提示改写，避免误伤剧情刚需）</option>
          <option value="strict">严格（单章出现即高亮标红并给出精华替换建议）</option>
          <option value="soft">宽松（仅在审稿报告中汇总提醒，不打断写作）</option>
        </select>
      </div>
      <div class="dec-item">
        <label>5. 100 维词向量近邻联想源</label>
        <select id="d_embedding_source">
          <option value="elite_with_contrast">同时返回精华推荐近邻 + 标出应避开的去精华陈词（推荐）</option>
          <option value="elite_only">仅从 665 部精华专属词向量联想</option>
          <option value="all_corpus">全库 3,777 部通用词向量联想</option>
        </select>
      </div>
      <div class="dec-item">
        <label>6. 开篇前 800 字钩子引导策略</label>
        <select id="d_opening_guidance">
          <option value="soft_recommend">软提示：推荐独白/动作/景物，对无铺垫对话与纯设定百科预警</option>
          <option value="prefer_monologue_or_action">强引导「独白/内省」与「动作直入」</option>
          <option value="prefer_monologue_or_scene">强引导「独白/内省」与「景物/氛围」</option>
          <option value="warn_bad_only">仅在落入纯设定百科/空洞对话开局时警告</option>
        </select>
      </div>
      <div class="dec-item">
        <label>7. 阶段三 MCP Server 首选技术栈</label>
        <select id="d_mcp_runtime">
          <option value="python_fastmcp">Python (FastMCP + 直接读取 SQLite/NPZ 毫秒级响应，推荐)</option>
          <option value="node_ts">Node.js / TypeScript MCP SDK</option>
        </select>
      </div>
      <div class="dec-item" style="grid-column:1 / -1">
        <label>8. 人工裁决备注（补充你的偏好、特别想模仿的作品、或明确不想管的规则）</label>
        <textarea id="d_notes" rows="3" placeholder="例如：我想重点写类似《Sample_Youth_A》的青春群像，偶尔也会写《Sample_Epic_A》那种悬疑奇幻；不要限制对话中的语气词，但正文旁白要严禁廉价水词..."></textarea>
      </div>
    </div>

    <div class="sub-title">实时裁决配置预览（将导出为 mcp_style_decision.json）</div>
    <div class="toolbar">
      <button class="primary" id="btnExportJson2">导出 mcp_style_decision.json</button>
      <button id="btnCopyJson">复制 JSON 到剪贴板</button>
      <span class="pill" id="copyHint"></span>
    </div>
    <pre class="json-preview" id="jsonPreview"></pre>
  </section>
</main>

<script>
const D = {data_json};

// 应用状态
const state = {{
  schemeId: D.schemes[0].id,
  selectedMetrics: new Set(D.metrics.filter(m => m.verdict === "UNIVERSAL_铁律").map(m => m.key)),
  enabledArchetypes: new Set(D.archetypes.map(a => a.archetype_id)),
  whitelist: new Set(),
  blacklist: new Set(),
  lexCatMode: false,
  config: {{ ...D.schemes[0].defaults, mcp_runtime: "python_fastmcp", notes: "" }},
}};

// 预置跨 12 赛道 Top 避雷黑名单（方便用户一键加载或修改）
const DEFAULT_SEED_BLACKLIST = [
  "急忙","再次","不禁","此时","果然","不仅","顿时","快点","而且",
  "难道说","太好了","没想到","对不起","没关系","突如其来","真不愧是",
  "非常+抱歉","身穿+白色","完成+任务","集中+精神","完全+感受","眯起+眼睛",
  "丰满+胸部","充满+魅力","一般+常识","轻轻+摇头","似乎+变得","不断+增加",
  "巨大","丰满","凛然","厉害","不愧","呵呵","没事","浮现"
];
DEFAULT_SEED_BLACKLIST.forEach(w => state.blacklist.add(w));

function fmtD(v) {{
  const cls = v > 0.04 ? "pos" : (v < -0.04 ? "neg" : "zero");
  const s = (v >= 0 ? "+" : "") + v.toFixed(2);
  return `<span class="${{cls}}">${{s}}</span>`;
}}

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function updateHeaderAndPreview() {{
  document.getElementById("hdrCounts").textContent =
    `全库 ${{D.counts.all}} 部 ｜ 精华 ${{D.counts.elite}} ｜ 去精 ${{D.counts.rest}}`;
  const sc = D.schemes.find(x => x.id === state.schemeId);
  document.getElementById("hdrDecisionStatus").textContent =
    `当前基线：${{sc ? sc.tag : "自定义"}} ｜ 指标 ${{state.selectedMetrics.size}} 项 ｜ 原型 ${{state.enabledArchetypes.size}}/7 ｜ 白${{state.whitelist.size}}/黑${{state.blacklist.size}}`;
  document.getElementById("lexPickCount").textContent =
    `已选推荐白名单：${{state.whitelist.size}} 词 ｜ 已选避雷黑名单：${{state.blacklist.size}} 词`;

  const outObj = buildDecisionObject();
  document.getElementById("jsonPreview").textContent = JSON.stringify(outObj, null, 2);
}}

function buildDecisionObject() {{
  const sc = D.schemes.find(x => x.id === state.schemeId);
  const archNames = D.archetypes
    .filter(a => state.enabledArchetypes.has(a.archetype_id))
    .map(a => ({{ id: a.archetype_id, name: a.name, avg_bgm: a.avg_bgm_score_v15 }}));
  const metricRules = D.metrics
    .filter(m => state.selectedMetrics.has(m.key))
    .map(m => ({{
      key: m.key,
      label: m.label,
      verdict: m.verdict,
      direction: m.meta_d_within_genre >= 0 ? "higher" : "lower",
      elite_target: m.elite,
      rest_baseline: m.rest,
      meta_d: m.meta_d_within_genre,
    }}));
  return {{
    schema_version: "1.0",
    decided_at: new Date().toISOString(),
    selected_scheme_id: state.schemeId,
    selected_scheme_title: sc ? sc.title : "自定义",
    settings: {{
      rule_mode: document.getElementById("d_rule_mode").value,
      fork_policy: document.getElementById("d_fork_policy").value,
      lexicon_scope: document.getElementById("d_lexicon_scope").value,
      blacklist_strictness: document.getElementById("d_blacklist_strictness").value,
      embedding_source: document.getElementById("d_embedding_source").value,
      opening_guidance: document.getElementById("d_opening_guidance").value,
      mcp_runtime: document.getElementById("d_mcp_runtime").value,
    }},
    enabled_archetypes: archNames,
    selected_metrics_count: metricRules.length,
    selected_metrics: metricRules,
    custom_whitelist: Array.from(state.whitelist),
    custom_blacklist: Array.from(state.blacklist),
    user_notes: document.getElementById("d_notes").value.trim(),
  }};
}}

// ---------- TAB 1: CV TABLE ----------
function initCV() {{
  const counts = {{}};
  D.metrics.forEach(m => counts[m.verdict] = (counts[m.verdict] || 0) + 1);
  const kpis = [
    ["普适黄金铁律 (UNIVERSAL)", counts["UNIVERSAL_铁律"] || 0, "4视角全一致 · 跨≥9赛道同向"],
    ["顶尖进阶指标 (TOP_TIER)", counts["TOP_TIER_顶尖进阶"] || 0, "BGM≥7.7与A2高争议高赞类共同领先"],
    ["风格分叉项 (STYLE_FORK)", counts["STYLE_FORK_风格分叉"] || 0, "强作流派间方向对立 · 严禁一刀切"],
    ["无监督纯形式原型", D.archetypes.length + " 大流派", `PCA12解释方差 ${{(D.pca_var_explained*100).toFixed(1)}}%`],
    ["专属轻小说词向量", "3 套 × 100维", "全库 8500 / 精华 6000 / 去精 7500 词"],
  ];
  document.getElementById("kpiRow").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="lbl">${{k[0]}}</div><div class="val">${{k[1]}}</div><div class="sub">${{k[2]}}</div></div>`
  ).join("");

  const groups = Array.from(new Set(D.metrics.map(m => m.group)));
  const gSel = document.getElementById("cvGroup");
  groups.forEach(g => {{
    const o = document.createElement("option");
    o.value = g; o.textContent = g;
    gSel.appendChild(o);
  }});
  renderCV();
}}

function renderCV() {{
  const fv = document.getElementById("cvVerdict").value;
  const fg = document.getElementById("cvGroup").value;
  const fq = document.getElementById("cvSearch").value.trim().toLowerCase();
  const order = {{"UNIVERSAL_铁律":0,"TOP_TIER_顶尖进阶":1,"STYLE_FORK_风格分叉":2,"CONFOUNDED_题材混淆":3,"MODERATE_温和相关":4,"NEUTRAL_中性自由项":5}};
  const rows = D.metrics
    .filter(m => (!fv || m.verdict === fv) && (!fg || m.group === fg) && (!fq || m.label.toLowerCase().includes(fq) || m.key.toLowerCase().includes(fq)))
    .sort((a,b) => (order[a.verdict] - order[b.verdict]) || (Math.abs(b.meta_d_within_genre) - Math.abs(a.meta_d_within_genre)));

  const tb = document.getElementById("cvTbody");
  tb.innerHTML = rows.map(m => {{
    const checked = state.selectedMetrics.has(m.key) ? "checked" : "";
    const sm = m.sub_means;
    return `<tr>
      <td><input type="checkbox" class="m-chk" data-key="${{esc(m.key)}}" ${{checked}}></td>
      <td><span class="v-badge v-${{esc(m.verdict)}}">${{esc(m.verdict)}}</span></td>
      <td style="color:var(--muted)">${{esc(m.group)}}</td>
      <td><b>${{esc(m.label)}}</b> <span style="color:#64748b;font-size:11px">${{esc(m.key)}}</span></td>
      <td class="num">${{m.elite.toFixed(2)}}</td>
      <td class="num">${{m.rest.toFixed(2)}}</td>
      <td class="num">${{m.all.toFixed(2)}}</td>
      <td class="num">${{fmtD(m.global_d)}}</td>
      <td class="num">${{fmtD(m.meta_d_within_genre)}}</td>
      <td>${{esc(m.wins_of_12)}}</td>
      <td class="num">${{fmtD(m.d_bgm_77_vs_62)}}</td>
      <td class="num">${{fmtD(m.d_a2_vs_c)}}</td>
      <td class="num" style="font-size:11px;color:#cbd5e1">${{sm["S_殿堂共识"].toFixed(1)}} / ${{sm["A2_争议高赞"].toFixed(1)}} / ${{sm["C_低口碑平庸"].toFixed(1)}}</td>
    </tr>`;
  }}).join("");

  tb.querySelectorAll(".m-chk").forEach(el => {{
    el.addEventListener("change", () => {{
      const k = el.dataset.key;
      if (el.checked) state.selectedMetrics.add(k); else state.selectedMetrics.delete(k);
      updateHeaderAndPreview();
    }});
  }});
}}

// ---------- TAB 2: 7 ARCHETYPES ----------
function renderArchetypes() {{
  const innerById = {{}};
  D.within_arch.forEach(w => innerById[w.archetype_id] = w);
  const grid = document.getElementById("archGrid");
  grid.innerHTML = D.archetypes.map(a => {{
    const on = state.enabledArchetypes.has(a.archetype_id);
    const km = a.key_means;
    const iw = innerById[a.archetype_id];
    const sepHtml = iw ? iw.top_separators.slice(0,5).map(x =>
      `<div style="display:flex;justify-content:space-between;font-size:11px;padding:2px 0;border-bottom:1px dashed #1f2d45">
        <span>${{esc(x.label)}}</span>
        <span>精 <b>${{x.elite}}</b> vs 去 ${{x.rest}} (${{fmtD(x.d)}})</span>
      </div>`
    ).join("") : "";
    const cats = a.top_categories.map(c => `${{c[0]}}(${{c[1]}})`).join(" · ");
    return `<div class="card ${{on ? 'selected' : ''}}">
      <h3>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer">
          <input type="checkbox" class="arch-chk" data-aid="${{a.archetype_id}}" ${{on ? 'checked' : ''}}>
          <span>[#${{a.archetype_id}}] ${{esc(a.name)}}</span>
        </label>
        <span class="pill accent">BGM ${{a.avg_bgm_score_v15.toFixed(2)}} ｜ 精华率 ${{a.elite_rate_pct}}%</span>
      </h3>
      <div style="font-size:11px;color:var(--muted);margin-bottom:6px">
        共 <b>${{a.work_count}}</b> 部 (${{a.share_pct}}%) · 精华 <b>${{a.elite_count}}</b> 部 (S=${{a.s_count}}, A2高争议高赞类=${{a.a2_controversy_count}}) ｜ 主要赛道：${{esc(cats)}}
      </div>
      <div style="font-size:12px;color:#93c5fd;margin-bottom:8px">特征指纹：${{esc(a.feature_signature)}}</div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;background:#0e1729;padding:8px;border-radius:6px;font-size:11px;margin-bottom:8px">
        <div>对话占比<br><b>${{km.dialogue_pct}}%</b></div>
        <div>第一人称<br><b>${{km.pov1_pct}}%</b></div>
        <div>均句长/起伏<br><b>${{km.sent_mean}}字 / ${{km.sent_cv}}</b></div>
        <div>物理熵/MATTR<br><b>${{km.zlib_pct}}% / ${{km.mattr}}</b></div>
        <div>感叹/省略(/千)<br><b>${{km.excl_per_k}} / ${{km.ellipsis_per_k}}</b></div>
        <div>心理态 I<br><b>${{km.state_I}}%</b></div>
        <div>景物态 S<br><b>${{km.state_S}}%</b></div>
        <div>设定态 E<br><b>${{km.state_E}}%</b></div>
      </div>
      <div style="font-size:11px;color:#cbd5e1;margin-bottom:8px"><b>知名代表作：</b>${{esc(a.representatives.join("、"))}}</div>
      <div style="background:#0c1424;border:1px solid #1e2d48;border-radius:6px;padding:7px 9px">
        <div style="font-size:11px;font-weight:700;color:#fcd34d;margin-bottom:4px">同原型内部「神作 vs 水文」Top 5 分水岭（防循环关键证据）</div>
        ${{sepHtml}}
      </div>
    </div>`;
  }}).join("");

  grid.querySelectorAll(".arch-chk").forEach(el => {{
    el.addEventListener("change", () => {{
      const aid = Number(el.dataset.aid);
      if (el.checked) state.enabledArchetypes.add(aid); else state.enabledArchetypes.delete(aid);
      renderArchetypes();
      updateHeaderAndPreview();
    }});
  }});
}}

// ---------- TAB 3: LEXICON & COLLOCATIONS ----------
function initLexicon() {{
  const cSel = document.getElementById("lexCat");
  D.categories.forEach(c => {{
    const o = document.createElement("option");
    o.value = c.category_id; o.textContent = `${{c.folder}} - ${{c.name}}`;
    cSel.appendChild(o);
  }});
  renderLexicon();
}}

function renderChip(item, isMeta) {{
  const w = item[0], z = item[1], c5 = item[4];
  const cls = state.whitelist.has(w) ? "wl" : (state.blacklist.has(w) ? "bl" : "");
  const metaTag = isMeta ? `${{c5}}类` : `df:${{c5}}`;
  return `<span class="chip ${{cls}}" data-word="${{esc(w)}}">${{esc(w)}} <span class="z">${{z > 0 ? '+' : ''}}${{z.toFixed(1)}} · ${{metaTag}}</span></span>`;
}}

function renderLexicon() {{
  const scopeSel = document.getElementById("lexScope").value;
  const catId = document.getElementById("lexCat").value;
  const isMeta = !state.lexCatMode && scopeSel === "within_genre_meta";
  const posObj = state.lexCatMode ? D.pos_lexicon.per_category[catId] : D.pos_lexicon[scopeSel];
  const colObj = state.lexCatMode ? D.collocations.per_category[catId] : D.collocations[scopeSel];

  document.getElementById("posGrid").innerHTML = Object.keys(D.slot_labels).map(sn => {{
    const p = posObj[sn] || {{elite:[], rest:[]}};
    return `<div class="card">
      <h3><span>${{esc(D.slot_labels[sn])}}</span><span class="pill">单击词条标记 白/黑名单</span></h3>
      <div style="margin-bottom:6px"><span style="font-size:11px;color:#4ade80;font-weight:700">▲ 精华高倾向：</span><div>${{p.elite.slice(0,22).map(x => renderChip(x, isMeta)).join("")}}</div></div>
      <div><span style="font-size:11px;color:#fb7185;font-weight:700">▼ 去精华高倾向（避雷候选）：</span><div>${{p.rest.slice(0,22).map(x => renderChip(x, isMeta)).join("")}}</div></div>
    </div>`;
  }}).join("");

  document.getElementById("colGrid").innerHTML = Object.keys(D.col_labels).map(cn => {{
    const p = colObj[cn] || {{elite:[], rest:[]}};
    return `<div class="card">
      <h3><span>${{esc(D.col_labels[cn])}}</span></h3>
      <div style="margin-bottom:6px"><span style="font-size:11px;color:#4ade80;font-weight:700">▲ 精华偏好搭配：</span><div>${{p.elite.slice(0,18).map(x => renderChip(x, isMeta)).join("")}}</div></div>
      <div><span style="font-size:11px;color:#fb7185;font-weight:700">▼ 去精华高频套话：</span><div>${{p.rest.slice(0,18).map(x => renderChip(x, isMeta)).join("")}}</div></div>
    </div>`;
  }}).join("");

  document.querySelectorAll("#t_lex .chip").forEach(el => {{
    el.addEventListener("click", () => {{
      const w = el.dataset.word;
      if (!state.whitelist.has(w) && !state.blacklist.has(w)) {{
        state.whitelist.add(w);
      }} else if (state.whitelist.has(w)) {{
        state.whitelist.delete(w);
        state.blacklist.add(w);
      }} else {{
        state.blacklist.delete(w);
      }}
      renderLexicon();
      updateHeaderAndPreview();
    }});
  }});
}}

// ---------- TAB 4: EMBEDDINGS, MARKOV, HOOKS, NMF ----------
function initSemTab() {{
  // 16 concept embeddings
  document.getElementById("embGrid").innerHTML = Object.entries(D.embeddings).map(([concept, obj]) => {{
    const eSet = new Set(obj.elite.map(x => x[0]));
    const rSet = new Set(obj.rest.map(x => x[0]));
    const fmtList = (arr, otherSet, hiColor) => arr.slice(0,10).map(([w, sim]) => {{
      const uniq = !otherSet.has(w);
      return `<span class="pill" style="margin:2px;${{uniq ? 'border-color:'+hiColor+';color:#fff;' : ''}}">${{esc(w)}} <span style="color:var(--muted)">${{sim.toFixed(2)}}</span></span>`;
    }}).join("");
    return `<div class="card">
      <h3><span>概念词：【${{esc(concept)}}】</span><span class="pill">高亮边框 = 该语料独有语义偏移</span></h3>
      <div style="margin-bottom:6px"><span style="font-size:11px;color:#4ade80;font-weight:700">精华近邻：</span>${{fmtList(obj.elite, rSet, "#22c55e")}}</div>
      <div><span style="font-size:11px;color:#fb7185;font-weight:700">去精近邻：</span>${{fmtList(obj.rest, eSet, "#f43f5e")}}</div>
    </div>`;
  }}).join("");

  // Markov scope select
  const mkSel = document.getElementById("mkScope");
  D.categories.forEach(c => {{
    const o = document.createElement("option");
    o.value = c.category_id; o.textContent = `赛道内部：${{c.name}}`;
    mkSel.appendChild(o);
  }});
  renderMarkov();

  // Opening hooks
  document.getElementById("hookTbody").innerHTML = D.opening_hooks.map(o =>
    `<tr>
      <td><b>${{esc(o.hook)}}</b></td>
      <td class="num">${{o.all_pct.toFixed(1)}}%</td>
      <td class="num">${{o.elite_pct.toFixed(1)}}%</td>
      <td class="num">${{o.rest_pct.toFixed(1)}}%</td>
      <td class="num"><span class="${{o.elite_rate_pct >= 20 ? 'pos' : (o.elite_rate_pct <= 14 ? 'neg' : '')}}">${{o.elite_rate_pct.toFixed(1)}}%</span></td>
      <td class="num">${{o.avg_bgm_score_v15.toFixed(2)}}</td>
      <td class="num">${{o.all_cnt}}</td>
    </tr>`
  ).join("");

  // 24 NMF topics
  document.getElementById("nmfTbody").innerHTML = D.nmf.map(t => {{
    const isTwNoise = t.top_words.slice(0,4).some(w => w.includes("著"));
    const warnTag = isTwNoise ? ' <span class="v-badge v-STYLE_FORK_风格分叉">台版“著”用字差异 · 仅作防混淆警示</span>' : "";
    return `<tr>
      <td><b>T${{String(t.topic_id).padStart(2,"0")}}</b>${{warnTag}}</td>
      <td class="num">${{fmtD(t.elite_lift_pct / 100)}} <span style="font-size:11px;color:var(--muted)">(${{t.elite_lift_pct > 0 ? '+' : ''}}${{t.elite_lift_pct.toFixed(1)}}%)</span></td>
      <td class="num">${{t.dom_elite_rate_pct.toFixed(1)}}%</td>
      <td class="num">${{t.dom_avg_bgm.toFixed(2)}}</td>
      <td>${{esc(t.top_words.slice(0,10).join("、"))}}</td>
      <td style="font-size:11px;color:var(--muted)">${{esc(t.representatives.slice(0,3).join(" / "))}}</td>
    </tr>`;
  }}).join("");
}}

function renderMarkov() {{
  const sc = document.getElementById("mkScope").value;
  const states = ["D对话","A动作","I心理","S景物","E设定"];
  const panels = sc === "global"
    ? [["S 殿堂共识", D.markov.global["S_殿堂共识"]], ["A2 争议高赞(高争议高赞样本等)", D.markov.global["A2_争议高赞"]], ["精华 (665部)", D.markov.global.elite], ["去精华 (3,112部)", D.markov.global.rest]]
    : [["本赛道 · 精华", D.markov.per_category[sc].elite], ["本赛道 · 去精华", D.markov.per_category[sc].rest]];

  document.getElementById("mkGrid").innerHTML = panels.map(([title, mat]) => {{
    const rows = mat.map((r, ri) =>
      `<tr><th>${{states[ri]}}</th>` + r.map(p => {{
        const pct = (p * 100).toFixed(1);
        const alpha = Math.min(0.75, Math.pow(p, 0.7));
        return `<td><span class="heat" style="background:rgba(56,189,248,${{alpha.toFixed(2)}})">${{pct}}%</span></td>`;
      }}).join("") + `</tr>`
    ).join("");
    return `<div class="card"><h3>${{esc(title)}}</h3>
      <table class="matrix-tbl"><thead><tr><th>当前 \\ 下一段</th>${{states.map(s => `<th>${{s}}</th>`).join("")}}</tr></thead><tbody>${{rows}}</tbody></table>
    </div>`;
  }}).join("");
}}

// ---------- TAB 5: SCHEMES & FINAL DECISION ----------
function applyScheme(sid) {{
  state.schemeId = sid;
  const sc = D.schemes.find(x => x.id === sid);
  if (sc && sid !== "scheme_E_custom") {{
    const df = sc.defaults;
    document.getElementById("d_rule_mode").value = df.rule_mode;
    document.getElementById("d_fork_policy").value = df.fork_policy;
    document.getElementById("d_lexicon_scope").value = df.lexicon_scope;
    document.getElementById("d_blacklist_strictness").value = df.blacklist_strictness;
    document.getElementById("d_embedding_source").value = df.embedding_source;
    document.getElementById("d_opening_guidance").value = df.opening_guidance;
    state.enabledArchetypes = new Set(df.enabled_archetypes);

    if (sid === "scheme_D_negative_guard_only") {{
      state.selectedMetrics = new Set(["excl_per_k","ellipsis_per_k","punct_spam_per_k","para_short_share","dialogue_ratio"]);
    }} else if (sid === "scheme_B_modern_commercial" || sid === "scheme_C_literary_epic") {{
      state.selectedMetrics = new Set(D.metrics.filter(m => m.verdict === "UNIVERSAL_铁律" || m.verdict === "TOP_TIER_顶尖进阶").map(m => m.key));
    }} else {{
      state.selectedMetrics = new Set(D.metrics.filter(m => m.verdict === "UNIVERSAL_铁律").map(m => m.key));
    }}
    renderCV();
    renderArchetypes();
  }}
  renderSchemes();
  updateHeaderAndPreview();
}}

function renderSchemes() {{
  document.getElementById("schemeGrid").innerHTML = D.schemes.map(sc => {{
    const active = sc.id === state.schemeId;
    return `<div class="card scheme-card ${{active ? 'selected' : ''}}" data-sid="${{esc(sc.id)}}">
      <h3><span>${{esc(sc.title)}}</span><span class="pill accent">${{esc(sc.tag)}}</span></h3>
      <div style="font-size:12px;color:#93c5fd">${{esc(sc.subtitle)}}</div>
      <div style="font-size:12px;color:#cbd5e1"><b>适用场景：</b>${{esc(sc.fit)}}</div>
      <div><b style="font-size:11px;color:#4ade80">核心优势：</b><ul>${{sc.pros.map(p => `<li>${{esc(p)}}</li>`).join("")}}</ul></div>
      <div><b style="font-size:11px;color:#fbbf24">权衡代价：</b><ul>${{sc.cons.map(c => `<li>${{esc(c)}}</li>`).join("")}}</ul></div>
      <div style="margin-top:auto;padding-top:6px"><button class="${{active ? 'good' : 'primary'}}" style="width:100%">${{active ? '✓ 当前已选中此方案作为基线' : '选用此方案作为裁决基线'}}</button></div>
    </div>`;
  }}).join("");

  document.querySelectorAll(".scheme-card").forEach(el => {{
    el.addEventListener("click", () => applyScheme(el.dataset.sid));
  }});
}}

function downloadJson() {{
  const blob = new Blob([JSON.stringify(buildDecisionObject(), null, 2)], {{ type: "application/json;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "mcp_style_decision.json";
  a.click();
  URL.revokeObjectURL(url);
}}

// ---------- EVENTS ----------
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  }});
}});
document.getElementById("btnGoDecision").addEventListener("click", () => {{
  document.querySelector('.tab-btn[data-tab="t_decide"]').click();
}});
document.getElementById("btnExportJson").addEventListener("click", downloadJson);
document.getElementById("btnExportJson2").addEventListener("click", downloadJson);
document.getElementById("btnCopyJson").addEventListener("click", () => {{
  navigator.clipboard.writeText(JSON.stringify(buildDecisionObject(), null, 2)).then(() => {{
    document.getElementById("copyHint").textContent = "已复制到剪贴板！";
  }});
}});
document.getElementById("btnReset").addEventListener("click", () => {{
  state.whitelist.clear();
  state.blacklist = new Set(DEFAULT_SEED_BLACKLIST);
  document.getElementById("d_notes").value = "";
  applyScheme(D.schemes[0].id);
  renderLexicon();
}});
document.getElementById("cvVerdict").addEventListener("change", renderCV);
document.getElementById("cvGroup").addEventListener("change", renderCV);
document.getElementById("cvSearch").addEventListener("input", renderCV);
document.getElementById("btnSelectUniv").addEventListener("click", () => {{
  state.selectedMetrics = new Set(D.metrics.filter(m => m.verdict === "UNIVERSAL_铁律").map(m => m.key));
  renderCV(); updateHeaderAndPreview();
}});
document.getElementById("btnSelectUnivTop").addEventListener("click", () => {{
  state.selectedMetrics = new Set(D.metrics.filter(m => m.verdict === "UNIVERSAL_铁律" || m.verdict === "TOP_TIER_顶尖进阶").map(m => m.key));
  renderCV(); updateHeaderAndPreview();
}});
document.getElementById("btnClearMetrics").addEventListener("click", () => {{
  state.selectedMetrics.clear(); renderCV(); updateHeaderAndPreview();
}});
document.getElementById("lexScope").addEventListener("change", () => {{
  state.lexCatMode = false;
  document.getElementById("lexCat").style.display = "none";
  renderLexicon();
}});
document.getElementById("lexCat").addEventListener("change", renderLexicon);
document.getElementById("btnToggleCatMode").addEventListener("click", () => {{
  state.lexCatMode = !state.lexCatMode;
  document.getElementById("lexCat").style.display = state.lexCatMode ? "inline-block" : "none";
  renderLexicon();
}});
document.getElementById("btnAutoSeedLists").addEventListener("click", () => {{
  DEFAULT_SEED_BLACKLIST.forEach(w => {{ state.whitelist.delete(w); state.blacklist.add(w); }});
  renderLexicon(); updateHeaderAndPreview();
}});
document.getElementById("mkScope").addEventListener("change", renderMarkov);
["d_rule_mode","d_fork_policy","d_lexicon_scope","d_blacklist_strictness","d_embedding_source","d_opening_guidance","d_mcp_runtime","d_notes"]
  .forEach(id => document.getElementById(id).addEventListener("input", updateHeaderAndPreview));

// 初始化
initCV();
renderArchetypes();
initLexicon();
initSemTab();
renderSchemes();
updateHeaderAndPreview();
</script>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)


def build_markdown_report(summary: dict, out_path: str) -> None:
    """生成完整本地 Markdown 多视角语义分析与裁决方案详报。"""
    lines: List[str] = []
    cnt = summary["counts"]
    lines.append("# 本地轻小说语料库多维度防循环语义分析与人工最终裁决详报\n")
    lines.append(
        f"> 分析对象：全量 **{cnt['all']:,}** 部独立轻小说（**精华 `elite` {cnt['elite']:,}** 部 / **去精华 `rest` {cnt['rest']:,}** 部 / **整体 `all` {cnt['all']:,}** 部）。  \n"
        "> 外部基准：纯 Bangumi 五通道零循环偏差分层（含 S 殿堂、A1 稳定高分、A2 争议高赞、A3 名家作者、A4 文笔奖项），全程零文本指标自证循环。\n"
    )

    lines.append("## 一、防循环论证设计：4 大正交分析视角\n")
    lines.append(
        "1. **视角 1（外部锚点宏观三套）**：精华 (`elite`) vs 去精华 (`rest`) vs 整体 (`all`)。\n"
        "2. **视角 2（控制题材 Stratified Meta-d + 极限/争议双独立对照）**：在 12 个赛道内部各自计算 Cohen's d 后加权汇总，同时与 `BGM≥7.7 vs <6.2` 及 `A2 争议高赞样本组 vs C 真低分平庸` 四方交叉验证，自动划分 `UNIVERSAL_铁律`、`TOP_TIER_顶尖进阶`、`STYLE_FORK_风格分叉`、`MODERATE`、`NEUTRAL`。\n"
        "3. **视角 3（完全无监督发现，零 Bangumi/零题材词参与）**：24 维 NMF 语义场 + 三套 100 维 PPMI-SVD 轻小说专属词向量 + 35 维纯语言学形式 PCA+K-Means 7 大文风原型聚类 + 同原型内部「神作 vs 水文」对照。\n"
        "4. **视角 4（语言实操层）**：跨 12 赛道控制题材后的 Stouffer Meta-Z 6 大词性分槽词库与 3 类句法强搭配、话语 5 态 `5×5` 马尔可夫状态转移矩阵、开篇前 800 字钩子胜率。\n"
    )

    lines.append("## 二、58 项语言学指标防循环交叉验证结果\n")
    for vtag, title in [
        ("UNIVERSAL_铁律", "2.1 普适黄金铁律（18 项 · 四视角全一致，跨 ≥9/12 赛道同向）"),
        ("TOP_TIER_顶尖进阶", "2.2 顶尖进阶特征（11 项 · BGM≥7.7 神作与 A2 高争议高赞类共同领先平庸作）"),
        ("STYLE_FORK_风格分叉", "2.3 风格分叉项（9 项 · 不同强作流派方向对立，严禁一刀切！）"),
    ]:
        sub = [m for m in summary["metric_cross_validation"] if m["verdict"] == vtag]
        sub.sort(key=lambda x: abs(x["meta_d_within_genre"]) + abs(x["d_bgm_77_vs_62"]), reverse=True)
        lines.append(f"### {title}\n")
        lines.append("| 指标 | 精华 | 去精 | 整体 | 全局 d | 同赛道 Meta-d | 12赛道同向 | BGM≥7.7 vs <6.2 | A2(高争议高赞样本) vs C | S / A2 / C |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for m in sub:
            sm = m["sub_means"]
            lines.append(
                f"| {m['label']} | {m['elite']:.2f} | {m['rest']:.2f} | {m['all']:.2f} | "
                f"{m['global_d']:+.2f} | **{m['meta_d_within_genre']:+.2f}** | {m['wins_of_12']} | "
                f"{m['d_bgm_77_vs_62']:+.2f} | {m['d_a2_vs_c']:+.2f} | "
                f"{sm['S_殿堂共识']:.1f} / {sm['A2_争议高赞']:.1f} / {sm['C_低口碑平庸']:.1f} |"
            )
        lines.append("")

    lines.append("## 三、完全无监督 7 大纯文风原型 & 同原型内部「神作 vs 水文」分水岭\n")
    inner_map = {w["archetype_id"]: w for w in summary["within_archetype_contrast"]}
    lines.append("| ID | 原型名称 | 作品数 | 精华率 | BGM 均分 | 对话% | 第一人称% | 均句长 | 信息熵% | 同原型神作 Top 2 区分度 | 知名代表作 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for a in summary["style_archetypes"]:
        km = a["key_means"]
        iw = inner_map[a["archetype_id"]]
        top2 = "；".join(f"{x['label']}({x['d']:+.2f})" for x in iw["top_separators"][:2])
        reps = "、".join(a["representatives"][:4])
        lines.append(
            f"| #{a['archetype_id']} | **{a['name']}** | {a['work_count']} | {a['elite_rate_pct']:.1f}% | "
            f"**{a['avg_bgm_score_v15']:.2f}** | {km['dialogue_pct']}% | {km['pov1_pct']}% | {km['sent_mean']} | "
            f"{km['zlib_pct']}% | {top2} | {reps} |"
        )
    lines.append("")

    lines.append("## 四、跨 12 赛道控制题材后的纯文笔词库与句法强搭配（去题材混淆）\n")
    lines.append("### 4.1 6 大词性分槽（括号为 12 赛道同向胜出数）\n")
    lines.append("| 词性槽 | 精华高倾向 Top 12 | 去精华高倾向 Top 12（避雷候选） |")
    lines.append("|---|---|---|")
    for sn, lbl in SLOT_LABELS.items():
        ep = "、".join(f"{x[0]}({x[4]}类)" for x in summary["pos_lexicon"]["within_genre_meta"][sn]["elite"][:12])
        rp = "、".join(f"{x[0]}({x[4]}类)" for x in summary["pos_lexicon"]["within_genre_meta"][sn]["rest"][:12])
        lines.append(f"| **{lbl}** | {ep} | {rp} |")
    lines.append("")

    lines.append("### 4.2 3 类句法强搭配（动宾 / 状动 / 定名）\n")
    lines.append("| 搭配类型 | 精华偏好搭配 Top 10 | 去精华廉价套话搭配 Top 10（避雷候选） |")
    lines.append("|---|---|---|")
    for cn, lbl in COL_LABELS.items():
        ep = "、".join(f"`{x[0]}`({x[4]}类)" for x in summary["collocations"]["within_genre_meta"][cn]["elite"][:10])
        rp = "、".join(f"`{x[0]}`({x[4]}类)" for x in summary["collocations"]["within_genre_meta"][cn]["rest"][:10])
        lines.append(f"| **{lbl}** | {ep} | {rp} |")
    lines.append("")

    lines.append("## 五、100 维轻小说专属词向量近邻偏移（精华 vs 去精华）\n")
    lines.append("| 核心写作概念 | 精华词向量 Top 8 近邻 | 去精华词向量 Top 8 近邻 |")
    lines.append("|---|---|---|")
    for pc, obj in summary["embedding_neighbors"].items():
        el = "、".join(f"{w}" for w, _ in obj["elite"][:8])
        re_ = "、".join(f"{w}" for w, _ in obj["rest"][:8])
        lines.append(f"| **{pc}** | {el} | {re_} |")
    lines.append("")

    lines.append("## 六、话语 5 态 5×5 状态转移与开篇前 800 字钩子\n")
    lines.append("### 6.1 关键转移节拍对比（S 殿堂 / A2 高争议高赞类 / 精华 / 去精）\n")
    mk = summary["markov"]["global"]
    pairs = [
        ("A → I（动作切入心理内省）", 1, 2),
        ("I → I（心理内省连贯展开）", 2, 2),
        ("I → D（心理急切跳回对话）", 2, 0),
        ("A → D（动作急切跳回对话）", 1, 0),
        ("S → I（景物氛围升华心理·借景抒情）", 3, 2),
        ("E → I（设定说明融合个人体悟）", 4, 2),
    ]
    lines.append("| 转移路径 | S 殿堂共识 | A2 争议高赞 | 精华 (665) | 去精华 (3,112) |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl, r, c in pairs:
        lines.append(
            f"| {lbl} | {mk['S_殿堂共识'][r][c]*100:.1f}% | {mk['A2_争议高赞'][r][c]*100:.1f}% | "
            f"**{mk['elite'][r][c]*100:.1f}%** | {mk['rest'][r][c]*100:.1f}% |"
        )
    lines.append("")

    lines.append("### 6.2 开篇前 800 字起手钩子胜率\n")
    lines.append("| 起手模式 | 全库占比 | 精华占比 | 去精占比 | 精华命中率 | BGM 均分(≥15票) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for o in summary["opening_hooks"]:
        lines.append(
            f"| **{o['hook']}** | {o['all_pct']:.1f}% | {o['elite_pct']:.1f}% | {o['rest_pct']:.1f}% | "
            f"**{o['elite_rate_pct']:.1f}%** | {o['avg_bgm_score_v15']:.2f} |"
        )
    lines.append("")

    lines.append("## 七、完全无监督 24 维 NMF 语义场（含台版“著”防混淆揭露）\n")
    lines.append("| Topic | 精华 Lift | 主导精华率 | 主导 BGM | 核心语义词 (Top 9) | 代表作 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for t in summary["nmf_topics"]:
        note = " ⚠️(台版著字差异)" if any("著" in w for w in t["top_words"][:4]) else ""
        lines.append(
            f"| T{t['topic_id']:02d}{note} | {t['elite_lift_pct']:+.1f}% | {t['dom_elite_rate_pct']:.1f}% | "
            f"{t['dom_avg_bgm']:.2f} | {'、'.join(t['top_words'][:9])} | {' / '.join(t['representatives'][:2])} |"
        )
    lines.append("")

    lines.append("## 八、5 套候选裁决方案（交由人工最终裁决）\n")
    for sc in CANDIDATE_SCHEMES:
        lines.append(f"### {sc['title']}（`{sc['tag']}`）\n")
        lines.append(f"- **定位**：{sc['subtitle']}")
        lines.append(f"- **适用场景**：{sc['fit']}")
        lines.append("- **优势**：" + "；".join(sc["pros"]))
        lines.append("- **代价**：" + "；".join(sc["cons"]) + "\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    sem_dir = os.path.join(out_root, "semantic")
    sum_path = os.path.join(sem_dir, "semantic_summary.json")
    with open(sum_path, encoding="utf-8") as f:
        summary = json.load(f)

    html_path = os.path.join(sem_dir, "semantic_workbench.html")
    md_path = os.path.join(sem_dir, "semantic_report.md")
    build_workbench_html(summary, html_path)
    build_markdown_report(summary, md_path)
    print(f"已生成交互式裁决工作台: {html_path} ({os.path.getsize(html_path)/1024:.1f} KB)")
    print(f"已生成本地深度分析报告: {md_path} ({os.path.getsize(md_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
