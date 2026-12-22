# -*- coding: utf-8 -*-
"""
步骤 4：基于 catalog.db 与 category_summary.json 生成详尽的 Markdown 分类统计与词义预分析报告。
输出：./data\metadata\category_report.md
"""

import json
import os
import sqlite3
import sys

from common import OUTPUT_ROOT_DEFAULT


def main() -> None:
    out_root = sys.argv[1] if len(sys.argv) > 1 else OUTPUT_ROOT_DEFAULT
    meta_dir = os.path.join(out_root, "metadata")
    summary_path = os.path.join(meta_dir, "category_summary.json")
    db_path = os.path.join(meta_dir, "catalog.db")
    report_path = os.path.join(meta_dir, "category_report.md")

    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # 置信度分档统计
    conf_bins = conn.execute(
        """
        SELECT
            SUM(CASE WHEN decision_source IN ('anchor','manual_override') THEN 1 ELSE 0 END) AS exact_cnt,
            SUM(CASE WHEN decision_source NOT IN ('anchor','manual_override') AND confidence >= 0.75 THEN 1 ELSE 0 END) AS high_cnt,
            SUM(CASE WHEN decision_source NOT IN ('anchor','manual_override') AND confidence >= 0.55 AND confidence < 0.75 THEN 1 ELSE 0 END) AS mid_cnt,
            SUM(CASE WHEN decision_source NOT IN ('anchor','manual_override') AND confidence < 0.55 THEN 1 ELSE 0 END) AS low_cnt
        FROM works
        """
    ).fetchone()

    # 版权目录与普通目录统计
    src_rows = conn.execute(
        "SELECT source_group, COUNT(*) AS cnt, SUM(txt_count) AS txts, SUM(est_total_chars) AS chars FROM works GROUP BY source_group"
    ).fetchall()

    # 交叉统计：主分类 × 次分类 Top 15 常见复合题材
    pair_rows = conn.execute(
        """
        SELECT category_name, secondary_category_name, COUNT(*) AS cnt
        FROM works
        GROUP BY category_name, secondary_category_name
        ORDER BY cnt DESC LIMIT 15
        """
    ).fetchall()

    lines = [
        "# 本地轻小说语料库全量多维分类与文体预分析报告",
        "",
        f"- **原始语料**：`[CORPUS_ARCHIVE].zip`（1.69 GB 压缩包，截止 2025-02-07）",
        f"- **独立作品总数**：**{s['total_works']:,} 部**（TXT 分卷/合集 **{s['total_txt_files']:,} 个**，非 TXT 附件 **{s['total_non_txt_files']} 个**）",
        f"- **估算总字数**：**{s['total_est_yi_chars']:.2f} 亿汉字**（{s['total_est_chars']:,} 字）",
        f"- **分类算法**：双阶段多维融合（黄金锚点/人工校准 + 书名/别名/卷名先验 + 正文对数饱和领域词典 + 世界观正交轴 + `jieba` TF-IDF 集成 `LogisticRegression`/`LinearSVC` 半监督校准）",
        f"- **5 折交叉验证**：Accuracy = **{s['cv_accuracy']*100:.2f}%** ｜ Macro-F1 = **{s['cv_macro_f1']:.4f}**",
        f"- **置信度分档**：锚点/人工核准 **{conf_bins['exact_cnt']}** 部 ｜ 高置信(≥0.75) **{conf_bins['high_cnt']}** 部 ｜ 中置信(0.55–0.75) **{conf_bins['mid_cnt']}** 部 ｜ 待复核/边界(<0.55) **{conf_bins['low_cnt']}** 部",
        "",
        "## 一、语料来源构成",
        "",
        "| 来源分组 | 作品数 | TXT 文件数 | 估算总字数（亿字） |",
        "|---|---:|---:|---:|",
    ]
    src_label = {
        "normal": "普通文库分卷目录",
        "copyright_done": "补充归档组（完结/单本）",
        "copyright_ongoing": "补充归档组（未完结/跟进中）",
    }
    for sr in src_rows:
        lines.append(f"| {src_label.get(sr['source_group'], sr['source_group'])} | {sr['cnt']:,} | {sr['txts']:,} | {sr['chars']/1e8:.3f} |")

    lines += [
        "",
        "## 二、12 大互斥主分类统计与文体画像",
        "",
        "| 分类目录 | 作品数 | 占比 | 文件数 | 估算亿字 | 平均对话率 | 第一人称占比 | 平均句长(字) | 短段占比 | 感叹号/千字 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in s["categories"]:
        lines.append(
            f"| `{c['folder']}` | {c['work_count']:,} | {c['share_pct']:.1f}% | {c['txt_file_count']:,} | "
            f"{c['total_est_yi_chars']:.2f} | {c['avg_dialogue_ratio']*100:.1f}% | "
            f"{c['first_person_share']*100:.1f}% | {c['avg_sentence_len']:.1f} | "
            f"{c['avg_short_para_ratio']*100:.1f}% | {c['avg_excl_per_k']:.1f} |"
        )

    lines += [
        "",
        "## 三、各主分类高区分度特征词（词义预分析）与代表作",
        "",
    ]
    for c in s["categories"]:
        lines.append(f"### {c['folder']}（{c['work_count']} 部 · {c['total_est_yi_chars']:.2f} 亿字）")
        lines.append(f"- **定义**：{c['desc']}")
        lines.append(f"- **写作语言特征**：{c['style_note']}")
        lines.append(f"- **Top 18 区分度词**：{'、'.join(c['top_keywords'][:18])}")
        lines.append(f"- **代表作品**：{'、'.join(c['representatives'][:8])}")
        lines.append("")

    lines += [
        "## 四、多维度宏观分布（受众 / 视角 / 体量 / 命名风格）",
        "",
        "### 受众倾向",
    ]
    for k, v in sorted(s["demographic_dist"].items(), key=lambda x: -x[1]):
        lines.append(f"- **{k}**：{v:,} 部（{v*100/s['total_works']:.1f}%）")
    lines += ["", "### 叙事视角（基于去对话叙述段代词统计）"]
    for k, v in sorted(s["pov_dist"].items(), key=lambda x: -x[1]):
        lines.append(f"- **{k}**：{v:,} 部（{v*100/s['total_works']:.1f}%）")
    lines += ["", "### 篇幅体量分级"]
    tier_order = [
        "短篇/单卷(<15万字)", "中短篇(15-50万字)", "中长篇(50-150万字)",
        "长篇(150-400万字)", "超长篇(≥400万字)",
    ]
    for k in tier_order:
        v = s["length_tier_dist"].get(k, 0)
        lines.append(f"- **{k}**：{v:,} 部（{v*100/s['total_works']:.1f}%）")
    lines += ["", "### 人名/称谓文化圈"]
    for k, v in sorted(s["name_style_dist"].items(), key=lambda x: -x[1]):
        lines.append(f"- **{k}**：{v:,} 部（{v*100/s['total_works']:.1f}%）")

    lines += [
        "",
        "## 五、高频副标签 Top 35（支持跨主类复合检索）",
        "",
        "| 排名 | 标签 | 作品数 | 排名 | 标签 | 作品数 |",
        "|---:|---|---:|---:|---|---:|",
    ]
    tags = s["top_tags"][:36]
    half = (len(tags) + 1) // 2
    for i in range(half):
        l_rank = i + 1
        l_tag, l_cnt = tags[i]
        if i + half < len(tags):
            r_rank = i + half + 1
            r_tag, r_cnt = tags[i + half]
            lines.append(f"| {l_rank} | `{l_tag}` | {l_cnt:,} | {r_rank} | `{r_tag}` | {r_cnt:,} |")
        else:
            lines.append(f"| {l_rank} | `{l_tag}` | {l_cnt:,} | - | - | - |")

    lines += [
        "",
        "## 六、最常见的复合题材组合（主分类 × 次分类 Top 15）",
        "",
        "| 主分类 | 次分类 | 作品数 |",
        "|---|---|---:|",
    ]
    for pr in pair_rows:
        lines.append(f"| {pr['category_name']} | {pr['secondary_category_name']} | {pr['cnt']:,} |")

    lines += [
        "",
        "## 七、下一步衔接：词义分析与轻小说写作 MCP 架构建议",
        "",
        "当前 `metadata/catalog.db` 与 `classified/` 已为后续两阶段做好底座：",
        "",
        "1. **阶段二：分赛道深层词义与文体分析（Semantic & Style Mining）**",
        "   - **语义场词库**：按主分类 + 副标签分别抽取高频动作动词、感官/环境意象词、情绪/微表情词、吐槽/语气助词、招式/称谓词、转折连接词（用 PMI/Log-Odds-Ratio 提取类内独有表达，剔除通用词）。",
        "   - **句式与节奏模板**：统计对话-心理-动作交替模式、段落长度分布、开头钩子（前 300 字）、章节结尾悬念钩子。",
        "   - **共现/词向量与反套路检测**：在 `classified/` 上训练轻量词义共现图谱或子赛道词嵌入，识别“AI 味过重的高频陈词” vs “真实日轻高频地道表达”。",
        "   - **去重与示例片段库（Style RAG）**：按场景类型（日常吐槽/告白心动/魔法咏唱/高速战斗/推理揭秘/宫廷茶会/异世界状态栏）切分高质量短片段，存入 FTS5 + 向量索引。",
        "2. **阶段三：轻小说写作辅助 MCP Server（`lightnovel-mcp`）**",
        "   - `get_genre_style_guide(category, tags, pov)`：返回目标赛道的量化写作规范（目标对话率、平均句长、短段率、人称比例、标点密度、推荐词库与禁用违和词）。",
        "   - `search_semantic_lexicon(category, scene_type, emotion, limit)`：按场景/情绪查询地道轻小说动词、意象、拟声词、微表情与称谓搭配。",
        "   - `retrieve_style_examples(category, tags, scene_query, limit)`：检索同类高评分/代表作的写作节奏与描写参考片段（用于风格对齐，不做抄袭复述）。",
        "   - `audit_draft_style(draft_text, target_category, target_pov)`：对 AI 生成的草稿做实时文体体检，对比目标赛道均值（对话率偏低/句长过长/缺乏短段换行/翻译腔或网文腔串味/AI 味高频词告警）并给出具体改写建议。",
        "   - `query_corpus_catalog(...)`：封装当前 `query_catalog.py`，动态挑选参考书单。",
        "",
    ]

    conn.close()
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"已生成报告: {report_path} ({len(lines)} 行)")


if __name__ == "__main__":
    main()
