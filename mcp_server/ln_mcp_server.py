# -*- coding: utf-8 -*-
"""
轻小说写作辅助 MCP Server (ln_mcp_server.py)

基于 3,777 部轻小说（精华 665 / 去精 3,112 / 整体 3,777）的四视角防循环语义分析底座，
遵循方案 A「文风原型 × 题材语汇」正交解耦矩阵，向 AI 暴露：
- 10 个专业轻小说写作工具 (Tools)
- 2 个只读语义知识资源 (Resources)
- 3 个端到端写作/精修工作流指令模板 (Prompts)

运行方式：
- stdio (默认，供 MCP Client / Claude Desktop / Cursor / Codex 直接挂载，自动优先使用内置 pretrained_data/):
    python ln_mcp_server.py
- 可选指定数据目录（默认读取环境变量 LIGHTNOVEL_DATA_ROOT、内置 ./pretrained_data 或 ./data）:
    python ln_mcp_server.py --data-root "./pretrained_data"
"""

import argparse
import json
import os
import sys
from typing import Optional

# 确保同目录模块可直接导入（无论客户端以何种 cwd 启动本脚本）
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ln_engine import DEFAULT_DATA_ROOT, LightNovelEngine

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

SERVER_INSTRUCTIONS = """你是挂载了「轻小说多维文风与语义辅助 MCP (lightnovel-mcp)」的写作引擎。
本 MCP 基于 3,777 部轻小说（Bangumi 五通道零循环偏差 665 精华 vs 3,112 去精）的四视角语言学分析构建，采用「文风原型 × 题材语汇」正交解耦架构：
1. 写新章节前：先调用 `get_writing_blueprint` 获取目标题材 + 无监督文风原型的精准参数，必要时调用 `find_reference_excerpts` 调取精华范文校准语感，调用 `suggest_discourse_rhythm` 编排场景节拍。
2. 描写卡词或感觉有网文套话味时：调用 `semantic_word_smith` 查 100 维精华词向量近邻，同时避开去精华陈词偏移。
3. 写完初稿后：务必调用 `audit_draft`（若为第一章请传 `is_opening=True`）执行「人类网文去味 + 现代 LLM AI 味专项雷达」双引擎体检；达到 85–92 分且无高危问题后只做局部精修，切勿为了硬冲 100 分把口语词强行改成生僻半文言词，也切勿把感叹号和省略号清零写成死水公文腔。
4. 切勿拿单一流派标准一刀切；第一人称、动名比、拟声词等 9 项风格分叉严格听从目标文风原型或参考名作的指纹。"""


def create_server(data_root: str = DEFAULT_DATA_ROOT) -> MCPServer:
    """构建并注册全部 Tools / Resources / Prompts。"""
    engine = LightNovelEngine(data_root=data_root)
    mcp = MCPServer(
        name="lightnovel-mcp",
        instructions=SERVER_INSTRUCTIONS,
    )

    def _to_json(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2)

    # =================================================================
    # 10 个核心写作辅助 Tools
    # =================================================================

    @mcp.tool()
    def list_styles_and_genres() -> str:
        """列出全部 12 大轻小说题材赛道、7 大无监督纯文风原型（含代表作与精华目标快照）以及当前生效的人工风格裁决配置。首次开始轻小说创作任务时建议先调用。"""
        return _to_json(engine.list_styles_and_genres())

    @mcp.tool()
    def get_writing_blueprint(
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        reference_work: Optional[str] = None,
        chapter_type: str = "normal",
    ) -> str:
        """动笔前生成精准的轻小说《写作风格蓝图》（含同原型精华目标区间、同原型神作vs水文秘诀、话语5态流转建议、跨赛道+本赛道推荐表达与避雷黑名单）。
        参数：
        - category: 题材赛道 ID 或中文名（如 romcom / isekai / fantasy / mystery / slice_of_life / scifi / urban_ability / yokai / light_fable / history_mil / vrmmo / harem_yuri）。
        - archetype_id: 0-6 号无监督纯文风原型 ID（#0辩论连环对白 / #1第一人称心理内省 / #2高能吐槽喜剧 / #3长句精密史诗 / #4极速短句白描 / #5纯叙述独白散文 / #6高密实词均衡群像）。
        - reference_work: 可选目标参考名作书名（如 "[SAMPLE_WORK_A]"、"[SAMPLE_WORK_B]"、"[SAMPLE_WORK_D]"、"[SAMPLE_WORK_C]"），会自动解析其真实赛道、原型与个人指纹。
        - chapter_type: "normal"（常规章节）或 "opening"（开篇第一章，额外附带前 800 字黄金钩子策略）。"""
        return _to_json(
            engine.get_writing_blueprint(
                category=category,
                archetype_id=archetype_id,
                reference_work=reference_work,
                chapter_type=chapter_type,
            )
        )

    @mcp.tool()
    def audit_draft(
        text: str,
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        reference_work: Optional[str] = None,
        is_opening: bool = False,
    ) -> str:
        """对轻小说草稿执行全维度零循环体检（信息熵/MATTR、段落与句长起伏、对话与情绪标点、话语5态、廉价套话逐段定位与风格漂移诊断），并按所选文风原型的精华子集给出 0-100 评分和精准改稿清单。
        参数：
        - text: 待体检的轻小说正文草稿（建议 300-12,000 字）。
        - category: 可选题材赛道 ID 或中文名（用于叠加本赛道专属陈旧搭配扫描）。
        - archetype_id: 可选目标文风原型 ID (0-6)；若留空且未传 reference_work，将自动匹配草稿最接近的原型并对照该原型的神作基线。
        - reference_work: 可选目标参考名作书名，自动以该名作所在原型的精华区间作基准。
        - is_opening: 是否为作品开篇第一章，设为 True 将额外判定前 800 字起手钩子类型与胜率预警。"""
        return _to_json(
            engine.audit_draft(
                text=text,
                category=category,
                archetype_id=archetype_id,
                reference_work=reference_work,
                is_opening=is_opening,
            )
        )

    @mcp.tool()
    def semantic_word_smith(
        concept: str,
        category: Optional[str] = None,
        top_k: int = 12,
    ) -> str:
        """基于三套 100 维轻小说专属 PPMI-SVD 词向量（精华 vs 去精 vs 全库）做「去网文味语义换词与意象联想」。
        输入任意核心写作概念词（如 "愤怒"、"微笑"、"光芒"、"沉默"、"魔法"、"孤独"、"温柔"、"恐惧"），同时返回：
        1) 精华语料独有的具象/内敛语义近邻推荐；
        2) 去精华语料中应警惕避开的脸谱/数值/陈词偏移。"""
        return _to_json(engine.semantic_word_smith(concept=concept, category=category, top_k=top_k))

    @mcp.tool()
    def check_cliches_and_collocations(
        text: str,
        category: Optional[str] = None,
    ) -> str:
        """精细版“去廉价网文味扫描仪”：逐段定位跨 12 赛道实证的 A 级硬套话（如非常抱歉/失去意识/眯起眼睛/轻轻摇头/难道说/真不愧是）、B 级超频水词副词（如急忙/顿时/不禁/果然/此时/浮现）、赛道陈旧搭配及情绪标点过载段，并附精华词向量替代提示。"""
        return _to_json(engine.check_cliches_and_collocations(text=text, category=category))

    @mcp.tool()
    def detect_ai_flavor(text: str) -> str:
        """现代 LLM AI 味专项雷达（基于 665 部真实人类精华轻小说 P5/P95 分位数标定）：
        专门捕捉 GPT/Claude/Gemini 等大模型常见的高伪装 AI 味（词汇复读坍塌、长文情绪标点死水化、一行一句瀑布流、同构工整比喻轰炸、美剧译制微表情与惊悚解说腔、抽象质感贴纸、冷淡推拒悬停模板、理性公文腔与话语维度真空），输出 0-100 风险分、人类精华基线对照与逐段例句。"""
        return _to_json(engine.detect_ai_flavor(text=text))

    @mcp.tool()
    def find_reference_excerpts(
        query: Optional[str] = None,
        category: Optional[str] = None,
        archetype_id: Optional[int] = None,
        subset: str = "elite",
        min_bgm: float = 0.0,
        tag: Optional[str] = None,
        limit: int = 4,
        excerpt_chars: int = 650,
    ) -> str:
        """从 3,777 部清洗轻小说正文中实时检索高质量参考范文片段（Few-Shot 文风语感校准），默认仅检索精华子集 (subset="elite")。
        参数：
        - query: 书名、作者、标签或开篇关键词（如 "[SAMPLE_WORK_A]"、"[SAMPLE_AUTHOR_A]"、"校园"）。
        - category: 12 大题材赛道过滤。
        - archetype_id: 0-6 号无监督文风原型过滤。
        - subset: "elite"（默认 665 精华）、"all"（全库）或 "rest"（去精华，可用于反面教材对比）。
        - min_bgm: 最低 Bangumi 评分过滤（如 7.5）。
        - tag: 50 维副标签过滤（如 "校园"、"悬疑"、"推理"、"恋爱喜剧"）。
        - limit: 返回部数 (1-12，默认 4)。
        - excerpt_chars: 每部返回的清洗正文字符数 (200-2000，默认 650)。"""
        return _to_json(
            engine.find_reference_excerpts(
                query=query,
                category=category,
                archetype_id=archetype_id,
                subset=subset,
                min_bgm=min_bgm,
                tag=tag,
                limit=limit,
                excerpt_chars=excerpt_chars,
            )
        )

    @mcp.tool()
    def compare_style_fingerprint(
        work_title_a: str,
        work_title_b: Optional[str] = None,
        draft_text: Optional[str] = None,
    ) -> str:
        """文风指纹雷达对拍器：精确对比两部轻小说名作的 12 项核心语言学参数与话语 5 态，或把你的草稿正文 (`draft_text`) 与某部目标神作 (`work_title_a`) 直接对拍查差距。"""
        return _to_json(
            engine.compare_style_fingerprint(
                work_title_a=work_title_a,
                work_title_b=work_title_b,
                draft_text=draft_text,
            )
        )

    @mcp.tool()
    def suggest_discourse_rhythm(
        scene_type: str = "daily_banter",
        archetype_id: Optional[int] = None,
        category: Optional[str] = None,
    ) -> str:
        """基于 5×5 话语状态马尔可夫转移矩阵，为具体场景编排段落节拍序列（D对话 / A动作 / I心理 / S景物 / E设定）。
        参数 scene_type 可选：opening（开篇）/ daily_banter（日常互动）/ emotional_climax（情感高潮）/ battle_action（动作战斗）/ world_exposition（设定铺陈）/ mystery_deduction（悬疑推理）。"""
        return _to_json(
            engine.suggest_discourse_rhythm(
                scene_type=scene_type,
                archetype_id=archetype_id,
                category=category,
            )
        )

    @mcp.tool()
    def query_pos_lexicon(
        slot: str = "dc",
        scope: str = "within_genre_meta",
        direction: str = "both",
        limit: int = 20,
    ) -> str:
        """查询 6 大词性分槽词库或 3 类句法强搭配的精华 vs 去精华 Log-Odds 对照表。
        参数：
        - slot: 词性槽 ("v"动词 / "a"形容词 / "n"名词 / "dc"副词连词 / "oe"拟声叹词 / "il"成语习语) 或句法搭配 ("vn"动宾 / "adv"状动 / "an"定名)。
        - scope: "within_genre_meta"（推荐·跨12赛道纯文笔基线）、"bgm_77_vs_62"（顶尖极限对照）、"global"（全局）或任意 12 赛道 ID（如 romcom / isekai）。
        - direction: "both" / "elite" / "rest"。"""
        return _to_json(
            engine.query_pos_lexicon(slot=slot, scope=scope, direction=direction, limit=limit)
        )

    # =================================================================
    # 2 个只读语义 Resources
    # =================================================================

    @mcp.resource("lightnovel://decision", mime_type="application/json")
    def get_active_decision_resource() -> str:
        """读取当前生效的轻小说写作风格人工最终裁决配置 (mcp_style_decision.json)。"""
        return _to_json(engine._reload_decision_if_changed())

    @mcp.resource("lightnovel://archetypes", mime_type="application/json")
    def get_archetypes_resource() -> str:
        """读取 7 大无监督纯文风原型全量语言学画像与同原型神作纠偏参数。"""
        return _to_json(
            {
                "archetypes": list(engine.archetypes.values()),
                "within_archetype_masterpiece_contrast": engine.arch_inner,
            }
        )

    # =================================================================
    # 3 个标准化写作 Prompts
    # =================================================================

    @mcp.prompt()
    def draft_lightnovel_chapter(
        premise: str,
        category: str = "romcom",
        reference_work: str = "",
        is_opening: str = "false",
    ) -> str:
        """标准化轻小说章节创作工作流：先取蓝图与精华范文 → 编写初稿 → 强制调用 audit_draft 自检并精修一轮。"""
        ref_clause = f"，参考名作《{reference_work}》" if reference_work else ""
        op_flag = "True" if is_opening.lower() in ("true", "1", "yes", "是") else "False"
        ch_type = "opening" if op_flag == "True" else "normal"
        return (
            f"请按以下严谨流程为我创作一章高质量轻小说（题材 `{category}`{ref_clause}，开篇章={op_flag}）：\n"
            f"情节大纲：{premise}\n\n"
            f"执行步骤：\n"
            f"1. 先调用 `get_writing_blueprint(category='{category}', reference_work='{reference_work}', chapter_type='{ch_type}')` 获取本流派神作目标区间与避雷清单；\n"
            f"2. 调用 `find_reference_excerpts(category='{category}', query='{reference_work}', subset='elite', limit=3)` 阅读 2-3 段精华原文校准语感；\n"
            f"3. 写出完整初稿（2000-3500字），创作中若需描写情绪/光线/动作可用 `semantic_word_smith` 避开陈词；\n"
            f"4. 初稿完成后，必须调用 `audit_draft(text=初稿, category='{category}', reference_work='{reference_work}', is_opening={op_flag})` 做零循环体检；\n"
            f"5. 针对 `actionable_issues` 与 `cliche_diagnostics` 逐项精修后再跑一次 `audit_draft` 验证提升，最后只把精修后的高质量正文与简短体检前后分值对比呈现给我。"
        )

    @mcp.prompt()
    def polish_draft_to_elite(draft_text: str, reference_work: str = "") -> str:
        """轻小说草稿「去网文味 + 升精华质感」逐段精修工作流。"""
        return (
            f"请帮我将下面这段轻小说草稿精修至精华轻小说质感（参考目标：{reference_work or '按草稿所属原型自动对标神作'}）：\n"
            f"1. 先调用 `audit_draft` 与 `check_cliches_and_collocations` 全面定位问题段落、套话与节奏失衡；\n"
            f"2. 对高频陈词调用 `semantic_word_smith` 寻找精华语义近邻替换；\n"
            f"3. 严格保留原剧情与人物性格，完成逐段润色并合并机械碎段、补足心理折射(A→I)与景物切镜(S→I)；\n"
            f"4. 再次调用 `audit_draft` 对拍精修前后分数变化并展示最终定稿。\n\n"
            f"【原草稿】：\n{draft_text}"
        )

    @mcp.prompt()
    def design_opening_hook(premise: str, category: str = "romcom") -> str:
        """为新书设计 3 版不同高胜率起手方式（独白/内省、动作直入、景物氛围）的开篇前 800 字并做钩子校验。"""
        return (
            f"请为题材 `{category}` 的新书构思 3 版风格各异的开篇前 800 字（分别采用：A. 独白/内省切入〔精华率29.9%〕、B. 动作/事件直入、C. 景物/氛围切入）：\n"
            f"核心设定：{premise}\n"
            f"步骤：先调用 `get_writing_blueprint(category='{category}', chapter_type='opening')` 和 `suggest_discourse_rhythm(scene_type='opening', category='{category}')`，"
            f"写出 3 版开篇后分别调用 `audit_draft(..., is_opening=True)` 验证钩子类型与评分，给出对比推荐。"
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="轻小说写作辅助 MCP Server (lightnovel-mcp)")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="轻小说数据根目录（默认自动探测内置 ./pretrained_data，可由环境变量 LIGHTNOVEL_DATA_ROOT 覆盖）")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"], help="MCP 传输协议")
    args = parser.parse_args()

    server = create_server(data_root=args.data_root)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
