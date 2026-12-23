# -*- coding: utf-8 -*-
"""
lightnovel-mcp 全量自动化测试与真实 MCP stdio 协议端到端校验 (test_mcp_suite.py)

默认在零版权合成演示夹具（generate_demo_fixture.py 生成）上运行，不依赖任何第三方语料；
也可传入 --data-root <DATA_ROOT> 对用户自己的本地合规语料库执行验证。
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from generate_demo_fixture import generate_demo_fixture

# 原创测试对照草稿 A：典型低质套话水感（无铺垫对话直入、标点刷屏、硬套话与机械碎段）
BAD_DRAFT = """
「喂！！你这家伙到底在干什么啊？！」
「非常抱歉！我不是故意的！！」
「真不愧是废柴啊……呵呵……」
「难道说你连一般常识都不知道吗？！」
「真是抱歉……我急忙跑过来……」
「快点滚开吧！！」
「好、好厉害的压迫感……」
我急忙低下头，不禁觉得非常尴尬。
此时，教室里顿时安静下来。
她身穿白色校服，眯起眼睛看着我。
她嘴角微微上扬，轻轻摇了摇头。
我觉得非常厉害，突然感到一阵巨大的恐惧。
我完全感受不到她的善意。
突如其来的一句话让我急忙后退。
果然，我还是太弱了啊！
此时她又再次笑了起来，呵呵的笑声让我不禁微微颤抖。
我觉得自己快要失去意识了！！
「哼！太好了，终于解决了！！」
「没想到会变成这样……没关系吗……」
她急忙转身离开，此时我顿时松了一口气。
我果然还是不行啊……呜呜……
"""

# 原创测试对照草稿 B：遵循方案 A 蓝图（景物与独白切入 + 长短句骤切 + 心理折射 + 零套话）
GOOD_DRAFT = """
放学后的旧校舍走廊总带着一股粉笔灰与梅雨前夕混合的微凉气息。我靠在窗框边，看着远处操场上被拉得极长的影子，心想所谓的“融入集体”，或许从一开始就只是把棱角磨平后再装作毫不在意的一场默剧。如果此刻推门进去，我大概还是会像昨天那样，用一句不痛不痒的玩笑把真正想说的话搪塞过去。

橘红色的斜阳穿过百叶窗的缝隙，在木质地板上切出明暗交替的格栅。粉尘在光柱里缓慢浮沉，连走廊尽头水龙头滴水的回响都清晰得有些过分。

门轴发出一声干涩的轻响。白石站在教室门口，手里还拎着那只边缘微微起毛的帆布袋，目光掠过我攥紧的指节，却没有像旁人那样露出客套的讶异。

「还不走？」她问。声音很平，既算不上关切，也听不出责备。

「值日表排到我了。」我随口编了个并不高明的借口，视线移向窗外低垂的云层。明明只要坦白说一句不想面对社团里那些微妙的沉默就好，可话到嘴边，终究还是换成了最安全、也最无趣的答案。比起被戳穿狼狈，我宁愿显得有点愚钝。

白石没有立刻接话。她走到我对面的窗台边放下书包，指尖在略微发凉的铝制窗框上敲了两下，像是在衡量接下来那句话的分量。风从半开的玻璃缝里灌进来，吹散了她耳侧几缕黑发，也让走廊里那股令人窒息的滞重松动了几分。

「刚才在图书室，森田问起你了。」她侧过脸，眼神里带着某种近乎冷静的审视，「他说如果你嫌麻烦，下周的刊物校对可以换别人来。」

我愣了半拍。原以为会被归类为可有可无的缺席者，没想到对方连体面退场的台阶都已经替我铺好了。可悲的是，真正让我喉咙发紧的并非被替换这件事本身，而是我竟在听见的瞬间，下意识感到了荒谬的轻松。

「挺好的。」我扯了扯嘴角，「省得我添乱。」

「你每次逃跑前，语气都这么像个局外人。」白石重新拎起帆布袋，转身朝楼梯口迈出一步，又在转角的光影交界处停住脚步，「明天四点半，活动室的门还开着。来不来随你。」

脚步声顺着空荡的阶梯一级级远去。夕阳彻底沉到教学楼背面，走廊里的格栅光晕随之黯淡下来。我低头看了一眼掌心被窗框硌出的浅白压痕，在彻底暗下来的黄昏里，第一次认真思考明天要不要推开那扇门。
"""


def _extract_text(tool_result) -> str:
    return "\n".join(getattr(item, "text", "") for item in tool_result.content if getattr(item, "text", None))


async def run_mcp_protocol_e2e(data_root: str, sample_work_a: str, sample_work_b: str) -> None:
    server_script = os.path.join(_HERE, "ln_mcp_server.py")
    params = StdioServerParameters(
        command=sys.executable,
        args=[server_script, "--data-root", data_root],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    t0 = time.time()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init_res = await session.initialize()
            sinfo = getattr(init_res, "server_info", None) or getattr(init_res, "serverInfo", None)
            print(f"[PASS] MCP stdio 握手成功 ({time.time()-t0:.2f}s) | server={sinfo.name}")

            # 1. 验证 10 个 Tools
            tools_res = await session.list_tools()
            tool_names = sorted(t.name for t in tools_res.tools)
            expected_tools = sorted([
                "list_styles_and_genres", "get_writing_blueprint", "audit_draft",
                "semantic_word_smith", "check_cliches_and_collocations",
                "detect_ai_flavor", "find_reference_excerpts", "compare_style_fingerprint",
                "suggest_discourse_rhythm", "query_pos_lexicon",
            ])
            assert tool_names == expected_tools, f"工具列表不匹配: {tool_names}"
            print(f"[PASS] 10 个 MCP Tools 注册完整")

            # 2. 验证 2 个 Resources
            res_list = await session.list_resources()
            res_uris = sorted(str(r.uri) for r in res_list.resources)
            assert "lightnovel://decision" in res_uris and "lightnovel://archetypes" in res_uris
            dec_obj = json.loads((await session.read_resource("lightnovel://decision")).contents[0].text)
            assert dec_obj["selected_scheme_id"] == "scheme_A_decoupled_matrix"
            arch_obj = json.loads((await session.read_resource("lightnovel://archetypes")).contents[0].text)
            assert len(arch_obj["archetypes"]) == 7
            print("[PASS] 2 个 MCP Resources 读取正常")

            # 3. 验证 3 个 Prompts
            pr_list = await session.list_prompts()
            pr_names = sorted(p.name for p in pr_list.prompts)
            assert pr_names == sorted(["draft_lightnovel_chapter", "polish_draft_to_elite", "design_opening_hook"])
            pr_rendered = await session.get_prompt(
                "draft_lightnovel_chapter",
                arguments={"premise": "雨夜旧书店的邂逅", "category": "romcom", "reference_work": sample_work_a, "is_opening": "true"},
            )
            assert "audit_draft" in pr_rendered.messages[0].content.text
            print("[PASS] 3 个 MCP Prompts 注册与渲染正常")

            # 4. 逐一调用全部 10 个 Tools
            r1 = json.loads(_extract_text(await session.call_tool("list_styles_and_genres", {})))
            assert len(r1["genres_12"]) == 12 and len(r1["style_archetypes_7"]) == 7
            print("[PASS] Tool 1 list_styles_and_genres")

            r2 = json.loads(_extract_text(await session.call_tool("get_writing_blueprint", {
                "reference_work": sample_work_a, "chapter_type": "opening"
            })))
            assert r2["matched_reference_work"] is not None and r2["opening_hook_strategy"] is not None
            print(f"[PASS] Tool 2 get_writing_blueprint -> #{r2['selected_pair']['archetype_id']} {r2['selected_pair']['archetype_name']}")

            r3_bad = json.loads(_extract_text(await session.call_tool("audit_draft", {
                "text": BAD_DRAFT, "category": "romcom", "reference_work": sample_work_a, "is_opening": True
            })))
            r3_good = json.loads(_extract_text(await session.call_tool("audit_draft", {
                "text": GOOD_DRAFT, "category": "romcom", "reference_work": sample_work_a, "is_opening": True
            })))
            print(f"[PASS] Tool 3 audit_draft 对照: 劣质稿={r3_bad['overall_score']}分 vs 精修稿={r3_good['overall_score']}分")
            assert r3_bad["overall_score"] < 62.0 and r3_good["overall_score"] >= 82.0

            r4 = json.loads(_extract_text(await session.call_tool("semantic_word_smith", {"concept": "愤怒"})))
            assert len(r4["elite_neighbors_recommended"]) >= 5
            print(f"[PASS] Tool 4 semantic_word_smith('愤怒'): 精华独有={r4['elite_distinct_highlights'][:4]}")

            r5 = json.loads(_extract_text(await session.call_tool("check_cliches_and_collocations", {"text": BAD_DRAFT})))
            assert len(r5["hard_cliches"]) >= 8
            print(f"[PASS] Tool 5 check_cliches_and_collocations: 检出 {len(r5['hard_cliches'])} 类硬套话")

            r6 = json.loads(_extract_text(await session.call_tool("find_reference_excerpts", {
                "category": "romcom", "subset": "elite", "limit": 2
            })))
            assert r6["count"] >= 1
            print(f"[PASS] Tool 6 find_reference_excerpts: 命中 {r6['count']} 部")

            r7 = json.loads(_extract_text(await session.call_tool("compare_style_fingerprint", {
                "work_title_a": sample_work_a, "work_title_b": sample_work_b
            })))
            assert len(r7["comparison_table"]) >= 10
            print("[PASS] Tool 7 compare_style_fingerprint")

            r8 = json.loads(_extract_text(await session.call_tool("suggest_discourse_rhythm", {
                "scene_type": "emotional_climax", "archetype_id": 1
            })))
            assert "corpus_markov_evidence" in r8
            print("[PASS] Tool 8 suggest_discourse_rhythm")

            r9 = json.loads(_extract_text(await session.call_tool("query_pos_lexicon", {
                "slot": "dc", "scope": "within_genre_meta", "limit": 8
            })))
            assert len(r9["elite"]) >= 5 and len(r9["rest"]) >= 5
            print("[PASS] Tool 9 query_pos_lexicon")

            r10 = json.loads(_extract_text(await session.call_tool("detect_ai_flavor", {"text": GOOD_DRAFT})))
            assert "ai_flavor_risk_score" in r10 and r10["ai_flavor_risk_score"] < 34.0
            print(f"[PASS] Tool 10 detect_ai_flavor (risk={r10['ai_flavor_risk_score']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="lightnovel-mcp 端到端测试")
    parser.add_argument("--data-root", default=None, help="可选指向本地真实数据目录；留空则使用自动生成的零版权合成夹具")
    parser.add_argument("--work-a", default="Demo_Work_romcom_A6")
    parser.add_argument("--work-b", default="Demo_Work_fantasy_A6")
    args = parser.parse_args()

    if args.data_root:
        asyncio.run(run_mcp_protocol_e2e(args.data_root, args.work_a, args.work_b))
    else:
        with tempfile.TemporaryDirectory(prefix="ln_mcp_demo_") as tmp:
            generate_demo_fixture(tmp)
            asyncio.run(run_mcp_protocol_e2e(tmp, args.work_a, args.work_b))
    print("\nALL MCP E2E TESTS PASSED (100%)!")


if __name__ == "__main__":
    main()
