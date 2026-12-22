# -*- coding: utf-8 -*-
"""
轻小说多维文风与语义引擎命令行工具 (cli.py)
便于不经 MCP 客户端直接在终端审阅草稿、查词向量、找精华范文、对拍名作指纹。
"""

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ln_engine import DEFAULT_DATA_ROOT, LightNovelEngine


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="轻小说写作辅助语义引擎 CLI")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="数据根目录")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="列出 12 大题材与 7 大无监督文风原型")

    p_bp = sub.add_parser("blueprint", help="生成写作风格蓝图")
    p_bp.add_argument("--category", default=None)
    p_bp.add_argument("--archetype", type=int, default=None)
    p_bp.add_argument("--ref", default=None, help="参考作品名")
    p_bp.add_argument("--opening", action="store_true")

    p_au = sub.add_parser("audit", help="对指定 TXT 草稿执行体检与病句定位")
    p_au.add_argument("file", help="草稿文本文件路径")
    p_au.add_argument("--category", default=None)
    p_au.add_argument("--archetype", type=int, default=None)
    p_au.add_argument("--ref", default=None)
    p_au.add_argument("--opening", action="store_true")

    p_ws = sub.add_parser("word", help="100 维双语料词向量换词联想")
    p_ws.add_argument("concept", help="核心概念词（如 愤怒、微笑、光芒、魔法）")
    p_ws.add_argument("--category", default=None)
    p_ws.add_argument("--topk", type=int, default=10)

    p_ex = sub.add_parser("excerpt", help="检索精华参考范文片段")
    p_ex.add_argument("--query", default=None)
    p_ex.add_argument("--category", default=None)
    p_ex.add_argument("--archetype", type=int, default=None)
    p_ex.add_argument("--subset", default="elite")
    p_ex.add_argument("--min-bgm", type=float, default=0.0)
    p_ex.add_argument("--limit", type=int, default=3)

    p_cmp = sub.add_parser("compare", help="对比两部轻小说名作的文风指纹")
    p_cmp.add_argument("work_a")
    p_cmp.add_argument("work_b", nargs="?", default=None)

    p_ai = sub.add_parser("aicheck", help="对指定 TXT 文件执行现代 LLM AI 味专项检测")
    p_ai.add_argument("file", help="文本文件路径")

    args = parser.parse_args()
    eng = LightNovelEngine(data_root=args.data_root)

    if args.cmd == "list":
        _print_json(eng.list_styles_and_genres())
    elif args.cmd == "blueprint":
        _print_json(eng.get_writing_blueprint(args.category, args.archetype, args.ref, "opening" if args.opening else "normal"))
    elif args.cmd == "audit":
        with open(args.file, encoding="utf-8") as f:
            txt = f.read()
        _print_json(eng.audit_draft(txt, args.category, args.archetype, args.ref, args.opening))
    elif args.cmd == "word":
        _print_json(eng.semantic_word_smith(args.concept, args.category, args.topk))
    elif args.cmd == "excerpt":
        _print_json(eng.find_reference_excerpts(args.query, args.category, args.archetype, args.subset, args.min_bgm, None, args.limit))
    elif args.cmd == "compare":
        _print_json(eng.compare_style_fingerprint(args.work_a, args.work_b))
    elif args.cmd == "aicheck":
        with open(args.file, encoding="utf-8") as f:
            _print_json(eng.detect_ai_flavor(f.read()))


if __name__ == "__main__":
    main()
