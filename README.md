# lightnovel-style-mcp

**Anti-Circular Multi-Dimensional Light Novel Stylometry, Semantic Analysis & Writing Assistant MCP Toolkit**  
面向中文轻小说语料的**防循环多维度分类、词义分析、无监督文风原型聚类与写作辅助 MCP Server**完整工程工具链。

> **版权与合规声明（Compliance & Disclaimer）**  
> 本仓库仅包含中立的自然语言处理、统计学文风分析源码、示例配置模板、零版权合成演示生成器，以及一份**严格脱敏的预训练纯统计底座 `pretrained_data/`（总计 12.00 MB）**。  
> `pretrained_data/` **不包含任何受版权保护的小说正文、原文摘录、真实作品书名、作者原名、原始压缩包、第三方站点抓取清单或个人隐私路径**（全部作品均已匿名化为 `Work_0001`..`Work_3777`，作者匿名化为哈希代称 `Author_xxxxxx`，`opening_excerpt` 全部为空，仅保留数值语言学分布、词性/搭配统计与 100 维词向量）。如需使用完整语料分析与原文范例检索流程，请通过环境变量（`LN_ARCHIVE_PATH` / `LN_DATA_ROOT` / `LIGHTNOVEL_DATA_ROOT`）自行提供合法授权的本地中文文本语料。

---

## 核心特性

1. **阶段一 · 多维题材分类与无损归档管道**
   - 容错 ZIP 路径编码修复（含 GBK 双字节 `0x5c` 历史错位恢复）与智能多编码正文解码（UTF-8 / UTF-16 / GB18030）。
   - **12 大互斥主分类 × 50 维多标签**：规则先验 + 正文对数饱和领域词典 + 世界观正交轴 + `jieba` TF-IDF 半监督集成校准，构建 SQLite 全文索引库 (`catalog.db`) 与同盘硬链接子集目录。
2. **阶段一扩展 · 外部口碑零循环偏差三套语料对照（`elite` / `rest` / `all`）**
   - 接入 Bangumi 官方公开离线快照（`bangumi/Archive`），以纯外部客观口碑构建面向文风学习的**五通道分层**（殿堂共识 `S` / 稳定高分 `A1` / 争议高赞高方差 `A2` / 名家作者 `A3` / 文笔奖项标签 `A4`），彻底避免“用自己写的文笔指标挑书再反证该指标更高”的循环论证。
3. **阶段二 · 四大正交防循环多维度语义分析 & 交互式人工裁决台**
   - **视角 1（宏观三套）**：精华 vs 去精华 vs 整体对照。
   - **视角 2（控制题材 Stratified Meta-d）**：在 12 个赛道内部独立计算 Cohen's d 后加权汇总，并与极限口碑组及高争议高赞组四方交叉，将 58 项客观语言学指标（含等长 `zlib` 物理压缩熵、`MATTR`、句长动力学、段落 5 档、对话引导 4 态、6 类修辞构式、话语 5 态与转移）自动判别为：**普适黄金铁律 (`UNIVERSAL`)**、**顶尖进阶 (`TOP_TIER`)**、**风格分叉 (`STYLE_FORK`，严禁一刀切)**、温和相关与中性项。
   - **视角 3（完全无监督发现，零评分/零题材词参与）**：24 维 NMF 语义场分解、三套 100 维 PPMI-SVD 专属词向量（全库 / 精华 / 去精）、35 维纯形式 PCA + K-Means **7 大无监督文风原型聚类**，以及**同原型内部「高分神作 vs 平庸作」分水岭**分析。
   - **视角 4（语言实操层）**：跨 12 赛道 Stouffer Meta-Z 去题材混淆的 6 词性槽词库与 3 类句法强搭配、`5×5` 话语状态马尔可夫转移矩阵、开篇前 800 字 5 型钩子胜率，并生成 100% 离线单文件交互式裁决工作台（`semantic_workbench.html`）导出 `mcp_style_decision.json`。
4. **阶段三 · 生产级轻小说写作辅助 MCP Server (`lightnovel-mcp`)**
   - 遵循 **方案 A（「文风原型 × 题材语汇」正交解耦矩阵）**，支持热加载 `mcp_style_decision.json`，兼容 `mcp` 2.x (`MCPServer`) 与 1.x (`FastMCP`)，零 `stdout` 污染。
   - 暴露 **10 个 Tools + 2 个 Resources + 3 个 Prompts**，形成「立项蓝图 → 精华范文校准 → 写中双语料词向量换词 → 初稿双引擎零循环体检（人类网文去味 + 现代 LLM AI 味专项雷达）→ 精修迭代」完整写作闭环。

```mermaid
flowchart LR
    U["用户合法本地语料\n<DATA_ROOT>"] --> P1["阶段一: 分类与三套对照\nextract_features / classify_novels\nmatch_bangumi / split_by_bangumi"]
    P1 --> P2["阶段二: 四视角防循环语义分析\nsemantic_extract / semantic_analyze\nexport_semantic_workbench"]
    P2 --> DB["SQLite 语义库 + 100维词向量\n+ mcp_style_decision.json"]
    DB --> MCP["阶段三: lightnovel-mcp\n10 Tools · 2 Resources · 3 Prompts"]
    MCP --> AI["任意支持 MCP 的 AI 客户端\n写作定调 · 换词 · 体检 · 精修"]
```

---

## 目录结构

```text
lightnovel-style-mcp/
├── common.py                       # 编码修复、标题/别名解析、通用清洗与路径环境变量入口
├── taxonomy.py                     # 12 大主分类、领域词典、正交轴与 50 维副标签（可选加载本地锚点）
├── extract_features.py             # 步骤 1：流式多点采样正文并计算文体数值特征
├── classify_novels.py              # 步骤 2：规则 + 词典 + 正交轴 + TF-IDF 半监督集成双阶段分类
├── extract_classified.py           # 步骤 3：无损解压归档与目录索引生成
├── audit_classification.py         # 分类质量抽检与冲突排查工具
├── generate_report.py              # 分类汇总统计报告生成
├── query_catalog.py                # SQLite 语料索引检索 CLI
├── fetch_bangumi_archive.py        # Bangumi 官方公开离线快照下载与解析
├── match_bangumi.py                # 繁简归一四级去重匹配引擎
├── split_by_bangumi.py             # 五通道零循环偏差三套语料切分与硬链接构建
├── score_and_split.py              # 14 项纯文本计算文笔指标提取
├── compare_corpora.py              # 三套对比与去混淆 Monroe Log-Odds 词义分析
├── export_review_pack.py           # 生成离线人工审阅包 (CSV + HTML)
├── apply_review.py                 # 回写人工审阅覆写
├── semantic_extract.py             # 阶段二：多进程词性标注、物理信息熵、话语5态与实词流提取
├── semantic_analyze.py             # 阶段二：四视角交叉验证、NMF、PPMI-SVD 词向量与 7 原型聚类
├── export_semantic_workbench.py    # 阶段二：生成离线交互式多视角裁决工作台与详报
├── config_examples/                # 全部采用代称的本地可选配置模板 (*.example.json)
├── scripts/
│   └── export_lite_db.py           # 从完整本地库一键构建 <=20MB 零版权脱敏精简统计底座
├── pretrained_data/                # 开箱即用的 12.00 MB 零版权预训练统计底座（全匿名、零原文）
│   ├── metadata/
│   │   ├── catalog.db              # 精简脱敏 3,777 部数值指纹与分类/分层元数据 (1.05 MB)
│   │   ├── semantic.db             # 四视角交叉验证、7大原型、马尔可夫矩阵与词性/搭配统计 (3.03 MB)
│   │   └── ln_embeddings.npz       # 三套 100 维无损 float32 PPMI-SVD 词向量 (7.91 MB)
│   └── semantic/
│       └── mcp_style_decision.json # 默认生效的方案 A 正交解耦风格裁决配置 (7 KB)
└── mcp_server/
    ├── ln_engine.py                # 核心多维文风、长度校准信息熵、反LLM AI味雷达与词向量引擎
    ├── ln_mcp_server.py            # 生产级 MCP Server (10 Tools / 2 Resources / 3 Prompts)
    ├── cli.py                      # 脱离 MCP 客户端的独立命令行调试工具
    ├── mcp_call.py                 # Windows PowerShell 零引号陷阱 MCP stdio 协议调用桥接
    ├── generate_demo_fixture.py    # 零版权合成演示数据集生成器
    ├── test_mcp_suite.py           # 真实 MCP stdio 协议端到端自动化测试套件
    └── mcp_config.example.json     # 通用 MCP 客户端挂载配置模板
```

---

## 快速开始（内置 12 MB 预训练底座，克隆即用）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 直接使用内置预训练统计底座（无需自备语料）

仓库已内置脱敏精简统计库 `pretrained_data/`（合计 **12.00 MB**，完整保留 3,777 部样本的 7 大文风原型分布、6 词性槽 Log-Odds 词库、5×5 话语马尔可夫转移矩阵与 100 维双语料词向量，且零版权原文）。`ln_mcp_server.py` 与 `cli.py` 默认会自动探测并挂载该目录：

```bash
# 直接调用独立 CLI（自动加载 ./pretrained_data）
python mcp_server/cli.py list
python mcp_server/cli.py word 愤怒
python mcp_server/cli.py blueprint --category romcom --archetype 1 --opening
python mcp_server/cli.py aicheck your_draft.txt

# 在真实 3,777 部脱敏简化库上运行全部 10 Tools + 2 Resources + 3 Prompts 的 MCP stdio 端到端测试
python mcp_server/test_mcp_suite.py --data-root ./pretrained_data --work-a Work_1459 --work-b Work_1843
```

> 注：在 `pretrained_data/` 精简模式下，`find_reference_excerpts` 会优雅降级为仅返回匿名代称与完整语言学风格指纹（不返回原文片段）；其余 9 个核心写作/体检/换词/反 AI 味工具与完整本地库逐位 100% 精度一致。

### 3. 运行零版权合成夹具独立测试（可选）

也可在临时目录自动构建合成演示数据集，校验全部 **10 个 Tools、2 个 Resources、3 个 Prompts**：

```bash
python mcp_server/test_mcp_suite.py
```

---

## 挂载到 AI 客户端 (MCP)

参考 [mcp_server/mcp_config.example.json](mcp_server/mcp_config.example.json)，将占位符替换为你的本机 Python 路径与仓库路径即可开箱挂载内置 `pretrained_data/`（也可把 `--data-root` 与 `LIGHTNOVEL_DATA_ROOT` 指向自行分析生成的本地合规数据目录）：

```json
{
  "mcpServers": {
    "lightnovel-mcp": {
      "command": "<PYTHON_EXECUTABLE>",
      "args": [
        "<REPO_ROOT>/mcp_server/ln_mcp_server.py",
        "--data-root",
        "<REPO_ROOT>/pretrained_data"
      ],
      "env": {
        "PYTHONIOENCODING": "utf-8",
        "LIGHTNOVEL_DATA_ROOT": "<REPO_ROOT>/pretrained_data"
      }
    }
  }
}
```

### MCP 暴露工具一览

| 类型 | 名称 | 功能说明 |
|---|---|---|
| Tool | `list_styles_and_genres` | 列出 12 大题材赛道、7 大无监督文风原型与生效裁决配置 |
| Tool | `get_writing_blueprint` | 按题材 + 原型（或目标参考作）生成动态神作参数蓝图与避雷词表 |
| Tool | `audit_draft` | 0–100 零循环草稿体检（长度校准信息熵、段落起伏、话语5态、风格漂移与病句定位） |
| Tool | `semantic_word_smith` | 100 维双语料词向量换词器（同步输出精华独有近邻与去精陈词预警） |
| Tool | `check_cliches_and_collocations` | 跨 12 赛道硬套话、超频水词、赛道陈旧搭配与标点刷屏逐段扫描 |
| Tool | `detect_ai_flavor` | 现代 LLM AI 味专项雷达（基于人类精华 P5/P95 实证标定：捕捉词汇坍塌、标点死水、同构比喻、美剧微表情、冷淡悬停与理性公文腔） |
| Tool | `find_reference_excerpts` | 按多维条件从本地语料库检索风格参考片段 |
| Tool | `compare_style_fingerprint` | 两部作品或「草稿 vs 参考作」12 维语言学指纹对拍 |
| Tool | `suggest_discourse_rhythm` | 6 类写作场景的话语 5 态（`D/A/I/S/E`）段落节拍编排 |
| Tool | `query_pos_lexicon` | 查询 6 词性槽与 3 类句法强搭配的跨赛道 Log-Odds 对照 |
| Resource | `lightnovel://decision` | 读取当前生效的 `mcp_style_decision.json` |
| Resource | `lightnovel://archetypes` | 读取 7 大无监督纯文风原型画像与同原型神作纠偏参数 |
| Prompt | `draft_lightnovel_chapter` / `polish_draft_to_elite` / `design_opening_hook` | 端到端创作、精修去味与开篇钩子设计工作流模板 |

---

## 使用自有合法语料运行全量三阶段管道

将你的合法中文文本压缩包放在 `<DATA_ROOT>/corpus_archive.zip`（或设置环境变量 `LN_ARCHIVE_PATH` 与 `LN_DATA_ROOT`），按需将 `config_examples/*.example.json` 复制为对应的本地配置后依次执行：

```bash
export LN_DATA_ROOT="./data"
export LN_ARCHIVE_PATH="./data/corpus_archive.zip"

# 阶段一：特征提取、分类与外部公开元数据对齐
python extract_features.py
python classify_novels.py
python fetch_bangumi_archive.py
python match_bangumi.py
python score_and_split.py
python split_by_bangumi.py

# 阶段二：多进程词性/话语提取、四视角防循环语义分析与交互裁决工作台
python semantic_extract.py
python semantic_analyze.py
python export_semantic_workbench.py

# 阶段三：启动 MCP Server
python mcp_server/ln_mcp_server.py --data-root "$LN_DATA_ROOT"
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
