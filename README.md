# LocalAI Hybrid Hub — 本地混合大模型 + 无审查模型中枢 / 私有知识库 / 自动化工作站

为 **16GB VRAM + 64GB RAM** 个人工作站（实测平台：RTX 5070 Ti 16GB + Intel Core Ultra 7 265KF + 64GB RAM）打造的 **100% 本地、零云端成本、支持无审查开源模型** 的一体化 AI 桌面客户端与自动化中枢。

## 核心特性

- **🔓 无审查对话 & 模型商店**：默认优先使用社区高口碑 `Abliterated / Dolphin` 开源无审查模型，内置一键拉取（含实时进度条）与 `llama.cpp` MoE 复用启动。
- **⚡ 16GB 显存 + 64GB 内存混合卸载**：日常 14B 稠密模型全吃显存飙 70+ tok/s；30B–120B 级 MoE 模型通过 `llama.cpp` 的 `-ot ".ffn_.*_exps.=CPU" --load-mode none` 将 Attention/KV 锁在显存、稀疏专家层放 64GB 内存，吞吐提升 3.5× 且仅占 ~2GB 显存。
- **🖥️ 原生 Windows 桌面端 `.exe`**：基于 `pywebview` (Edge WebView2) + `PyInstaller` 封装的 12MB 无黑框桌面应用，双击自动静默拉起全套后台服务。
- **📚 私有知识库混合 RAG**：自动监听 `knowledge/` 目录（支持 PDF / DOCX / XLSX / Markdown / TXT / 代码），融合 `bge-m3` 向量检索 + `SQLite FTS5` 关键词检索，带原文出处引用。
- **🗂️ 智能桌面 / 文件夹整理**：本地模型读取文件名与前段内容生成 **Dry-Run 预览方案** → 勾选确认执行 → 写入事务日志支持 **一键撤销回滚**，内置系统目录安全白名单。
- **🎙️ 本地 Whisper + TTS 语音中枢**：`faster-whisper` 本地转写 + 双模式 TTS（100% 离线 Windows SAPI / 可选 Edge 自然中文语音），并暴露标准 OpenAI `/v1/audio/*` 接口直接对接 Open WebUI。

## 本机实测性能（RTX 5070 Ti 16GB + Ultra 7 265KF + 64GB RAM）

| 模型 | 架构与量化 | 运行方式 | 实测生成速度 | 显存 (VRAM) | 内存 (RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B-Heretic-Q6_K`** | Qwen4 MoE 35B+PLE (近无损 Q6_K, 47.5GB) | `llama-server --n-cpu-moe 32` | **`50.9 tok/s`** | `~8.1 GB` 增量 | **`20.7 GB`** |
| **`Qwen3-Coder-Next 80B-A3B`** | 代码特化 MoE 80B (Q4_K_M, 45.2GB) | `llama-server --n-cpu-moe 38` | **`48.6 tok/s`** | **`15.1 / 16 GB`** | **`35.1 GB`** |
| **`Mistral-Small-Drummer-22B`** | 创作/RP 特化 Dense 22B (Q4_K_M, 12.4GB) | `llama-server` 全显存（建议 8K 上下文） | `45+ tok/s`（满显存） | `~13.5 GB` | `0 GB` |
| `huihui_ai/qwen3-abliterated:14b-v2` | Dense 14B (Q4, 9.0GB) | Ollama 全显存 | **`70.3 tok/s`** | `~8.7 GB` | `0 GB` |

## 项目结构

```text
├── desktop/
│   ├── launcher.py            # pywebview 原生桌面窗口启动器（静默管理后台服务）
│   ├── make_icon.py           # 生成多分辨率桌面应用图标
│   └── build-exe.ps1          # PyInstaller 一键打包 LocalAI-Hub.exe
├── hub/
│   ├── app/
│   │   ├── main.py            # FastAPI 统一后端 + OpenAI 兼容语音/聊天接口
│   │   ├── model_catalog.py   # 无审查开源模型目录 + 流式拉取 + Ollama GGUF 复用解析
│   │   ├── rag_engine.py      # SQLite FTS5 + bge-m3 混合 RAG 与目录实时监听
│   │   ├── organizer.py       # 智能文件分类整理（Dry-Run 预览 + 事务日志一键撤销）
│   │   ├── voice_engine.py    # faster-whisper 本地转写 + 离线/Edge 双模 TTS
│   │   ├── llm_client.py      # Ollama / llama-server 统一推理客户端
│   │   ├── system_monitor.py  # GPU/VRAM/RAM/服务状态实时监控
│   │   └── config.py          # 配置管理
│   ├── static/index.html      # 零外部 CDN 依赖的离线暗色控制台 UI
│   └── pyproject.toml         # Hub Python 依赖
├── open-webui/
│   └── docker-compose.yml     # 备用 Docker Compose 配置（默认推荐轻量原生 uv 运行）
├── scripts/
│   ├── start-all.ps1          # 一键启动 Ollama + Hub + Open WebUI
│   ├── stop-all.ps1           # 一键停止所有服务并释放显存/内存
│   ├── start-llama-moe.ps1    # llama.cpp MoE 显存+内存混合卸载启动脚本
│   └── benchmark.ps1          # 速度与显存/内存分布基准测试
├── knowledge/
│   └── LocalAI-使用说明.md    # 示例知识库文档
└── *.bat                      # Windows 双击快捷启动脚本
```

## 快速开始

1. 准备便携版 `Ollama` 放入 `bin/ollama/`，CUDA 版 `llama.cpp` 放入 `bin/llama.cpp/`。
2. 安装依赖：
   ```powershell
   cd hub && uv venv --python 3.12 .venv && uv pip install --python .venv\Scripts\python.exe -r pyproject.toml
   cd ..\open-webui && uv venv --python 3.12 .venv && uv pip install --python .venv\Scripts\python.exe open-webui
   ```
3. 打包桌面端 `.exe`（可选）：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\desktop\build-exe.ps1
   ```
4. 双击 `LocalAI-Hub.exe` 或 `启动全部服务.bat` 即可启动。
