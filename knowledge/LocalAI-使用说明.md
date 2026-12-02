# LocalAI 本地混合大模型与私有知识库指南

本工作站硬件配置为 **NVIDIA GeForce RTX 5070 Ti (16GB VRAM)** + **Intel Core Ultra 7 265KF (20 核)** + **64GB 系统内存**。

## 为什么采用混合显存 + 内存架构？
1. **日常极速任务（全显存）**：`qwen3:14b`（约 9.3GB）完全装入 5070 Ti 的 16GB GDDR7 显存中，配合 Flash Attention 与 Q8 KV Cache 压缩，适合日常对话、文件自动分类、语音问答与 RAG 摘要。
2. **重型推理任务（MoE 混合卸载）**：`qwen3:30b`（Qwen3-30B-A3B，每次仅激活 3B 参数）或未来放入 `E:\LocalAI\models\gguf\` 的 70B–120B MoE 模型，通过 `llama.cpp` 的 `-ot ".ffn_.*_exps.=CPU"` 参数，把高频访问的 Attention 层和 KV Cache 锁在 16GB 显存里，把稀疏专家权重留在 64GB 内存里，兼顾大模型智商与丝滑吞吐。

## 日常使用入口
- **Open WebUI（日常聊天 + 文档知识库 + 语音对话）**：`http://127.0.0.1:3000`
- **LocalAI 自动化中枢（硬件监控 + 自动监听 RAG + 桌面文件整理 + Whisper/TTS 助手）**：`http://127.0.0.1:8787`
- **私有知识库目录**：直接把 PDF / Word / Excel / Markdown / TXT 放入 `E:\LocalAI\knowledge\`，中枢会自动监听并完成向量化索引。
- **一键启动脚本**：`E:\LocalAI\scripts\start-all.ps1`
- **一键停止并释放显存**：`E:\LocalAI\scripts\stop-all.ps1`
