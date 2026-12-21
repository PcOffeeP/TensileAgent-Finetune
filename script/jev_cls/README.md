# `script/jev_cls`：Route B 四头 Jev 线性分类模型、全 `bf16` LoRA 训练校准与实时推理服务

**失效条件：** 当 [DEC-009](../../docs/decisions/0009-streaming-4head-jev-route-b.md) 变更 `tensile-jev-4head/2` 契约版本、四头词表（含 4 维 `aux` 独立 Sigmoid 开关）、`Qwen3-VL-8B-Instruct` 主干、训练数据强制字段（`frame_timestamps` / `t_end`）或 `cub20` 推理/训练环境栈（`vlm-sft`）时，本模块与本说明须同步更新。

---

## 1. 模块定位与文件分工

本模块是 [DEC-009](../../docs/decisions/0009-streaming-4head-jev-route-b.md) 确立的新主线模型与服务层（旧离线生成式 QLoRA 见 [`script/five_label/five_label_sft/README.md`](../five_label/five_label_sft/README.md)，已封存为 Ch3 对照组）：

| 文件 | 核心职责 |
| :--- | :--- |
| `schema.py` | 公开契约 `tensile-jev-4head/2`（`HEAD_SPECS` 含 4 维独立 Sigmoid `aux`：`视频异常 / 界面分离 / 未夹紧 / 爆炸性断裂`、`DISABLED_SLOTS = ()`、`schema_sha256()`）及推理门控 `decode_and_gate_predictions()`（非复材 `界面分离` 输出 `不适用`，其余 3 项独立解码；四阶段 `unfractured / pre_fracture_warning / fracture_event / uncertain` 与 `script/streaming_data/derive_labels.py` 逐项一致） |
| `runtime.py` | 训练、服务与探针共享的 `encode_video()`：传入 `frame_timestamps` 时向 `Qwen3VLProcessor` 注入微秒级真实 `video_metadata`（单帧走图像输入，多帧走视频输入，传入 `t_end` 时同时校验 `frame_timestamps[-1] <= t_end`）；省略时间戳时回退 24 fps 连续序号（训练/验证入口已强制必填，服务端与探针暂允许省略） |
| `model.py` | `Qwen3VLMultiHeadJev`：摘除生成式 `lm_head`，挂载 4 个并行分类线性头并做中文标签语义先验初始化；支持全 `bf16` LoRA 与可选解冻视觉/merger 层，显式拒绝 `float16` 下解冻 `visual/merger` 防止无 GradScaler 产生 NaN |
| `train.py` | 严格三折防泄漏数据加载 `load_rows()`（复用 `DEC-007` 排除守卫、强校验 `candidate_id` 与 `manifest.json` 来源一致、动态按 `HEAD_SPECS["aux"]["labels"]` 校验 4 维 `aux` / `aux_mask`、**强制要求每行携带 `t_end` 与 `frame_timestamps`** 防静默退回 24 fps）、掩码多头损失训练与验证集温度校准 CLI |
| `eval_metrics.py` | 四头离线/在线指标聚合（断裂检测、颈缩预警提前量、`delamination` / `unclamped` / `explosive_fracture` 二分类统计、屏蔽行跳过、支持标量及 `aux` 逐维向量温度缩放的 `fit_temperature()` / `probabilities()`） |
| `serve_fastapi.py` | 实时流式推理 HTTP 服务（`GET /v1/tensile/contract` 暴露 `tensile-jev-4head/2` 身份、`schema_sha256` 与 `stub_mode`；`POST /v1/jev/predict` 支持 `2..16` 实帧短前缀，强制必填递增 `frame_timestamps` 与可选 `t_end` 因果校验；未配 `JEV_ARTIFACT_DIR` 默认返回 `503`，仅显式设 `JEV_STUB_MODE=1` 且未设 `JEV_ARTIFACT_DIR` 时启用离线联调挡板） |
| `probe_cub20.py` | `cub20` GPU 0 轻量实机探针（去 `lm_head`、语义初始化、单次前向计时与不含优化器状态的前向+反向显存峰值自检） |

## 2. 常用命令

```bash
# 本机 Mac 运行非 PyTorch 契约/防泄漏/指标单测
.venv/bin/python -m pytest -q script/jev_cls/tests

# 训练机 cub20（严禁碰 GPU 2/3，务必加 CUDA_VISIBLE_DEVICES=0）运行全量 PyTorch 测试与探针
CUDA_VISIBLE_DEVICES=0 ~/workspace/miniconda3/envs/vlm-sft/bin/python -m pytest -q script/jev_cls/tests
CUDA_VISIBLE_DEVICES=0 ~/workspace/miniconda3/envs/vlm-sft/bin/python -m script.jev_cls.probe_cub20 \
  --model-path /home/liuyang/workspace/models/Qwen3-VL-8B-Instruct
```
