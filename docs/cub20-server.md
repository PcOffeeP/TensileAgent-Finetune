# `cub20` 主力训练机运行与目录说明

**失效条件：** 当主力训练机变更、`cub20` 的 GPFS 真实挂载路径（`/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace`）或 `/home/liuyang/workspace` 软链调整、Conda 环境拆分变化，或 `script/checks/output_guard.py` 软链守卫策略调整时，本文须同步更新。

---

## 1. 主机与 GPU 使用红线

- **SSH 入口**：`ssh liuyang@10.64.199.70`（主机名 `cub20`，需校园网/内网可达；无 Slurm 调度器）。
- **硬件规格**：4× NVIDIA A40（46 GB/卡），Driver `550.107.02`（CUDA 驱动上限 `12.4`）。
- **GPU 隔离红线**：GPU 2/3 长期被其他任务占用，**所有训练、推理、探针作业必须显式设置 `CUDA_VISIBLE_DEVICES=0`**（与 `config/eval_paths.json` 和 `docs/decisions/0009-streaming-4head-jev-route-b.md` 口径保持一致），作业前先运行 `nvidia-smi` 复核显存空闲。

---

## 2. 双盘分工与目录拓扑

`cub20` 严格区分**本地系统盘（仅放代码）**与 **GPFS 数据盘（放视频、模型、环境与产出）**：

### 2.1 代码仓库（本地系统盘）
- 路径：`/home/liuyang/TensileAgent-Finetune`（余量有限，严禁把大体积视频、预抽 PNG 或模型权重放进系统盘）。
- `data/` 下仅保留受 Git 管理的轻元数据（源表 CSV、三折划分、清单 JSON 等）。

### 2.2 大容量工作区（GPFS 数据盘）
- **真实路径**：`/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace`
- **便捷软链**：`/home/liuyang/workspace -> /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace`

```text
/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/
├── data/                       全量真实媒体（唯一媒体源）
│   ├── videos/                 110 个原始视频 (.mp4)
│   ├── roi/videos/             110 个 ROI 裁剪视频 (.mp4) ← 流式主线抽帧与回放数据源
│   └── sub_video/videos/       1,633 个历史子视频切片 (.mp4)
├── models/                     4 款本地 8B 基座模型（主力：Qwen3-VL-8B-Instruct）
├── miniconda3/envs/            3 套隔离环境（见第 3 节）
├── outputs/                    所有数据与训练产出
│   ├── phase1-timeline/        已审时间轴（如 dev-timeline-v2.json）
│   ├── phase1-dataset-fold0-r4/ Fold 0 12+4 流式生产数据包（frames/、*.jsonl、schedule.json、4×4 拼图）
│   └── ...                     历史 Ch3 对照基线（sft-fold0-v3-video16f 等）
├── cache/                      HuggingFace / Triton 等下载与编译缓存
└── tmp/                        临时目录
```

---

## 3. 三套 Conda 环境分工

位于 `/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/miniconda3/envs/`：

| 环境名 | 核心内容 | 适用任务 |
| :--- | :--- | :--- |
| `vlm-sft` | Python 3.11、PyTorch 2.5.1+cu124、transformers 4.57.6、peft、PIL | 流式数据脚本（`script.streaming_data.*`）与 Route B 四头训练（`script.jev_cls.*`） |
| `vlm-eval` | Python 3.12、vLLM 0.18.0 + cu128（适配 Driver 550.107.02） | 离线/历史基线 vLLM 推理评测 |
| `media-tools` | `ffmpeg`、`ffprobe` | 视频解码与逐帧抽帧工具链（调用抽帧脚本时须把 `media-tools/bin` 加入 `PATH`） |

---

## 4. 关键避坑与操作规则

1. **软链输出守卫（`script/checks/output_guard.py`）——最容易踩坑**：
   - `/home/liuyang/workspace` 是符号链接。仓库中所有调用 `assert_safe_output_path()` 的输出脚本（包括 `script.streaming_data.generate`、`extract_prefix`、`timeline_annotator` 等）都会**强制拒绝向软链父目录下写入**（报错：`refusing output under symlink parent directory`）。
   - **规则**：凡传给 `--output` / `--output-dir` 的路径，**必须传 GPFS 真实路径** `/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/...`（或系统盘真实非软链路径），不要传 `/home/liuyang/workspace/outputs/...`。
   - 只读输入参数（如 `--roi-dir`、`--timeline`）可传软链路径，但建议统一使用真实路径以免混淆；运行 `init_timeline` 时也应另选新文件路径，避免覆盖已审时间轴。
2. **GPFS 上运行 `pytest` 必须指定本地临时目录**：
   - GPFS 对 `os.fsync(dir_fd)` 返回 `EINVAL`，在 `cub20` 跑单测须加 `--basetemp=/tmp/pytest-liuyang`。
3. **训练精度红线**：
   - Route B 四头 LoRA 训练统一用 `bf16`，严禁 `--dtype float16` 解冻 `visual/merger`（无 GradScaler 会触发 NaN）。
4. **网络与模型下载**：
   - 节点直连 `huggingface.co` 超时，基座模型下载统一走 `modelscope.cn`；仓库 Git 远端直接同步 GitHub `origin/main`。

---

## 5. 常用命令速查

```bash
# 1. 拉齐代码至最新 main
cd /home/liuyang/TensileAgent-Finetune && git pull --ff-only

# 2. 生成流式数据包（--output-dir 必须传尚不存在的 GPFS 真实新目录，否则报 FileExistsError；并把 media-tools/bin 加入 PATH）
cd /home/liuyang/TensileAgent-Finetune
PATH=/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/miniconda3/envs/media-tools/bin:$PATH \
  /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/miniconda3/envs/vlm-sft/bin/python \
  -m script.streaming_data.generate \
  --timeline /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/phase1-timeline/dev-timeline-v2.json \
  --fold 0 --step 0.5 --recent-k 4 \
  --roi-dir /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/data/roi/videos \
  --output-dir /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/phase1-dataset-fold0-r4-new

# 3. 在 cub20 跑单元测试（同样需把 media-tools/bin 加入 PATH 供 test_extract_prefix 调用 ffmpeg/ffprobe，并用本地 /tmp 避开 GPFS fsync 限制）
cd /home/liuyang/TensileAgent-Finetune
PATH=/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/miniconda3/envs/media-tools/bin:$PATH \
  /gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/miniconda3/envs/vlm-sft/bin/python \
  -m pytest -q --basetemp=/tmp/pytest-liuyang script/streaming_data/tests
```
