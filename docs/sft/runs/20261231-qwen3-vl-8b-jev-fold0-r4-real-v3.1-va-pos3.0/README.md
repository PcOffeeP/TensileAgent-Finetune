# Fold 0 `Qwen3-VL-8B-Instruct` Route B 四头 Jev v3.1 反面边界对照归档：`va_pos = 3.0`（2026-12-31）

**失效条件：** 仅作为 `--video-anomaly-pos-weight = 3.0` 过权崩溃边界的历史反例归档保留，不用于部署或在线回放。

---

## 1. 实验定位与配置（[`train_meta.json`](train_meta.json)）

- **实验定位**：与 [`v3.1-va-pos2.0`](../20261231-qwen3-vl-8b-jev-fold0-r4-real-v3.1-va-pos2.0/README.md) 同期在 `cub20` GPU 1 上运行的权重上限探针（除 `video_anomaly_pos_weight = 3.0` 外全部数据与超参完全一致，代码 `30dcbfc`）。
- **耗时与显存**：总耗时 **`6,957.87 s`**（115 min 58 s），`peak_alloc_mib = 21,203.8 MiB`，`peak_reserved_mib = 23,824.0 MiB`。

---

## 2. 离线验证结果与结论（`best_epoch = 5`，[`validation.json`](validation.json)）

- **`state`（3 类）**：准确率暴跌至 `57.20%`，宏 F1 `0.4300`（`未断裂 0.5739` / `发生断裂 0.6050` / `无法判断 0.1111`），混淆矩阵 `[[66, 47, 3], [41, 72, 1], [7, 5, 1]]`（未断裂误报飙升至 `47/116 = 40.5%`）。
- **`post_fracture.end_to_end`**：`mode 31.3% / site 22.9% / joint 15.1%`。
- **`pre_fracture`**：预警准确率 `73.2%`，韧性命中源跌至 `1/10`。
- **辅助头全面退化**：`视频异常` AUROC 跌至 `0.6262`（`P 21.1% / R 15.4% / F1 0.178`），`界面分离` 复材 AUROC 跌至 `0.7313`（F1 `0.323`），非复材误报 `0/128`。
- **结论**：`video_anomaly_pos_weight = 3.0` 显著过权并反向破坏共享主干表征，确认 `2.0` 为有效平衡点，不再继续放大该权重。

---

## 3. 归档清单与 SHA-256

远端目录：`cub20:/gpfs/ipfs/LLM_files/xxt_models/liuyang_workspace/outputs/jev-fold0-r4-real-v3.1-va-pos3.0/`

| 文件 | SHA-256 | 是否入 Git |
| :--- | :--- | :---: |
| [`adapter_config.json`](adapter_config.json) | `e76cf6f45f8dad59233b233939c26481fad67e89519cffb77756df99c340d135` | 是 |
| [`train_meta.json`](train_meta.json) | `7122a74e29f45887f76dcd80bac6d3769aa8eee95e116bb0bb6b2aaa16c0bf33` | 是 |
| [`validation.json`](validation.json) | `002843a83dc3d9dbee371c2573701ad6399955cfddb2b70f180c152c8aee1663` | 是 |
| [`val_predictions.jsonl`](val_predictions.jsonl) | `5ea7dea4ec01c0c30bc7ef1337567d87105a85f4c1c0f26b979464d1ac37b43f` | 是 |
| [`trainer_log.jsonl`](trainer_log.jsonl) | `e00e53e7aea6edd75220ab33ca86368ce38c5f7bc0ef7929728057f59772b5f2` | 是 |
