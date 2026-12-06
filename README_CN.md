# 🎮 BiWM：双向自回归视频世界模型

[English](README.md)

> **首个开源双向自回归视频世界模型训练框架。**

BiWM 是一个极简的 Video World Model 训练框架：将预训练双向视频扩散模型分两阶段训练为动作可控、分块自回归的世界模型。

1. Stage 1：相机控制微调，支持 81 类离散相机动作。
2. Stage 2：少步 DMD 蒸馏，实现逐块自回归生成。

BiWM 按时间顺序逐块进行因果自回归生成，并在当前块与可见历史之间使用双向注意力。模型统一支持 T2V、I2V 和 V2V 条件。

<p align="center">
  <a href="https://arxiv.org/abs/2606.10135"><img src="https://img.shields.io/badge/arXiv-2606.10135-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2606.10135"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Paper-FFD21E?style=for-the-badge&logoColor=black" alt="HF Paper"></a>
  <a href="https://huggingface.co/datasets/shaohao011/BiWM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-FFD21E?style=for-the-badge&logoColor=black" alt="HF Dataset"></a>
  <a href="assets/wechat.jpg"><img src="https://img.shields.io/badge/WeChat-07C160?style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-7C3AED?style=for-the-badge" alt="License"></a>
</p>

## 整体流程

[![BiWM 论文图 1：两阶段训练流程](https://arxiv.org/html/2606.10135v4/figures/overview.png)](https://arxiv.org/html/2606.10135v4#S0.F1)

1. **相机控制微调。** 在预训练双向视频扩散模型上加入相机动作控制。
2. **少步 DMD 蒸馏。** 将相机条件教师蒸馏为逐块生成的学生模型，保留当前块与可见历史之间的双向注意力。

![BiWM 与 minWM 的训练阶段和逐块推理注意力对比](assets/biwm-vs-causal-rollout.svg)

**两者都按时间顺序逐块进行因果自回归生成。** 去噪当前块时，BiWM 让可见历史 token 关注当前块，并重算历史的中间特征。[minWM 的 Causal Forcing 流程](https://arxiv.org/abs/2605.30263)复用固定的历史 KV。两者已经生成的潜变量和输出帧都保持不变。图中对比的是 BiWM 的两阶段主流程和 minWM 的四阶段流程。[MiniMax-H3 适配](h3/README.md)采用独立的三阶段流程。

<a id="最新动态"></a>

## 📢 最新动态

- **2026-11-10** · BiWM 新增 [MiniMax-H3 支持](h3/README.md)，首批开放基于 ProPE 的相机控制微调，后续计划发布 H3 微调权重。
- [LynnReal-Omni](https://github.com/LynnReal-AI/LynnReal-Omni) 采用 BiWM 框架进行自回归视频生成。
- [ArgsWorld](https://arxiv.org/abs/2611.28792) 在训练自回归 3D 场景模型时，沿用 BiWM 和 Self Forcing 的训练方式，让学生模型在自身生成的序列上进行训练。
- [EvoWorld](https://arxiv.org/abs/2611.06748) 在 BiWM 的分段自回归建模方式上开展研究，探索当前视野之外的世界演化。
- 综述 [*Reading, Writing, Sharing, and Interacting with the World through Video*](https://arxiv.org/abs/2610.31668) 将 BiWM 收录进其[领域里程碑时间线](https://vid-gen.github.io/video-world-model-survey/assets/timeline/)。

## Demo

https://github.com/user-attachments/assets/e0f8de57-bc5e-4377-9db5-1dc581eacf03

## 支持模型

**2026-11-10：新增 MiniMax-H3 架构适配。** 本次先发布仅保留 ProPE 相机注入的
第一阶段 flow-matching 训练代码，支持 LoRA / 全参微调，不包含手势条件和辅助损失。
H3 按三阶段推进：相机训练 → FramePack v2v LoRA 适配 → 双向自回归 DMD。
**2026-11-11：新增 H3 第二阶段 [FramePack v2v 实现及配置](h3/FRAMEPACK.md)。**
已在 8×H200 上完成新增 1000 次更新、完整 Live1010 检查点及 8 个原生 158 帧验证案例。
后段几何和视角偏移仍存在；当前验证训练功能，不宣称画质收敛。
[H3 第三阶段 DMD 实现](h3/DMD.md)包含原生 teacher 预检、完整 critic 的自回归蒸馏和完整状态保存。**2026-11-12：8×H200 从 G20/C105 完整状态新增 30G/150C，达到 G50/C255**，无额外预热。G21/G35/G50 各完成 8 个原生 158 帧案例，本轮 96 个 MP4 均通过独立完整性检查；G50 的模型、两套 FP32 Adam、RNG 和数据游标已在全部 8 卡逐位一致恢复。与 G20 抽样对照，部分场景的后段内容和清晰度改善，雪地人物保留到末帧；但人物身份/服装/动作、镜头和布局仍偏离 GT，不宣称画质收敛。验证范围见 [说明](h3/DMD.md)。
环境、数据和运行方式见 [H3 使用说明](h3/README.md)。

| Backbone | Stage 1 | Stage 2 DMD |
|---|:---:|:---:|
| Wan2.1-1.3B | ✅ | ✅ |
| Wan2.2-TI2V-5B | ✅ | ✅ |
| HunyuanVideo-1.5-8B | ✅ 相机文本 / 离散动作 | ✅ |
| LTX-Video 2.3-22B | ✅ | ✅ |
| MiniMax-H3-33B | ✅ ProPE 相机 FM；FramePack v2v | H3 第三阶段实验性支持；G50/C255、原生视频及完整恢复验证通过 |

## 安装

Wan 与 HY15/LTX23 建议使用独立环境。

```bash
# Wan2.1 / Wan2.2
conda create -n biwm-wan python=3.10 -y
conda activate biwm-wan
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.44.2 diffusers==0.31.0 accelerate==1.13.0 \
  tokenizers==0.19.1 numpy==1.26.4 peft==0.19.1 torchao==0.17.0 \
  easydict decord einops safetensors imageio imageio-ffmpeg opencv-python
```

```bash
# HunyuanVideo-1.5 / LTX-Video 2.3
conda create -n biwm-hy15 python=3.10 -y
conda activate biwm-hy15
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.56.0 diffusers==0.35.0 torchao==0.15.0 \
  decord einops safetensors imageio imageio-ffmpeg opencv-python
```

HY15 使用 Qwen2.5-VL，LTX23 使用 Gemma-3。HY15 细节见 [环境说明](hunyuan/ENV_SETUP.md)。

## 数据

从 [Hugging Face 下载数据集](https://huggingface.co/datasets/shaohao011/BiWM)。

```bash
hf download shaohao011/BiWM --repo-type dataset --local-dir dataset
tar -xf dataset/videos_syn.tar -C dataset
tar -xf dataset/videos_real.tar -C dataset
```

每条 JSON 数据包含场景 `caption` 与 `action_frames`；`action_label = translation * 9 + rotation`，共 81 种组合动作。

## 训练

```bash
# Wan2.2；Wan2.1 使用 scripts/wan21 下的对应脚本
bash scripts/wan22/stage1_pretrain.sh
STAGE1_DIR=./logs/wan22/stage1 bash scripts/wan22/stage2_dmd.sh

# HunyuanVideo-1.5 离散动作
bash scripts/hy15/stage1_action.sh
STAGE1_DIR=./logs/hy15/stage1_action bash scripts/hy15/stage2_dmd_action.sh

# LTX-Video 2.3
export LTX2_CKPT=./ckpts/LTX-Video-2.3/ltx-2.3-22b-dev.safetensors
export GEMMA_PATH=./ckpts/LTX-Video-2.3/google/gemma-3-12b-it-qat-q4_0-unquantized
bash scripts/ltx23/stage1.sh
STAGE1_DIR=./logs/ltx23/stage1 bash scripts/ltx23/stage2_dmd.sh
```

常用覆盖变量：`BIWM_VIDEO_DIR`、`BIWM_CAPTION_JSON`、`OUTPUT_DIR`、`PYTHON_BIN`、`MAX_TRAIN_STEPS`、`CHECKPOINTING_STEPS`。

H3 使用独立环境及预编码相机数据，见 [H3 使用说明](h3/README.md)。
其第二阶段先合并原 SolarWM 相机 LoRA，再训练新的 LoRA 和 FramePack 历史压缩器；
准备数据、短测、完整状态续训及原生视频验证见 [FramePack 使用说明](h3/FRAMEPACK.md)。

## 引用

```bibtex
@article{rui2026biwm,
  title={{BiWM}: Advancing Open-Source Interactive Video World Models with Bidirectional Autoregression},
  author={Rui, Shaohao and Mao, Xiaofeng and Zhang, Zhanyu and Lin, Peijia and Zhu, Yansong and Zhang, Yibo and Wan, Haibin and Ma, Weijie},
  journal={arXiv preprint arXiv:2606.10135},
  year={2026}
}
```

## 致谢与许可

基于 [FastVideo](https://github.com/hao-ai-lab/FastVideo)、[minWM](https://github.com/shengshu-ai/minWM)、[Wan](https://github.com/Wan-Video/Wan2.2)、[HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) 与 [LTX-Video](https://github.com/Lightricks/LTX-Video) 构建。

项目采用 [Apache License 2.0](LICENSE)。
