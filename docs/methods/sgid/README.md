# SGID 的 MSTAR 对抗净化适配

[复现方案与实验协议](../../research/paired_purification/复现方案与实验协议.md) · [论文](https://doi.org/10.1109/LGRS.2025.3542383)

低频子带使用条件 VP-SDE，反向采用 Euler–Maruyama，末步预测干净低频。高频子带使用三方向交叉注意力，最后逆 Haar 小波合并全图。低频训练通过预测高斯噪声实现方差加权的 score matching。

论文 ASEM 的自适应阈值在此使用多尺度 Harris 和尺度归一化 Laplacian 的密集软响应学习。辅助图由轻量卷积头重建，使用 L1 和 SSIM，高频端增加干净高频 L1 监督。阈值梯度、软选择方式、网络宽度和采样参数均为独立实现选择。推理只读待净化图。

## 服务器命令

由环境提供 MSTAR 数据、训练配对、固定测试缓存和冻结分类器权重。

```bash
CFG=configs/experiments/sgid/mstar_paired.yaml
python -X utf8 scripts/sgid/train.py --config "$CFG" \
  --set "paths.mstar=$MSTAR_ROOT" --set "training.adversarial_pairs=$TRAIN_PAIRS"

python -X utf8 scripts/sgid/evaluate.py --config "$CFG" \
  --set "paths.mstar=$MSTAR_ROOT" --set "paths.base_classifier=$CLASSIFIER" \
  --set "evaluation.standard_mstar_attack_run=$TEST_CACHE" \
  --set "diffusion.checkpoint=$CHECKPOINT"
```

完整版用 `sgid.variant=full`。消融在训练与评估时都改用 [低频配置](../../../configs/experiments/sgid/mstar_low_frequency.yaml) 或 [高频配置](../../../configs/experiments/sgid/mstar_high_frequency.yaml)，评估加载对应的权重。低频版在合成时沿用输入高频，高频版学习高频修正，完整版再启用关键点引导。默认 50 次模型调用包含 49 次反向更新和一次末步估计。续训用 `--set "training.resume=$LAST_CHECKPOINT"` 并增大 `training.max_steps`。

训练与评估产物按 `outputs/sgid/` 分目录保存，评估记录固定输入的分类、恢复前后像素误差及净化图。误差使用和分类相同的采样结果。
