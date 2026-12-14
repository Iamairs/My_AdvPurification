# DiLCA 的 MSTAR 对抗净化适配

[复现方案与实验协议](../../research/paired_purification/复现方案与实验协议.md) · [论文](https://doi.org/10.1016/j.eswa.2026.134703)

条件 DDPM 每步以受扰图作为额外输入。骨干融合多尺度空间卷积、Haar 子带细化，以及通道和空间注意力。瓶颈特征经投影计算对比损失。两次独立加噪来自同一张干净图，共用同一个受扰输入。消融组关闭对比损失，保留相同的两份扩散训练采样。

默认训练扩散 1000 步，推理使用 50 步 DDIM。评估时可使用 `--set purification.sampler=ddpm --set purification.sampling_steps=1000` 进行完整反向采样。骨干宽度、线性 beta 端点、投影头和温度为独立实现选择。批内其他样本参与对比，正式对照采用相同批量。

## 服务器命令

由环境提供 MSTAR 数据、训练配对、固定测试缓存和冻结分类器权重。

```bash
CFG=configs/experiments/dilca/mstar_paired.yaml
python -X utf8 scripts/dilca/train.py --config "$CFG" \
  --set "paths.mstar=$MSTAR_ROOT" --set "training.adversarial_pairs=$TRAIN_PAIRS"

python -X utf8 scripts/dilca/evaluate.py --config "$CFG" \
  --set "paths.mstar=$MSTAR_ROOT" --set "paths.base_classifier=$CLASSIFIER" \
  --set "evaluation.standard_mstar_attack_run=$TEST_CACHE" \
  --set "diffusion.checkpoint=$CHECKPOINT"
```

无对比消融在训练与评估时均使用 [对应配置](../../../configs/experiments/dilca/mstar_without_contrast.yaml)，评估加载该消融自己的权重。续训用 `--set "training.resume=$LAST_CHECKPOINT"` 并增大 `training.max_steps`。

训练和评估产物按 `outputs/dilca/` 分目录保存，评估记录固定输入的分类、恢复前后像素误差及净化图。误差使用和分类相同的采样结果。
