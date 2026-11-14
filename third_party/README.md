# 第三方代码来源与适配

精确版本、URL、路径及许可证位置保存在 [sources.json](sources.json)。运行 `python -X utf8 scripts/common/fetch_sources.py` 可恢复固定提交；不会覆盖已修改的 checkout。

| 来源 | 本工程用途 | 许可证/注意事项 |
|---|---|---|
| [NVlabs/DiffPure](https://github.com/NVlabs/DiffPure) | 原始 DDPM 净化流程、模型参数与预处理核对 | 保留 NVIDIA 原许可证，使用/分发按原文件约定 |
| [SmartDSP2024/RRPD](https://github.com/SmartDSP2024/RRPD) | DPM、随机 logits 专家融合与训练协议核对 | 未发现仓库顶层许可证；部分文件包含 NVIDIA 声明，不能自行宣布整个仓库为 MIT |
| [openai/guided-diffusion](https://github.com/openai/guided-diffusion) | 实际调用 UNetModel、GaussianDiffusion、训练损失与 DDPM 采样 | MIT，保留许可证 |
| [JK-the-Ko/SAR-CAM](https://github.com/JK-the-Ko/SAR-CAM) | 实际调用原 Model、TVLoss，重建其教师训练任务 | MIT，保留许可证；当前无发布预训练权重 |
| [malshaV/sar_transformer](https://github.com/malshaV/sar_transformer) | 原TransSARV2、发布model.pth及精确test.py预处理 | MIT，固定提交及权重SHA；仅移除无用mmcv导入 |
| [fra31/auto-attack](https://github.com/fra31/auto-attack) | 真正执行官方rand预设，APGD-CE/DLR与EOT | MIT，固定提交 |
| [jialinlvcn/SGCIF-VAE](https://github.com/jialinlvcn/SGCIF-VAE) | 原始Top-k裁剪、ViG、VAE/WRM/BN、配套ResNet与发布AT/TR损失及训练PGD | MIT，固定11125c64；AT/TR权重另下载并校验SHA256 |

上游 checkout 保持未修改。兼容逻辑集中于 `src/advpur/common/models/upstream.py`：

1. guided-diffusion 用私有模块命名加载，防止与其他版本冲突。
2. 旧内层自定义 checkpoint 会将冻结参数传给 autograd.grad，导致完整链白盒攻击报错。适配器令内层直接调用函数，采样器改由 PyTorch 非重入式 checkpoint 控制显存；数学前向保持一致。测试验证上游 DDPM 数值/输入梯度及真实冻结 UNet 梯度。
3. SAR-CAM 的 `model_parts` 旧式绝对导入只在加载时设置临时别名，随后恢复原 sys.modules，避免污染其他方法。

SGCIF-VAE适配单列于 `src/advpur/methods/sgcif_vae/source.py`：只改写导入目标，按私有包名执行原模型/HSIC/损失定义；从原训练辅助文件提取advt/trades，避免引入其他基线和日志依赖。核心文件UTF-8文本摘要固定核验。保留原BN、原参数初始化和数值运算次序。`check_consistency.py` 另外直接执行未经AST改写的原sg.py和loss_fns.py，核对前向、AT/TR总损失及梯度。模型源码未改动，不需要为本适配器升级共享环境到作者requirements中的Torch2.8。

新增SDE适配从固定DiffPure源文件AST原样加载RevVPSDE定义，保留原漂移/扩散/score公式，避免导入无关CLI依赖。score-sde原NCSN++/EMA按原模块加载；可显式选择其PyTorch参考算子，保留原CUDA后端。TransSAR只移除未引用的ConvModule导入并临时隔离旧arch命名；没有伪造网络模块。所有兼容处理均位于自有代码，上游文件保持未改。

DiffPure 和 RRPD 上游仓库用于来源审计，不会直接运行其旧主程序。新工程统一数据/日志/攻击；算法专属行为与偏差见方法文档。SAR-ADP 没有可核验的完整官方仓库，当前是按论文实现的 SAR-CAM 分支，不能用该仓库列表表示已取得 SAR-ADP 官方代码。
