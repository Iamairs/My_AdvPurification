# MSTAR 属性散射中心提取

这个目录可以独立运行。输入原始 MSTAR SOC Phoenix 文件，输出散射中心的坐标、复系数和重构图。点模型支持估计频率指数 `alpha`，可选线段模型额外估计长度和方向。提取过程使用复数数据，保留幅度和相位。

## 运行

在项目根目录执行以下命令。已有 `cv_env` 满足依赖时可以直接运行。

```powershell
python -m pip install -r asc_extraction/requirements.txt
python -m asc_extraction 'F:/Dataset/MSTAR/AConvNet_Mstar/soc/raw/train/2S1/HB19377.000' --preview
python -m unittest asc_extraction.test_extraction -v
```

- `--method peaks|clean|greedy|relax|omp_relax|fista_relax|joint_relax` 切换算法。默认 `relax`，提取至多 12 个中心。`--count` 可以同时用于小预算提取和不同中心数量的对照。
- `fista_relax` 先做复数稀疏反卷积，用峰值初始化中心。扩展实验按开发集选择 `--sparse-penalty 0.15`。`joint_relax` 在固定 `α=0` 的点 RELAX 后同时优化全部位置。
- `--estimate-alpha` 放开频率指数，范围为 `[-2, 2]`。默认固定为 0，真实数据上的依据见实验报告。
- `--line-atoms` 用含 `sinc` 包络的线段响应。`--range-axis x|y` 指定频率模型的距离向，默认使用原生行轴 `y`。
- `--holdout 0.2` 随机保留带内 20% 的复数频谱格点用于验证。正常提取使用默认值 0，拟合可用的全部带内频点。
- `--out` 可指定新目录。相对路径从项目根目录解析，默认输出到 `outputs/asc_extraction/<method>/<时间>/`。

| 输出 | 内容 |
| --- | --- |
| `fit.json` | 原文件、几何与窗口配置、误差、收敛次数及各中心的参数 |
| `arrays.npz` | 原始复图、重构复图、复数残差、参数矩阵和复系数 |
| `preview.png` | 可选诊断图，三列共享相同的幅度色阶，圆圈标出拟合中心 |

所有坐标从 0 开始，`x` 是原生列，`y` 是原生行。现有 MSTAR V3 数据管线先转置，再整图缩放到 128×128。用 `display_alignment.to_display_xy` 把坐标按像素中心换算到 V3，公式为 `x_v3 = (y + 0.5) * 128 / rows - 0.5`、`y_v3 = (x + 0.5) * 128 / cols - 0.5`。`length_px` 与 `angle_rad` 描述图像坐标系中的均匀线段，方向以原生列正方向为 0，径直向下为 π/2，角度按 π 周期等价。系数模长由当前窗口和正交 FFT 定义，在同一设置下可比较。

## 和 MATLAB 实现的关系

`E:/code/Matlab/ASC/RELAX_2D.m` 的主循环提供了起点。它找残差峰，对单个中心拟合位置、幅度、相位和频率指数，再减去该中心并继续。Python 版保持这条主线，改用带 Taylor 窗的复数响应做匹配，幅度与相位通过一次复数最小二乘求出，非线性优化只搜索位置与可选形状参数。

原 MATLAB 读取器以交织方式取两个浮点量，新实现按幅度平面、相位平面读取，并用同一张原始切片与外部发布的复数数据对齐验证。原脚本的初始模板和拟合模板分别使用不同的频率跨度与归一化。Python 版让候选搜索、局部拟合及重构使用同一个离散频率网格和窗口，省去统一的幅度重标定。同一条曲线中的相位来自文件。`greedy` 对应逐个拟合和扣除，`relax` 启用了原文件注释中提到的多中心回调思路，每轮用最新残差回头修正已提取中心。`omp_relax` 再增加整数候选插入时重新拟合既有复系数的步骤。

本实现使用成像后的压缩点响应与线段近似。采样带宽由文件头与配置推定。它尚不包含完整频率–观测角模型中的角向衰减项 `gamma`。`extract_2d_scatters.m` 中的 Radon/Canny 主要提供几何位置，`RD_AML_Clean.m` 中的演示前向响应没有使用两个维度独立变化的方位角，因此没有把二者当作可验证的完整二维复数 ASC 提取器移植。

## 重跑比较

```powershell
python -m asc_extraction.benchmark --mstar-root 'F:/Dataset/MSTAR/AConvNet_Mstar/soc/raw' --per-class 4 --repeats 20 --preview
```

对照公开同名切片需要 `h5py` 和 GitHub 固定版本压缩包。压缩包只作为本地验证输入。

```powershell
python -m pip install h5py
New-Item -ItemType Directory -Force tmp | Out-Null
curl.exe -fL 'https://codeload.github.com/jw-07/ASC_extraction/tar.gz/5a322feb11f56a61a71055ba8b425a0ea8591137' -o tmp/asc_jw_reference.tar.gz
python -m asc_extraction.reference_check 'F:/Dataset/MSTAR/AConvNet_Mstar/soc/raw/test/T72/HB03335.015' tmp/asc_jw_reference.tar.gz
```

[实验报告](实验报告.md)记录方法选择、文献和对照结果。原始数据、外部压缩包和本地实验结果保存在项目的忽略目录或原有数据目录中。

## 扩展验证

[扩展验证报告](扩展验证.md)汇总新增算法、独立测试、GBASC 复跑，以及 V3 坐标对齐。给净化模型生成位置监督时，推荐 `--method relax --count 24`。测试阶段使用开发样本筛出的 FISTA 正则强度，实验按切片写入记录，原参数与输出路径不变时用 `--resume` 续跑。GBASC 外部复跑另需本地 PyTorch 和 `h5py`。

```powershell
$ascRaw = 'F:/Dataset/MSTAR/AConvNet_Mstar/soc/raw'
$ascDev = 'outputs/asc_extraction/validation/reproduction-dev'
python -m asc_extraction.validate --mstar-root $ascRaw --stage tune --per-class 2 --repeats 12 --out $ascDev
python -m asc_extraction.validate --mstar-root $ascRaw --stage test --per-class 8 --repeats 32 --tuned "$ascDev/summary.json"
python -m asc_extraction.reference_repeat tmp/asc_jw_reference.tar.gz
python -m asc_extraction.reference_repeat tmp/asc_jw_reference.tar.gz --mstar-root $ascRaw --seeds 107
python -m asc_extraction.display_alignment $ascRaw 'E:/code/AdversarialDefence/My_AdvDetect/data/mstar_soc_sqrt_v3'
```

## 下游识别复现

[识别实验报告](识别实验.md)包含 Zhou 等人的双分支 CNN、论文表 2 三类数据复跑，以及当前 V3 十类提取器对照。识别训练需要 PyTorch 2.5+，各方法的逐张分类结果和每轮验证指标保存在 `outputs/asc_extraction/recognition/`。

```powershell
$ascRaw = 'F:/Dataset/MSTAR/AConvNet_Mstar/soc/raw'
$ascPaper = 'outputs/asc_extraction/recognition/paper_data_reproduction'
$ascPaperRun = 'outputs/asc_extraction/recognition/paper_cnn_reproduction'
python -m asc_extraction.zhou2021_data --dataset 'F:/Dataset/MSTAR/MSTAR_binary/dataset' --out $ascPaper
python -m asc_extraction.zhou2021_train $ascPaper --protocol table2 --out $ascPaperRun --epochs 40
python -m asc_extraction.recognition_summary $ascPaperRun

$ascV3 = 'outputs/asc_extraction/recognition/v3_reproduction'
$ascV3Run = 'outputs/asc_extraction/recognition/v3_cnn_reproduction'
python -m asc_extraction.recognition extract --raw $ascRaw --display 'E:/code/AdversarialDefence/My_AdvDetect/data/mstar_soc_sqrt_v3' --out $ascV3
python -m asc_extraction.zhou2021_train $ascV3 --protocol v3 --out $ascV3Run --epochs 26
python -m asc_extraction.recognition_summary $ascV3Run
python -m asc_extraction.recognition_matching $ascV3 'outputs/asc_extraction/recognition/v3_matching_reproduction'
```

表 2 训练可拆成 `--train-only` 和 `--evaluate-only` 两次运行，前者缓存由验证集选出的权重，后者等全部测试特征生成后再进行评分。也可用 `--updates 80000 --decay-at 15000` 配置原文的训练步数。
