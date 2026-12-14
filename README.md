# QuickDraw Generation

在 QuickDraw 的 8 类 28×28 位图上训练 **DDPM、Flow Matching 和 MeanFlow**。每种算法可使用 Tiny U-Net、带自注意力的 U-Net 或小型 DiT，并可指定参与训练的类别。使用冻结的简笔画分类器评测生成结果，用 QuickDraw Studio 查看实际权重的生成过程。

从安装和 [训练配置](#选择算法骨架和类别) 开始，或查看 [已完成实验的结果与复现口径](docs/experiments.md)。

**[三次训练复验与中间点消融](docs/replication.md)**　两种 U-Net 上，两步均匀跨区间 MeanFlow 的平均目标识别率均为 93.01%。与四步 Flow Matching 相比，单张推理加速 1.89–1.99 倍，Sketch-MMD² 降低 51.7%–58.1%，训练时间增至 2.18–2.36 倍。报告附对照图、逐次数据与复现命令。

| 路径 | 作用 |
| --- | --- |
| `configs/` | 公共训练参数、算法设置、骨架尺寸和实验配方 |
| `models/`、`methods/` | 网络骨架、训练目标与采样器 |
| `prepare_data.py`、`train.py`、`train_classifier.py` | 数据划分、生成器训练与评测 CNN 训练 |
| `sample.py`、`evaluate.py`、`demo.py` | 批量采样、质量评测与交互演示 |

Git 仓库保存代码、配置和汇总文档。训练权重、中间日志、位图缓存和采样文件由各实验保存在本机或服务器的运行目录。

## 实验配置

| 项目 | 主实验 |
| --- | --- |
| 类别 | circle、triangle、umbrella、airplane、eyeglasses、bicycle、cat、dog |
| 结构分组 | 几何、典型物体、组合结构、动物，每组两类 |
| 数据 | seed 42，每类 train 2,000、val 250、test 500，共 22,000 张 |
| 网络 | 类别条件 Tiny U-Net，32/64/128 通道，128 维嵌入，1,353,825 个可训练参数 |
| 训练 | seed 42，FP32，AdamW，batch 128，LR 2e-4，EMA 0.999，梯度裁剪 1.0 |
| 步数 | 每种方法先跑 200 步，再续训到 6,000 步，约 48 个 epoch |
| DDPM / DDIM | 1,000 个训练时间，cosine schedule，epsilon prediction，trailing DDIM 采样，η=0 |
| Flow Matching | 独立高斯噪声线性插值与瞬时速度回归，Euler 从 t=1 积分到 t=0 |
| MeanFlow | 单输出头，logit-normal 时间配对，75% r=t，p=1 自适应权重，stop-gradient JVP 目标 |
| 采样矩阵 | DDIM 和 FM 各 1/2/4/8/16/32/64 NFE，MeanFlow 1/2/4/8 NFE |

三种方法采用同一 $(t,t-r)$ 与类别嵌入接口。DDPM 和 FM 在 $r=t$ 时使用时间条件，MeanFlow 同时使用时间和区间长度。主实验在 Tiny U-Net 的每个编码尺度和每个解码尺度各用两个残差块，归一化使用 GroupNorm。

主实验 MeanFlow 使用论文 ImageNet 实验的 25% 跨区间比例。在跨区间样本上以 $(v,0,1)$ 计算 JVP，构造目标 $v-(t-r)\,d u/dt$，再对目标停止梯度。权重按每张图的平方 L2 误差计算。JVP 只在跨区间子批上执行。设置 `--meanflow-equal-fraction 0.25` 可另做 75% 跨区间对照。

## 安装

实验环境为 Linux、Python 3.11、PyTorch 2.7.1 和 CUDA 11.8。从仓库根目录创建独立虚拟环境。 [PyTorch 官方 wheel 指南](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

macOS 可直接安装 `requirements.txt` 后使用 `--device cpu`。运行命令从仓库根目录执行。

## 选择算法、骨架和类别

| 骨架参数 | 默认参数量 | 结构 |
| --- | ---: | --- |
| `unet` | 1,353,825 | 32/64/128 通道 Tiny U-Net |
| `attention-unet` | 1,420,129 | Tiny U-Net 的 7×7 瓶颈增加一层 4 头自注意力 |
| `dit` | 1,396,132 | 2×2 图块、96 隐维、8 层、4 头的像素空间 DiT |

算法通过 `--algorithm ddpm`、`--algorithm fm` 或 `--algorithm meanflow` 选择。`--method` 也是同一参数的名称。`--classes all` 使用全部八类，也可用逗号指定英文或中文类别。以下命令用同一组类别和训练步数对比三个骨架。

```bash
python train.py --algorithm fm --backbone dit --classes 自行车,猫 --dry-run
for backbone in unet attention-unet dit; do
    python train.py --algorithm fm --backbone "$backbone" --classes bicycle,cat \
        --steps 6000 --run-dir "runs/fm-bicycle-cat-$backbone" --device cuda
done
```

`--dry-run` 显示解析后的配置、参数量和 checkpoint 目录。默认八类 Tiny U-Net 实验写入 `runs/main`，其他组合默认按骨架、类别和种子建目录。指定 `--run-dir` 可为同一组合保存不同实验版本。每个算法目录内的 `config.json` 记录解析后的配置，可用 `--config` 读回并配合 `--resume` 续训。

`configs/base.yaml` 保存公共训练默认值，`configs/backbones/` 保存模型尺寸，算法 YAML 保存各自的目标函数设置。`configs/experiments/` 保存可复现的组合，支持在同一文件中指定 `method`、`backbone`、`classes` 及 `model`、`train`、`options` 覆盖项。MeanFlow 的注意力层使用 PyTorch math SDPA 计算 JVP。 [DiT 原论文](https://arxiv.org/abs/2212.09748)

例如，把以下配置存为 `experiment.yaml`，从项目目录运行 `python train.py --config experiment.yaml --dry-run` 检查组合。去掉 `--dry-run` 开始训练。

```yaml
method: fm
backbone: dit
classes: [bicycle, cat]
train:
  seed: 42
  batch_size: 128
  steps: 6000
```

配置文件的训练参数覆盖公共默认值，命令行上的 `--steps`、`--batch-size`、`--seed` 和 `--classes` 可进一步覆盖。算法与骨架同时写在文件和命令行时，两处取值需一致。

## MeanFlow 时间采样复训

复训使用相同的 Tiny U-Net、8 类、种子 42、batch 128 和 6,000 步。75% 对角样本沿用 logit-normal 时间分布，25% 跨区间样本用两个独立均匀时间排序。完整 checkpoint 和评测位于 `runs/meanflow-uniform-intervals`。

```bash
python train.py --config configs/experiments/meanflow-uniform-intervals.yaml \
    --run-dir runs/meanflow-uniform-intervals --device cuda
python sample.py --algorithm meanflow --run-dir runs/meanflow-uniform-intervals \
    --checkpoint-step 6000 --split test --device cuda
python evaluate.py --algorithm meanflow --run-dir runs/meanflow-uniform-intervals \
    --split test --device cuda
```

## 数据与训练

```bash
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
python prepare_data.py

for method in ddpm fm meanflow; do
    python train.py --method "$method" --device cuda --steps 200
done

for method in ddpm fm meanflow; do
    python train.py --method "$method" --device cuda --resume
done
python train_classifier.py --device cuda
```

`CUDA_VISIBLE_DEVICES` 选择本机可用的一张 GPU。已有训练运行使用 `--resume` 接续最近一次完整 checkpoint，沿用原来的数据版本、种子、模型和设备配置。上述流程在 200、2,000、4,000、6,000 步保存模型、EMA、优化器和随机数状态。新种子或不同实验设置可用独立的 `--run-dir`。

`prepare_data.py` 下载官方 NPY 位图，过滤全零和完全重复位图，再无放回抽样。数据文件内含各划分的类别、源文件行号、类别顺序、源文件 SHA-256 与抽样配置。已有有效划分可复用，或者用 `--raw-dir ... --offline` 读取缓存。所有像素在加载时映射到 [-1, 1]。 [QuickDraw 数据与许可](https://github.com/googlecreativelab/quickdraw-dataset)

## 生成与评测

先在验证集检查生成与分类结果。训练配置和 checkpoint 确定后，在测试集执行全部 18 个设置。

```bash
python sample.py --all --split val --steps 1,4,64 --device cuda
python evaluate.py --all --split val --steps 1,4,64 --device cuda

python sample.py --all --split test --checkpoint-step 6000 --device cuda
python evaluate.py --all --split test --device cuda
```

全类测试每个设置生成 4,000 张图，每类 500 张。单个实验使用 `--algorithm` 与 `--run-dir`。类别子集默认由 checkpoint 决定，也可以用 `sample.py --classes bicycle` 缩小到已训练的类别。评测从采样文件读取类别，使用原八分类 CNN 和所选类别的真实图作对照。相同种子、类别和样本数会复用对应高斯噪声。`noise.npz` 与每个生成文件的元数据用于核验对应关系。生成使用 EMA 权重。

- **质量和采样成本** 记录类别准确率、Sketch-MMD²、实际 NFE、预热后单张延迟和批量吞吐量。
- **类别和结构分组** 输出八类准确率、Sketch-MMD²、混淆矩阵、类内特征距离，以及两两结构类别的宏平均。
- **训练成本** 记录训练步累计的同步墙钟时间与 PyTorch 峰值分配显存。用 `--checkpoint method=path` 重用不同步数的 checkpoint，另存到 `--out` 可进行相近训练时间的比较。
- **一步生成分析** 输出训练类平均图、FM 和 MeanFlow 一步生成图以及生成均图，并统计各类的像素 MAE 和真实对照的类内特征距离。对独立噪声条件的理想 FM，在 $t=1$ 有 $v^*(\epsilon,1,c)=\epsilon-\mathbb{E}[x\mid c]$，一步 Euler 的输出等于类别条件均值。

独立 CNN 用真实训练集优化，按真实验证集准确率选权重，评测时冻结。Sketch-MMD² 使用倒数第二层的 128 维特征，采用三次多项式核 $k(a,b)=(1+a^\top b/d)^3$ 和无偏 U 统计量。类内平均欧氏距离与真实参考集配对阅读。 [KID 论文](https://arxiv.org/abs/1801.01401)

报告见 `runs/main/evaluation/test/report.md`。同目录含 `metrics.csv`、`by_class.csv`、`by_group.csv`、`summary.json` 和生成图。最近邻图在同目标类的训练样本中按 CNN 特征欧氏距离检索。

## 自行车结构盲评

```bash
python manual_review.py prepare
python manual_review.py summarize 入表后的A.csv 入表后的B.csv
```

准备命令从真实测试图、DDIM-64、FM-1、FM-64、MeanFlow-1 各抽 30 张自行车，共 150 张。两位评分人分别使用 `runs/main/manual/blind` 下的图片和空表。组织者保管同级的 `source_key.csv`。汇总计算三项的通过率、0–3 分均值、全项通过率、Cohen’s κ 与总分二次加权 κ。

仓库中的 [manual.zip](manual.zip) 另含 210 张图的扩展盲评包。两版样本编号不能混用，评分人只使用对应版本的 `blind` 目录。当前的多种子报告仅包含自动指标与样例。

## QuickDraw Studio

```bash
python demo.py --checkpoint-step 6000 --device cpu --port 7860
```

服务绑定回环地址。远程运行时，从本机转发端口并打开演示。 [QuickDraw Studio](http://127.0.0.1:7860)

```bash
ssh -N -L 7860:127.0.0.1:7860 user@server
```

界面显示 checkpoint 所用骨架，提供已训练的类别、共享噪声种子、每个方法的 NFE 和采样过程。`--run-dir` 与 `--algorithm` 可展示单个新实验。`--checkpoint meanflow=runs/meanflow-uniform-intervals/meanflow/step_000006000.pt` 可在主实验的三个面板中加载复训版 MeanFlow。演示计时对应部署设备，GPU 正式耗时记录在评测表中。

## 验证

```bash
python -m unittest discover -s tests -v
```

测试覆盖 MeanFlow 的时间采样、固定 $r$ 的 JVP 方向、stop-gradient 目标、FM 一步 Euler 的符号、两个注意力骨架的 JVP 和子集采样的噪声兼容性。

## 参考

- DDPM 与确定性 DDIM 的训练及采样。 [DDPM](https://arxiv.org/abs/2006.11239) · [DDIM](https://arxiv.org/abs/2010.02502) · [Diffusers DDIMScheduler](https://huggingface.co/docs/diffusers/api/schedulers/ddim)
- 瞬时速度场的生成建模。 [Flow Matching](https://arxiv.org/abs/2210.02747)
- MeanFlow 的平均速度恒等式、算法与论文配置。 [MeanFlow 原文](https://arxiv.org/html/2505.13447v1) · [作者 PyTorch 仓库](https://github.com/Gsunshine/py-meanflow)
