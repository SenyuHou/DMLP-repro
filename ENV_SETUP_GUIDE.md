# DMLP 环境与最小复现实验

本地解压后的代码根目录为 `I:\桌面\Codex_Project\NoiseFM\DMLP-main\DMLP-main`。Windows 实测使用 Python 3.8.20、PyTorch 1.9.0+cu111、torchvision 0.10.0+cu111、NumPy 1.19.5、SciPy 1.7.3、CUDA runtime 11.1 和 cuDNN 8.0.5。RTX 3050 的驱动为 621.01，`nvidia-smi` 显示的 CUDA 驱动上限为 13.5。

## Windows 安装

在可调用 Conda 的 PowerShell 中从源码目录运行以下命令。新机器可先用 `git clone https://github.com/SenyuHou/DMLP-repro.git` 取得源码。已有 `dmlp-repro` 环境可直接激活。

~~~powershell
Set-Location 'I:\桌面\Codex_Project\NoiseFM\DMLP-main\DMLP-main'
conda env create -f environment.yml
conda activate dmlp-repro
python -m pip install -r requirements.txt
python -m pip install 'torch==1.9.0+cu111' 'torchvision==0.10.0+cu111' -f https://download.pytorch.org/whl/torch_stable.html
nvidia-smi
python -m pip check
python -c "import sys, torch, torchvision, numpy, scipy; print(sys.version,torch.__version__,torchvision.__version__,numpy.__version__,scipy.__version__,torch.version.cuda,torch.backends.cudnn.version()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.inverse(torch.eye(16,device='cuda')).sum().item())"
~~~

最后一条命令应输出 GPU 名称及 `16.0`。本机通过离线克隆 `npc-repro` 创建独立环境，复用了相同版本的本地依赖。上面的命令适用于从零安装。 [PyTorch 历史版本](https://docs.pytorch.org/get-started/previous-versions/)

## Linux 服务器安装

先运行 `uname -m` 和 `nvidia-smi`，确认系统架构、GPU 型号和驱动版本。对支持旧 CUDA 构建的 x86_64 NVIDIA 服务器，例如 Ampere A100，使用官方 Linux cu111 wheel。CUDA 11.1 GA 对应 Linux 驱动 455.23.05 或更新版本，GPU 也须受该 wheel 支持。安装使用 wheel 自带的 CUDA runtime。 [CUDA 11.1 驱动要求](https://docs.nvidia.com/cuda/archive/11.1.0/cuda-toolkit-release-notes/index.html) · [PyTorch 历史版本](https://docs.pytorch.org/get-started/previous-versions/)

~~~bash
git clone https://github.com/SenyuHou/DMLP-repro.git
cd DMLP-repro
# 在已初始化 Conda 的 Bash 中执行
conda env create -f environment.yml
conda activate dmlp-repro
python -m pip install -r requirements.txt
python -m pip install 'torch==1.9.0+cu111' 'torchvision==0.10.0+cu111' -f https://download.pytorch.org/whl/torch_stable.html
python -m pip check
python -c "import sys, torch, torchvision, numpy, scipy; print(sys.version,torch.__version__,torchvision.__version__,numpy.__version__,scipy.__version__,torch.version.cuda,torch.backends.cudnn.version()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.inverse(torch.eye(16,device='cuda')).sum().item())"
~~~

Blackwell 且驱动支持 CUDA 12.8 的服务器可选择以下官方构建，从新环境开始执行。该路径尚未在实际服务器上运行，PyTorch 版本变化可能带来数值差异。 [PyTorch 历史版本](https://docs.pytorch.org/get-started/previous-versions/)

~~~bash
conda create -n dmlp-repro -c conda-forge --override-channels python=3.11 pip
conda activate dmlp-repro
python -m pip install numpy==1.26.4 scipy==1.11.4 Pillow==10.4.0 tqdm==4.62.3
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
python -c "import torch, torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.inverse(torch.eye(16,device='cuda')).sum().item())"
~~~

## 数据与运行命令

`--data-root` 指向已有 `cifar-10-batches-py/` 的父目录。下载作者发布的五个数组 `trainfeatures.npy`、`testfeatures.npy`、`trainlabels.npy`、`correctlabels.npy` 和 `testlabels.npy`，放入 `labels_cifar10/symmetric20/` 或服务器共享目录。也可以直接传输本地的五个文件。训练特征约 391 MiB，运行脚本只读本地文件。 [作者发布的特征和标签](https://drive.google.com/drive/folders/1IYpyLeVjG3LuBOrh3BApyCKgt7XBFAaB)

### 在 Linux 服务器准备文件

将本地已有的 `cifar-10-batches-py/` 传到服务器的数据目录下，或者使用服务器上已校验的同一数据集。若服务器可以访问作者的 Google Drive，可在仓库根目录执行以下 Bash 命令获取官方数组。对于网络访问受限的服务器，也可以将 Windows 本地的同名五个文件传至目标目录。

~~~bash
features=labels_cifar10/symmetric20
mkdir -p "$features"
while read -r filename file_id; do
  [ -f "$features/$filename" ] && continue
  curl -fL --retry 3 --connect-timeout 20 \
    "https://drive.usercontent.google.com/download?id=$file_id&export=download&confirm=t" \
    -o "$features/$filename.part" || exit 1
  mv "$features/$filename.part" "$features/$filename" || exit 1
done <<'DMLP_FILES'
trainfeatures.npy 1C4iwmUsl368YEM0jwJ4zZh4NUyvF70fJ
testfeatures.npy 1VhzcRT0FER1jp2a7sEfj4YJk6Dh1Vbg2
trainlabels.npy 12P48sy4_7I6DHHcEhKJyKmZwmtlXpbKL
correctlabels.npy 1MU1SQlTs4snIWmJkBhZoHsTVyc3UNqIL
testlabels.npy 1yXTDqmrPhdySVtV-pV7DPYdzZ4aMBCck
DMLP_FILES
sha256sum -c <<'DMLP_SHA256'
547cb42c58226909fd028f4df41149b1a0847ffda02a699050e3b214adb3b4c9  labels_cifar10/symmetric20/trainfeatures.npy
16501caf41bcd3e39aa8e2feebfe0b1ffd21475af0a7d64a4f8e0121445b41d3  labels_cifar10/symmetric20/testfeatures.npy
862e76dd64140fb0dd8f8028bdf60b00c41f47d4603eead5611014771a51b79f  labels_cifar10/symmetric20/trainlabels.npy
fb1148b6a1af62975d4b5de63d4fd05d6ab65089874f51e875d4bedb7a0543e6  labels_cifar10/symmetric20/correctlabels.npy
0fb24d77d8abaca507721981a077d90564c4eddade2e85882913e423b4aef054  labels_cifar10/symmetric20/testlabels.npy
DMLP_SHA256
~~~

### 运行最小实验

已有 Conda 环境在拉取新版代码后，先运行 `python -m pip install -r requirements.txt` 安装 tqdm。

tqdm 在终端的 stderr 显示净化批次、下游训练和测试进度。原有逐轮 JSON 与最终指标继续写到 stdout。交互式终端使用 `| tee`（PowerShell 使用 `| Tee-Object`），即可一边看进度条一边保存 stdout 日志。如需将 stderr 一并写入日志，可改用 `2>&1 | tee`（PowerShell 使用 `2>&1 | Tee-Object`）。检测到 stderr 被重定向时，进度条会自动关闭，逐轮日志仍照常输出。

Windows PowerShell 命令如下。每次运行用新输出目录。两个脚本各自保存实际参数和解释器命令至 `arguments.json`。

~~~powershell
conda activate dmlp-repro
Set-Location 'I:\桌面\Codex_Project\NoiseFM\DMLP-main\DMLP-main'
$data = 'I:\桌面\Codex_Project\NoiseFM\DATASETS'
$features = 'labels_cifar10/symmetric20'
$run = 'runs/cifar10-sym20-smoke'
New-Item -ItemType Directory -Force $run | Out-Null
python -u run_purifier.py --features $features --data-root $data --output "$run/purifier" --seed 2023 --train-size 14000 --ipc-batch 7000 --eac-batch 500 --epochs 21 --eac-period 20 --device cuda | Tee-Object "$run/purifier.log"
if ($LASTEXITCODE) { throw 'DMLP purifier failed' }
python -u run_naive.py --labels "$run/purifier/purified_labels.npz" --data-root $data --output "$run/naive" --seed 2023 --epochs 8 --batch-size 128 --device cuda | Tee-Object "$run/naive.log"
if ($LASTEXITCODE) { throw 'Downstream training failed' }
~~~

Linux Bash 从仓库根目录运行，并按服务器实际情况设置数据路径。

~~~bash
conda activate dmlp-repro
set -o pipefail
data=/path/to/DATASETS
features=labels_cifar10/symmetric20
run=runs/cifar10-sym20-smoke
mkdir -p "$run"
python -u run_purifier.py --features "$features" --data-root "$data" --output "$run/purifier" --seed 2023 --train-size 14000 --ipc-batch 7000 --eac-batch 500 --epochs 21 --eac-period 20 --device cuda | tee "$run/purifier.log" || exit 1
python -u run_naive.py --labels "$run/purifier/purified_labels.npz" --data-root "$data" --output "$run/naive" --seed 2023 --epochs 8 --batch-size 128 --device cuda | tee "$run/naive.log" || exit 1
~~~

## cuSOLVER 句柄初始化失败

如果 CUDA 矩阵乘法正常，但 IPC 求逆在 `cusolverDnCreate` 处失败，复现脚本默认会从当前批次开始在 CPU 计算 IPC 因子，再将结果传回训练设备。也可以在净化命令中添加 `--ipc-fit-device cpu`，直接在 CPU 预计算因子，同时保留 `--device cuda:0`。训练日志和 `metrics.json` 会记录因子计算实际使用的设备。

## 全量 CIFAR-10 单命令标签净化

从已激活的 `dmlp-repro` 环境和仓库根目录运行。数据文件使用 `../DATASETS/cifar-10-batches-py/`，输出目录每次自动带上时间戳。

~~~bash
python -u run_purifier.py --full-cifar10 --data-root ../DATASETS --device cuda:0 --output "runs/full50k-sym20-$(date +%Y%m%d-%H%M%S)"
~~~

默认用全部 50,000 张训练图像做 20 轮无标签 SimCLR 预训练，从 CIFAR 版 ResNet-18 提取 512 维特征。随后随机保留 1,000 张干净元验证图像，对剩余 49,000 张中的 9,800 张均匀改为其他类别，运行 21 轮 IPC/EAC。净化阶段使用现有 IPC/EAC 实现，末轮执行跨分支交换。此流程独立训练自监督编码器，可用来验证净化效果。测试集不用于特征提取、训练或评估。

使用 `--ssl-epochs` 可调整自监督轮数，`--workers 0` 可在需要时关闭多进程加载。已有完整特征时，可在同一条命令后添加 `--features /path/to/feature_directory`，目录中应有按 CIFAR-10 官方训练顺序排列的 50,000 行有效 `trainfeatures.npy`。这会跳过自监督训练。

- `metrics.json` 的 `label_transitions` 记录净化前后噪声数、噪声率、噪声率变化，以及错转对、对转错、错仍错、对仍对的样本数。`wrong_to_different_wrong` 是错仍错样本中被改成另一个错误类别的数量。所有统计都在同一批 49,000 张含噪训练图像上计算。
- `purified_labels.npz` 保存索引、原始噪声标签、净化软标签、净化硬标签和仅用于离线核查的训练真值。
- `arguments.json` 记录参数和实际命令，`eac_weights.pt` 保存 EAC 权重。由脚本生成的 `trainfeatures.npy` 与 `simclr_encoder.pt` 也保存在同一目录。

## 实现对照与产物

公开仓库的 `DMLP.py` 从磁盘加载 CIFAR-10 特征，对两份同源特征执行 IPC 和 EAC。仓库指向 SimCLR（CIFAR）和 MoCo（Clothing1M）作为预训练来源，公开代码提供净化脚本和外部下游链接。论文从训练图像中随机抽出 1,000 张做干净元验证集。 [作者代码](https://github.com/yuanpengtu/DMLP) · [CVPR 2023 论文](https://openaccess.thecvf.com/content/CVPR2023/html/Tu_Learning_From_Noisy_Labels_With_Decoupled_Meta_Label_Purifier_CVPR_2023_paper.html)

- IPC 沿用公开脚本的批内闭式最小二乘，以及元验证集 CE、MSE 和训练预测类别均衡项。新入口复用同批固定特征的最小二乘矩阵，并记录 IPC 标签更新幅度。
- EAC 沿用公开脚本的双分支线性分类器、训练目标、置信度项、均衡项、优化器和学习率。公开脚本同时要求末轮索引为非零且能被周期整除才交换两分支预测。默认 100 轮的末轮索引为 99，周期为 20，所以交换不触发。最小实验执行 21 轮，末轮索引为 20。交换对应论文式 (9) 中 \(\eta_E=1\) 的全量替换。论文描述周期性更新，公开代码只在末轮执行跨分支交换。
- 作者的训练特征和干净标签末尾 1,000 行是零填充，前 49,000 行的干净标签序列与本地 CIFAR-10 一致。symmetric80 的噪声标签尾部包含非零值，这些行的特征为零，所以仍统一排除。新入口使用前 49,000 行，随机抽取 1,000 张干净元验证图像，选取另外 14,000 张含噪训练图像。索引采用 CIFAR-10 官方训练集顺序。特征文件缺少逐图 ID，特征与图像的对应依赖作者发布的行序。
- 公开脚本在训练期间打印测试精度及其最大值。新入口在末轮每个批次执行 EAC 交换后立即保存两支概率的均值。后续批次的 IPC Adam 动量还能改变前一批次的训练标签张量，所以导出使用交换时的概率快照，写盘前仅修正浮点舍入。标签净化准确率只用于离线诊断。下游实现使用 CIFAR 版 ResNet-18，在相同预算下分别使用净化分布和原噪声标签训练。两阶段均提前固定训练轮数，并在冻结和写出模型后才读取测试集。
- `purifier/purified_labels.npz` 包含 `soft_labels`、`train_indices`、`meta_indices` 和 `noisy_labels`。每行概率对应同位置的 `train_indices`，10 列对应 CIFAR-10 类别 0 至 9。
- `purifier/eac_weights.pt` 保存两支 EAC 线性分类器。`naive/purified_resnet18.pt` 和 `naive/noisy_resnet18.pt` 保存两组图像分类器，归一化统计在 `naive/normalization.json`，逐样本预测在 `naive/*_test_predictions.npy`。两阶段各有 `metrics.json`，外层日志是 `purifier.log` 与 `naive.log`。
