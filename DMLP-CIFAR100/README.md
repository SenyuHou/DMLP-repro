# CIFAR-100 DMLP 两阶段复现

先训练一次 SimCLR 并提取一次特征。此后各档噪声共用这份缓存和同一个划分。噪声生成、标签校正和最终评价分别运行。

## 论文协议与实现选择

| 项目 | 核对结果与默认设置 |
| --- | --- |
| 权重来源 | DMLP 论文、仓库及发布目录中未找到可核实的 CIFAR-100 SimCLR checkpoint。SimCLR 官方公开 checkpoint 列表对应 ImageNet。脚本优先检查本地 `checkpoints/simclr_cifar100/official.pt` 或 `--pretrained-checkpoint` 指定的文件，校验数据集、骨干、图像范围及划分配置。适配外部权重时需使用本项目的可信 checkpoint 格式。 |
| 自监督范围 | 论文未明确干净元验证图像是否参与自监督预训练。默认 `--pretrain-scope all-train` 使用 50,000 张训练图像的像素。设为 `non-meta` 时排除 1,000 张元验证图像。训练流程只用两份图像增强视图，测试集用于冻结特征监测、后续特征提取及离线评价。 |
| SimCLR 参数 | ResNet-50、SGD momentum、cosine、batch 256、温度 0.5、1,000 轮是当前配置。1,000 轮参考 Google 的 CIFAR-10 示例，DMLP 未公布可核实的 CIFAR-100 预训练轮数。支持 ResNet-18、ResNet-34 和 YAML/CLI 参数覆盖。 |
| 特征与划分 | 从骨干的全局池化输出提取 50,000/10,000 张训练/测试图像的语义特征，对每行做 L2 归一化。ResNet-50 为 2,048 维，ResNet-18 和 ResNet-34 为 512 维。按官方数据行序持久化特征。`split_seed=0` 从训练图像中固定随机选 1,000 张做元验证，训练集剩余 49,000 张。 |
| IPC | 论文式 (4)–(7) 用标签 logit 的 softmax 建立 Ridge 闭式解，再用验证集平方 L2 误差和预测概率熵反传。这里用等价线性方程求解，采用补充材料的 Adam，学习率 0.01，\(\alpha=1\)。论文未明确 Ridge \(\lambda\) 和熵系数，分别设为 0.001 和 1。公开 CIFAR-10 脚本使用未正则化的显式求逆及不同损失项。 |
| EAC | 一个线性分类器以 IPC 的 argmax 标签训练，使用交叉熵和预测熵，按论文式 (9) 对标签概率执行 EMA。默认 100 轮、IPC/EAC batch 7,000/500、EAC lr 0.005、\(\eta_E=1\)。默认每 20 个 IPC 批次对当前批做一次 EMA，共 35 次。周期数值 20 来自公开 CIFAR-10 脚本，周期单位采用论文的迭代语义。可用 `--eac-period-unit epoch` 改为每 20 轮更新全体训练行，共 5 次。 |

公开 CIFAR-10 脚本还使用双支分类器、额外类别均衡项和仅末轮跨分支交换。CIFAR-100 使用论文的单分类器与周期更新。后续 IPC 在已更新的标签状态上继续运行，最终软标签是结束时的标签状态。在 batch 模式下，各批最后一次 EAC 更新的时间可能不同。 [论文](https://arxiv.org/html/2302.06810#S3.SS2) · [作者代码](https://github.com/yuanpengtu/DMLP) · [作者补充材料](https://github.com/yuanpengtu/DMLP/blob/main/Supplemental%20Material.pdf) · [SimCLR 官方示例及模型](https://github.com/google-research/simclr#pretraining)

## 服务器命令

在 `DMLP-CIFAR100/` 目录运行。使用已有且 CUDA 可用的 DMLP 环境。首次运行时执行 `conda activate dmlp-repro` 和 `python -m pip install -r requirements.txt`。下面的数据路径假定 DATASETS 与 DMLP 仓库并列，目录内已有 cifar-100-python/。

**第一行准备特征，只需执行一次。** 有可用缓存时直接校验复用。第一次运行会优先查找协议匹配的本地官方 checkpoint，其次找已有的 final.pt，两者都缺失时自动预训练。若已有其他可信 checkpoint，可加 --checkpoint /path/to/file.pt 直接使用。

~~~bash
python -u scripts/prepare_cifar100.py --data-root ../../DATASETS --device cuda:0
~~~

**第二行运行标签校正与评价。** 会按顺序运行 20%、50%、80%、90%，所有档共用同一份缓存。只跑一档时可以用 --noise 80。对同一缓存重新运行时可复用已验证的噪声标签，并创建新的结果目录。

~~~bash
python -u scripts/run_cifar100_experiment.py --noise 20 50 80 90 --device cuda:0
~~~

准备入口可用 --simclr-config 指定预训练 YAML。实验入口支持 --config 自定义校正 YAML 和 --epochs 覆盖轮数。两条命令默认使用 features/cifar100/，也可在两个入口传入同一个 --features 路径。换用不同特征时，实验入口可用 --noise-root 指定与新缓存对应的噪声目录。五个底层脚本仍可独立运行并通过 --help 查阅参数。

## CIFAR-10 ResNet-34 SimCLR 特征

从仓库根目录运行。DATASETS 与仓库并列时使用以下命令。本地当前嵌套目录需把 --data-root 改为 ../../DATASETS。

~~~bash
conda activate dmlp-repro
python -u DMLP-CIFAR100/scripts/prepare_cifar100.py --dataset cifar10 --data-root ../DATASETS --device cuda:0 --no-test-monitor
~~~

该入口默认选择 configs/simclr_cifar10.yaml。预设继承 CIFAR-100 的训练参数，使用 1,000 轮、batch 256、SGD 学习率 0.3、momentum 0.9、weight decay 1e-4、余弦衰减、对比温度 0.5、128 维投影头和种子 0。CIFAR-10 的骨干默认是 ResNet-34，采用 3×3、stride 1 的 CIFAR stem。训练增强、kNN 监控和特征导出共用 CIFAR-10 的 RGB 均值 (0.4914, 0.4822, 0.4465) 和标准差 (0.2470, 0.2435, 0.2616)。--no-test-monitor 保留每轮元验证 kNN，测试集在特征导出时读取。

checkpoint 默认保存在 checkpoints/simclr_cifar10/run0/。同一命令训练或复用 checkpoint，再将投影头前的 512 维 float32 特征保存到 features/cifar10-resnet34/。默认逐行做 L2 归一化。完整缓存包含 [50000, 512] 训练特征、[10000, 512] 测试特征、固定 49,000 / 1,000 训练和元验证索引，以及标签和 SHA-256 清单。已有可信的本项目 CIFAR-10 ResNet-34 checkpoint 时，可加 --checkpoint 指向该文件。需要未归一化特征时，加 --feature-normalization none 并用 --features 指向独立目录。

### 使用 ResNet-50

DMLP 论文表 8 在 CIFAR-10 上比较了多种特征，列出了 SimCLR ResNet-50 的结果。项目的 CIFAR-10 ResNet-50 使用相同的本项目预训练设置，输出投影头前的 2,048 维特征。 [DMLP 论文](https://arxiv.org/html/2302.06810#S4.SS3)

~~~bash
python -u DMLP-CIFAR100/scripts/prepare_cifar100.py --dataset cifar10 --backbone resnet50 --data-root ../DATASETS --device cuda:0 --no-test-monitor
~~~

训练入口也可以显式加载 configs/simclr_cifar10_resnet50.yaml。单行入口的 ResNet-50 checkpoint 默认保存在 checkpoints/simclr_cifar10/resnet50/run0/，特征保存在 features/cifar10-resnet50/。若已有本项目格式的 CIFAR-10 ResNet-50 checkpoint，可以直接从它导出到新的特征目录。

~~~bash
python -u DMLP-CIFAR100/scripts/extract_cifar100_features.py --dataset cifar10 --backbone resnet50 --checkpoint DMLP-CIFAR100/checkpoints/simclr_cifar10/resnet50/run0/final.pt --data-root ../DATASETS --output DMLP-CIFAR100/features/cifar10-resnet50-reexport --device cuda:0
~~~

CIFAR-100 仍默认使用 ResNet-50。需要在两个数据集上控制骨干一致时，可为 CIFAR-100 指定 --backbone resnet34，并用独立的 checkpoint 和特征目录。

~~~bash
python -u DMLP-CIFAR100/scripts/prepare_cifar100.py --dataset cifar100 --backbone resnet34 --data-root ../DATASETS --device cuda:0 --checkpoint-dir DMLP-CIFAR100/checkpoints/simclr_cifar100/resnet34 --features DMLP-CIFAR100/features/cifar100-resnet34 --no-test-monitor
~~~

## CIFAR-10 Recipe 迁移版

从仓库根目录运行。入口读取已有特征、固定划分和四档 seed 0 噪声标签。每档默认读取 `DMLP-CIFAR100/noisy_labels/cifar100/symmetric_<百分比>_seed0/` 下的 `noisy_train_labels.npy` 和 `noise_metadata.json`。若缓存存放在其他目录，用 `--noise-root` 指定。缺文件会直接报错。

~~~bash
conda activate dmlp-repro
python -u DMLP-CIFAR100/scripts/run_cifar10_recipe.py --noise 20 50 80 90 --device cuda:0
~~~

双分支 IPC/EAC、优化器、末轮跨分支交换及概率融合与 `run_purifier.py` 共用实现。20%、50%、80%、90% 四档默认各运行 201 轮。`--eac-period` 默认是 20，仅在最后一轮且从零计的轮次能被 20 整除时交换。EAC 每批 500 个样本。IPC 前七批各 6,000 个样本，最后两批各 3,500 个样本。这样覆盖全部 49,000 个训练样本，同时让每批都有至少 2,048 行可用于无正则最小二乘求逆。

结果写入 `DMLP-CIFAR100/results/cifar100-cifar10-recipe/symmetric_<百分比>/<运行时间>/`，包含 `arguments.json`、`training_metrics.jsonl`、`purified_labels.npz`、`eac_weights.pt` 和 `metrics.json`。训练真值用于离线指标，测试集在两个最终分类器保存后才用于评价。

## SimCLR 每轮准确率与 checkpoint

每轮用冻结的骨干做加权 kNN。参考集是固定抽取的 10,000 张非元验证训练图像，默认 k=20。在干净元验证集和完整测试集上分别记录 `knn_meta_accuracy_pct` 和 `knn_test_accuracy_pct`。类别标签只进入冻结特征的 kNN 评价，不进入对比损失和反向传播。若要在训练结束前保持测试集盲测，给准备命令加 `--no-test-monitor`。

每轮的指标追加到 `training_metrics.jsonl`，可在运行时用 `tail -f` 查看。checkpoint 按预设频率保存，训练结束后保留最后一轮的 `final.pt`，供下一阶段提取特征。准确率记录不影响保存时机或默认特征来源。 [SimCLR 官方 checkpoint 逻辑](https://github.com/google-research/simclr/blob/master/run.py#L374-L415)

## 检查冻结特征质量

在仓库根目录运行以下命令。诊断只读取既有缓存和本地 checkpoint，可在 IPC/EAC 校正前独立运行。

~~~bash
python -u DMLP-CIFAR100/scripts/check_cifar100_features.py --device cuda:0 --output "DMLP-CIFAR100/results/cifar100-feature-check-$(date +%Y%m%d-%H%M%S)"
~~~

脚本根据缓存清单核验训练和测试特征、标签、划分的 SHA-256，读取原 checkpoint 配置，并在其目录查找 `training_metrics.jsonl` 或 `training_metrics.json`。文件已移动时可指定 `--checkpoint` 和 `--training-log`。若缓存可用而来源文件缺失，报告会标明来源缺失并继续诊断。

`feature_diagnostics.json` 记录特征维度、逐样本 L2 范数分位数、整体均值和方差、接近常量的维度数，以及加权 cosine kNN 和单层线性探针的元验证和测试 Top-1 准确率。完整逐行范数和逐维统计在 `feature_statistics.npz`。两个探针仅使用非元验证训练索引的原始标签作为参考或拟合数据。这项诊断独立于 DMLP 噪声校正。线性探针采用预先固定的轮数，两个评估集都不参与权重拟合或模型选择。可用 `--linear-epochs` 调整轮数，或用 `--knn-reference-size` 限制 kNN 参考集规模。

## 文件和监督隔离

| 阶段 | 输出 |
| --- | --- |
| 预训练 | `checkpoints/simclr_cifar100/run0/` 的 `final.pt` 和定期 checkpoint，含骨干、投影头、优化器、调度器、混合精度状态、划分和配置。 |
| 提取 | `features/cifar100/` 的训练、测试特征与标签，`split_indices.npz`，独立的 `meta_labels_clean.npy` 及 `feature_metadata.json`。清单记录 checkpoint、顺序、预处理和 SHA-256。 |
| 造噪 | `noisy_labels/cifar100/symmetric_<百分比>_seed0/` 的 `noisy_train_labels.npy` 和 `noise_metadata.json`。噪声标签按固定 `train_indices` 顺序保存。 |
| 校正 | `results/cifar100/symmetric_<百分比>/<运行时间>/` 的软标签、每轮 IPC、EAC 和轮末标签状态、EAC 权重、损失及实际更新位置。校正只读取训练特征、固定索引、当前含噪标签和单独的干净元验证标签。 |
| 评价 | 各运行的 `evaluation/`，包含 `metrics.json`、`confusion_matrices.npz` 和软标签副本。报告初始及净化准确率、纠错与误改率、每轮阶段准确率、每类准确率、EAC 测试准确率和以 nats 计的熵。混淆矩阵行是真值，列是预测。 |

校正阶段不打开训练真值或测试数组。评价时读取训练真值和测试特征、测试标签。噪声生成仅使用本模拟实验的训练真值来构造含噪标签，输出路径与校正隔离。元验证集的干净标签是 IPC 的显式监督输入。文件哈希把噪声、校正和评价绑定到同一缓存与划分。
