# Citation-Integrity 课程项目复现代码与数据

本仓库提供“文献真实性校验与证据对齐”课程 Project 任务二的复现代码、整理后的实验数据、实验配置和依赖清单。研究实现面向已指定的被引论文，在句级证据检索、MonoT5 重排和三分类之间开展复现与比较。

## 仓库范围

仓库包含 Python 源代码、单元测试、实验配置、依赖版本记录，以及 `data/` 下整理后的引用输入、标签和句级语料。数据来源、固定版本与文件内容见 [`data/README.md`](data/README.md)。仓库不包含模型 checkpoint、逐样本实验输出或虚拟环境。

原始 Citation-Integrity 项目位于 [ScienceNLP-Lab/Citation-Integrity](https://github.com/ScienceNLP-Lab/Citation-Integrity)，本次实验固定其提交 `e9823957bb263db9ae402351b76d88ff1a723712`。上游项目的代码许可与数据来源说明见 [`NOTICE.md`](NOTICE.md) 和 [`data/README.md`](data/README.md)。

## 目录

- `src/` 数据准备、检索、分类、评价、微调、分析与测试代码
- `configs/` 预设实验条件、训练计划和模型资产锁定信息
- `data/` 整理后的引用输入、标签、句级语料和文件清单
- `requirements_reproduction.txt` 正式实验环境依赖版本
- `requirements_document.txt` Markdown 论文构建与验证依赖

## 环境

正式实验环境为 Linux、Python 3.11.17、PyTorch 2.6.0+cu124、Transformers 4.44.2、CUDA 12.4、OpenJDK 17 和 Anserini 0.22.1。依赖清单记录了实际运行版本。PyTorch CUDA wheel 请按 PyTorch 官方安装说明匹配本机驱动和 CUDA 环境。

```bash
python -m pip install -r requirements_reproduction.txt
```

## 上游代码快照

模型适配器需要上游 MultiVerS 代码中的前馈层实现。先从仓库根目录检出本次实验固定的上游版本。

```bash
git clone https://github.com/ScienceNLP-Lab/Citation-Integrity upstream/Citation-Integrity
git -C upstream/Citation-Integrity checkout e9823957bb263db9ae402351b76d88ff1a723712
```

如需从原始标注独立重建已整理的数据，可解压上游注释档案。

```bash
mkdir -p work/annotations
unzip -q upstream/Citation-Integrity/Data/annotations.zip -d work/annotations
```

```bash
python -m pip install -r requirements_reproduction.txt -r requirements_document.txt
```

## 代码入口

各脚本的参数说明可用 `--help` 查看。主要模块如下。

- `src/prepare_data.py` 根据公开标注材料恢复引用句输入并生成句级检索语料
- `src/retrieve.py` 运行 BM25 检索和 MonoT5 重排
- `src/classify.py` 使用固定检查点评估给定的检索结果
- `src/train_finetune.py` 按配置执行监督微调和开发集选模
- `src/evaluate.py` 计算分类、检索和配对统计指标
- `src/analyze_cases.py` 整理逐案例证据位置和模型预测

```bash
python src/prepare_data.py --help
python src/retrieve.py --help
python src/classify.py --help
python src/train_finetune.py --help
python src/evaluate.py --help
```

检出上游代码并安装依赖后可运行单元测试。两项依赖本地 PyGaggle 源码快照的对照测试会在快照缺失时自动跳过。原始注释档案未解压时，逐字节重建测试也会自动跳过。

使用 `src/build_paper.py` 构建自己的文档时，请通过 `--author` 和 `--student-id` 传入个人信息。仓库中的默认值和测试样例均为通用占位文本。

```bash
python -m unittest discover -s src -p 'test_*.py'
```

正式训练和完整 Test 推理仍需按上游许可取得配置锁定的模型权重。运行参数和权重摘要可在 `configs/` 中核验。
