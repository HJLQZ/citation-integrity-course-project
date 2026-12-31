# 整理后数据

## 来源

数据由公开项目 [ScienceNLP-Lab/Citation-Integrity](https://github.com/ScienceNLP-Lab/Citation-Integrity) 固定提交 `e9823957bb263db9ae402351b76d88ff1a723712` 重建。原始项目论文为 Sarol 等人发表于 *Bioinformatics* 的 “Assessing citation integrity in biomedical publications: corpus annotation and NLP models”（2024，40(7)，btae420，DOI 10.1093/bioinformatics/btae420）。

整理规则为 `citation-integrity-recovery-v1.3`。每个输出文件的 SHA-256、上游输入摘要、标签分布及定位数量记录在 `preparation_manifest.json` 中。

## 文件

- `corpus.jsonl` 按论文保存 100 篇被引论文的句级检索语料，共计 29,365 个句子
- `inputs/train.jsonl`、`inputs/dev.jsonl` 和 `inputs/test.jsonl` 保存恢复后的引用句输入及样本标识
- `labels/train.jsonl`、`labels/dev.jsonl` 和 `labels/test.jsonl` 保存映射后的分类标签与证据定位
- `preparation_manifest.json` 保存数据恢复规则、上游提交与校验摘要

数据集划分为 Train 2,141 条、Dev 316 条和 Test 606 条，共 3,063 条引用实例。更多输入恢复与评价口径见课程论文及 `src/prepare_data.py`。

## 许可与署名

上游仓库公开了数据文件，但 README 未为数据单独说明再分发许可。上游仓库根目录的 MIT 许可不能据此自动视为数据许可。本仓库记录数据来源和版本，不对上游数据重新许可。使用时应遵循上游适用条款以及来源论文的许可要求。
