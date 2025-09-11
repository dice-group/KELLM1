# ChainEdit

## 介绍

本 repo 是论文 [ChainEdit: Propagating Ripple Effects in LLM Knowledge Editing through Logical Rule-Guided Chains](https://aclanthology.org/2025.acl-long.665/) 的代码实现.

## Abstract
Current knowledge editing methods for large language models (LLMs) struggle to maintain logical consistency when propagating ripple effects to associated facts. We propose ChainEdit, a framework that synergizes knowledge graph-derived logical rules with LLM logical reasoning capabilities to enable systematic chain updates. By automatically extracting logical patterns from structured knowledge bases and aligning them with LLMs’ internal logics, ChainEdit dynamically generates and edits logically connected knowledge clusters. Experiments demonstrate an improvement of more than 30% in logical generalization over baselines while preserving editing reliability and specificity. We further address evaluation biases in existing benchmarks through knowledge-aware protocols that disentangle external dependencies. This work establishes new state-of-the-art performance on ripple effect while ensuring internal logical consistency after knowledge editing.

## 代码结构

核心部分分为如下几个模块:

rule_mining_neo4j: 从知识图谱中挖掘逻辑规则. 使用 neo4j 作为知识图谱的存储. 需要将 wikidata 导入到 neo4j 中. 其中 tsv 是已经挖掘完成的规则.

rule_process_apply: 将挖掘完成的规则进行处理,应用到数据集上. 其中 customized_edit_rules.tsv 是处理完成的规则. LRA_data_generate.py 将规则应用到数据集上. 得到例如 rule_process_apply/data/qwen2.5-1.5B-Instruct/augmented_edit_data.tsv 这样, 通过逻辑规则泛化出的数据.

RippleEdits: 源自 [RippleEdits](https://github.com/edenbiran/RippleEdits) 的数据与代码. 其中 build_benchmark_by*.py 是我们论文中所述的三种构造 variant 数据集的代码.

easyeditor 和 hparams: 源自 [EasyEdit](https://github.com/zjunlp/EasyEdit) 的代码与参数设置. 

edit_with_custom_eval.py : 进行带有逻辑规则的编辑. 
edit_with_eval.py : 进行不带有逻辑规则的编辑. 

data_analyse.py: 统计评估结果. 

## Acknowledgments

本代码基于 [EasyEdit](https://github.com/zjunlp/EasyEdit) 框架.
数据集来自 [RippleEdits](https://github.com/edenbiran/RippleEdits), 数据格式参考 [KnowEdit](https://huggingface.co/datasets/zjunlp/KnowEdit)

