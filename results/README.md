# 实验结果中文索引

先看[各模型测试评分总表](01_model_performance/historical_backtest_metrics.csv)和[模型误差对比图](02_figures/historical_backtest_mae.png)。MAE 是平均绝对误差，单位是天，越小越好。

CSV 是表格，Parquet 是逐单明细，JSON 保存配置或核对记录。PNG 可以直接看，同名 SVG 适合放大。

## 01_model_performance｜最终指标和预测

- [historical_backtest_metrics.csv](01_model_performance/historical_backtest_metrics.csv)：各模型在历史测试集上的误差总表，先看这份。
- [validation_set_metrics.csv](01_model_performance/validation_set_metrics.csv)：验证集评分，用于选模。
- [historical_backtest_by_logistics_profile.csv](01_model_performance/historical_backtest_by_logistics_profile.csv)：按物流分群汇总的测试误差。
- [historical_backtest_order_predictions.parquet](01_model_performance/historical_backtest_order_predictions.parquet)：每笔测试订单的实际值和预测值。
- [paired_model_error_comparison.json](01_model_performance/paired_model_error_comparison.json)：同一笔订单在不同模型下的误差变化。

## 02_figures｜报告图和补充图

- [historical_backtest_mae.png](02_figures/historical_backtest_mae.png)（[SVG](02_figures/historical_backtest_mae.svg)）：各模型历史测试平均绝对误差。
- [mae_by_logistics_profile.png](02_figures/mae_by_logistics_profile.png)（[SVG](02_figures/mae_by_logistics_profile.svg)）：各物流分群的平均绝对误差。
- [large_early_and_late_errors.png](02_figures/large_early_and_late_errors.png)（[SVG](02_figures/large_early_and_late_errors.svg)）：大幅早报或晚报的误差。
- [logistics_cluster_geometry.png](02_figures/logistics_cluster_geometry.png)（[SVG](02_figures/logistics_cluster_geometry.svg)）：训练订单的物流分群分布。
- [selected_global_decision_tree.png](02_figures/selected_global_decision_tree.png)（[SVG](02_figures/selected_global_decision_tree.svg)）：入选的全局决策树。
- [study_workflow.png](02_figures/study_workflow.png)（[SVG](02_figures/study_workflow.svg)）：研究流程与数据划分。
- [supplementary/logistics_clusters_3d.png](02_figures/supplementary/logistics_clusters_3d.png)：三维物流分群补充图。

## 03_model_selection｜模型和参数怎么选

- [classification_parameter_search.csv](03_model_selection/classification_parameter_search.csv)：分类模型参数搜索得分。
- [selected_classifier_parameters.json](03_model_selection/selected_classifier_parameters.json)：入选分类模型及参数。
- [kmeans_cluster_count_comparison.csv](03_model_selection/kmeans_cluster_count_comparison.csv)：不同 K-means 聚类数量的比较。
- [clustering_pilot_configurations.json](03_model_selection/clustering_pilot_configurations.json)：分群预实验配置。
- [selected_decision_tree_models.json](03_model_selection/selected_decision_tree_models.json)：决策树筛选记录。
- [ensemble_model_and_weight_selection.json](03_model_selection/ensemble_model_and_weight_selection.json)：集成模型和权重的选择过程。
- [archived_candidate_validation_metrics.csv](03_model_selection/archived_candidate_validation_metrics.csv)：早期候选模型的验证指标。

## 04_supporting_analysis｜分群、关联规则和补充实验

- [clustering/training_logistics_profiles.csv](04_supporting_analysis/clustering/training_logistics_profiles.csv)：各训练集物流分群的统计。
- [clustering/cluster_plot_training_sample.csv](04_supporting_analysis/clustering/cluster_plot_training_sample.csv)：分群图使用的训练订单样本。
- [clustering/selected_global_tree_nodes.csv](04_supporting_analysis/clustering/selected_global_tree_nodes.csv)：全局树的绘图节点。
- [association_rules/association_rule_audit.json](04_supporting_analysis/association_rules/association_rule_audit.json)：关联规则筛选及一致性核对。
- [association_rules/frequent_itemsets.csv](04_supporting_analysis/association_rules/frequent_itemsets.csv)：挖掘出的频繁项集。
- [association_rules/association_rule_comparison.csv](04_supporting_analysis/association_rules/association_rule_comparison.csv)：关联规则比较。
- [association_rules/mining_algorithm_runtime.csv](04_supporting_analysis/association_rules/mining_algorithm_runtime.csv)：不同挖掘算法用时。
- [forecast_adjustment/calibration_metrics.csv](04_supporting_analysis/forecast_adjustment/calibration_metrics.csv)：校准方案评分。
- [forecast_adjustment/calibration_selection.json](04_supporting_analysis/forecast_adjustment/calibration_selection.json)：校准方案选择依据。
- [forecast_adjustment/routing_metrics.csv](04_supporting_analysis/forecast_adjustment/routing_metrics.csv)：分群路由方案评分。
- [forecast_adjustment/routing_selection.json](04_supporting_analysis/forecast_adjustment/routing_selection.json)：分群路由方案选择依据。

## 05_reproducibility｜数据划分和复现检查

- [dataset_split_summary.csv](05_reproducibility/dataset_split_summary.csv)：训练、验证和测试集摘要。
- [model_input_feature_inventory.json](05_reproducibility/model_input_feature_inventory.json)：模型输入字段清单。
- [split_audit.json](05_reproducibility/split_audit.json)：按时间划分样本的检查。
- [notebook_run_environment.json](05_reproducibility/notebook_run_environment.json)：原 Notebook 软件版本。
- [notebook_reproducibility_checks.json](05_reproducibility/notebook_reproducibility_checks.json)：Notebook 复现检查。
- [original_submission_checks.json](05_reproducibility/original_submission_checks.json)：原提交包检查。
- [repository_organization_checks.json](05_reproducibility/repository_organization_checks.json)：整理仓库时的检查。
- [presentation_forecast_reconciliation.csv](05_reproducibility/presentation_forecast_reconciliation.csv)：最终预测与原展示结果的核对。

## 06_script_archive｜各实验脚本的归档输出

- [preprocessing/order_split_audit.json](06_script_archive/preprocessing/order_split_audit.json)：预处理脚本样本划分检查。
- [classification/classifier_and_profile_metrics.json](06_script_archive/classification/classifier_and_profile_metrics.json)：分类和分群组合实验评分。
- [classification/selected_classifier_configurations.json](06_script_archive/classification/selected_classifier_configurations.json)：分类实验固定参数。
- [clustering/segment_tree_metrics.json](06_script_archive/clustering/segment_tree_metrics.json)：分群决策树评分。
- [clustering/selected_segment_tree_configurations.json](06_script_archive/clustering/selected_segment_tree_configurations.json)：分群决策树选模记录。
- [prediction/ensemble_evaluation_metrics.json](06_script_archive/prediction/ensemble_evaluation_metrics.json)：集成模型整体及分群评分。
- [prediction/ensemble_weight_selection_record.json](06_script_archive/prediction/ensemble_weight_selection_record.json)：归档的集成权重选择依据。
- [prediction/ensemble_validation_summary.csv](06_script_archive/prediction/ensemble_validation_summary.csv)：集成模型验证集评分。
- [prediction/ensemble_backtest_summary.csv](06_script_archive/prediction/ensemble_backtest_summary.csv)：集成模型历史测试评分。
- [prediction/ensemble_validation_predictions.parquet](06_script_archive/prediction/ensemble_validation_predictions.parquet)：逐笔验证订单的集成预测。
- [prediction/ensemble_backtest_predictions.parquet](06_script_archive/prediction/ensemble_backtest_predictions.parquet)：逐笔测试订单的集成预测。
- [prediction/backtest_baseline_reference.parquet](06_script_archive/prediction/backtest_baseline_reference.parquet)：复核模型时使用的基准预测。
- [prediction/ensemble_metrics_by_logistics_profile.csv](06_script_archive/prediction/ensemble_metrics_by_logistics_profile.csv)：按物流分群的集成模型评分。
- [prediction/ensemble_vs_best_single_model.json](06_script_archive/prediction/ensemble_vs_best_single_model.json)：集成模型和历史最佳单模型逐单对比。
- [prediction/ensemble_reproduction_checks.json](06_script_archive/prediction/ensemble_reproduction_checks.json)：脚本的复现核对。

Notebook 重跑会写入相应分类。组件脚本的新输出默认写到 `runs/`。
