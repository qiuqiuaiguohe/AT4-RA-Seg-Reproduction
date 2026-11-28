# RA-Seg 小规模 CT 肺结节分割复现

本项目在 10 例 NSCLC Radiogenomics CT 上复现公开 RA-Seg 权重的推理，并测试逐目标定位条件下的后处理和局部补跑。原始复现的平均 Dice 为 **0.2995**。探索性方案使用参考标注生成的逐目标框，平均 Dice 为 **0.6449**。该方案在同一队列上开发，泛化表现有待独立验证。

- [论文 PDF](paper.pdf)与 [XeLaTeX 源稿](paper.tex)
- [病例名单](results/cases.json)与[逐例基线](results/ras_metrics.csv)
- [逐例完整优化结果](results/lesion_fallback_complete.json)与[误差叠图](results/overlays.png)

## 环境与数据

本地预处理和离线分析使用 Python 3.11 与 `requirements.txt`。CUDA 推理在 AutoDL RTX 4090 的原有 Python 3.10 环境完成。部署 CUDA 时按 GPU 和驱动安装兼容的 PyTorch，再安装 MONAI 和 NumPy。作者原仓库使用 TorchIO 0.18.85，本地实测版本为 1.2.1。

从 [TCIA NSCLC Radiogenomics](https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/) 获取 CT 和 DICOM SEG。按脚本预期将病例放到 `~/medai_data/NSCLC_EGFR/nsclc_radiogenomics/` 和 `~/medai_data/NSCLC_EGFR_SEG/nsclc_radiogenomics/`，保留病例及序列层级。如果本地有 `~/Downloads/R01-003_results_backup.tar.gz`，脚本额外读取旧轮次输入并生成对照。生成基线输入无需该备份。R231 权重路径见预处理脚本。RA-Seg 权重来自[作者仓库](https://github.com/Gollini/NSCLC_Radiogenomics)，SHA-256 为 `bdc6b8e42667c252b90e8fbd53806a853a167b442caa693f2e9c7621b363ea63`。影像、权重、大型张量和原始推理备份单独保存。

## 运行步骤

以下命令以本仓库根目录为工作目录。预处理脚本使用新输出目录，重跑时请使用单独工作区保存既有运行。

```bash
python -m pip install -r requirements.txt
python src/prepare_cohort.py --scan
python src/compare_R01_003.py
python src/prepare_cohort.py
python src/run_cohort.py src/cohort10/inputs /path/to/radgen_finetune.pt results_gpu/smoke --case R01-003
python src/run_cohort.py src/cohort10/inputs /path/to/radgen_finetune.pt results_gpu/baseline
```

GPU 脚本输出每例的 `prob.npy`、`seg.npy`、`metrics.json` 和汇总指标。离线脚本读取 `src/cohort10/ras_results.tar.gz`，其历史归档结构为 `results/R01-003/` 和 `remaining-results/<case>/`。用新推理生成对应目录时，将 R01-003 放入 `results/`，其余 9 例放入 `remaining-results/` 后打包。仅加载本实验生成的 BBox 文件，旧格式采用 NumPy pickle 序列化。

```bash
python src/optimize_postprocess.py
python src/optimize_components.py
python src/optimize_lesion_windows.py
python src/lesion_pilot.py
python src/run_cohort.py src/cohort10/lesion_pilot/inputs /path/to/radgen_finetune.pt results_gpu/pilot
```

将逐目标概率图以 trilinear、`align_corners=False` 逆映射到各自 128³ 窗口并保存到 `src/cohort10/lesion_pilot/results/<目标ID>/prob.npy`。运行 `python src/evaluate_lesion_fallback.py`，再运行 `python src/prepare_lesion_fallback.py` 生成其余被触发目标。用同一权重运行这些输入，逆映射后的概率图或 0.5 二值掩膜放到 `src/cohort10/lesion_fallback_pending/results/<目标ID>/prob.npy`，然后运行 `python src/evaluate_lesion_fallback.py --complete`。最终指标统一在原 256³ 肺 ROI 网格计算。

`src/models/` 来自 Gollini 和 Yaqub 的 MIT 许可仓库，基于提交 `c877b18293b41b1befcc717b21341aa5e167290b`。许可证见 [LICENSE](LICENSE)。

## 重新生成论文

在仓库根目录运行两次 `xelatex -interaction=nonstopmode -halt-on-error paper.tex`，第二次解析交叉引用。
