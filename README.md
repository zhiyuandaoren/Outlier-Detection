# 基于自编码器的异常检测示例

这个仓库提供了一个**纯 NumPy** 实现的自编码器异常检测程序：

- 使用正常样本训练自编码器；
- 使用重构误差（reconstruction error）作为异常分数；
- 通过训练集误差分位数设置阈值并检测异常。

## 运行方式

```bash
python3 autoencoder_anomaly_detection.py
```

可选参数：

```bash
python3 autoencoder_anomaly_detection.py \
  --normal 1000 \
  --anomaly 50 \
  --hidden 8 \
  --epochs 500 \
  --lr 0.01 \
  --threshold-quantile 0.95
```

## 参数说明

- `--normal`: 正常样本数量（默认 1000）
- `--anomaly`: 异常样本数量（默认 50）
- `--hidden`: 隐藏层维度（默认 8）
- `--epochs`: 训练轮数（默认 500）
- `--lr`: 学习率（默认 0.01）
- `--threshold-quantile`: 阈值对应分位数（默认 0.95）

## 输出示例

程序会输出：

- 训练过程的损失；
- 自动计算的异常阈值；
- 预测异常数与真实异常数；
- Precision / Recall 指标。
