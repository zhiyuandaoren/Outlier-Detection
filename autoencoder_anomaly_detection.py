#!/usr/bin/env python3
"""
基于 NumPy 实现的浅层自编码器异常检测示例。

功能：
1. 生成带有异常点的二维样本数据（默认）。
2. 训练一个单隐藏层自编码器。
3. 使用重构误差作为异常分数。
4. 根据分位数阈值判定异常，并输出结果。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass
class AutoencoderConfig:
    input_dim: int
    hidden_dim: int = 8
    learning_rate: float = 0.01
    epochs: int = 500
    seed: int = 42


class SimpleAutoencoder:
    def __init__(self, config: AutoencoderConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)

        # Xavier 初始化
        limit1 = np.sqrt(6 / (config.input_dim + config.hidden_dim))
        self.W1 = rng.uniform(-limit1, limit1, size=(config.input_dim, config.hidden_dim))
        self.b1 = np.zeros((1, config.hidden_dim))

        limit2 = np.sqrt(6 / (config.hidden_dim + config.input_dim))
        self.W2 = rng.uniform(-limit2, limit2, size=(config.hidden_dim, config.input_dim))
        self.b2 = np.zeros((1, config.input_dim))

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    @staticmethod
    def _relu_grad(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        h = self._relu(z1)
        y_hat = h @ self.W2 + self.b2
        return z1, h, y_hat

    def fit(self, X: np.ndarray) -> list[float]:
        n = X.shape[0]
        lr = self.config.learning_rate
        losses: list[float] = []

        for epoch in range(1, self.config.epochs + 1):
            z1, h, y_hat = self.forward(X)
            diff = y_hat - X
            loss = np.mean(np.sum(diff**2, axis=1))
            losses.append(loss)

            # 反向传播（MSE）
            d_y_hat = (2.0 / n) * diff
            dW2 = h.T @ d_y_hat
            db2 = np.sum(d_y_hat, axis=0, keepdims=True)

            d_h = d_y_hat @ self.W2.T
            d_z1 = d_h * self._relu_grad(z1)
            dW1 = X.T @ d_z1
            db1 = np.sum(d_z1, axis=0, keepdims=True)

            # 参数更新
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

            if epoch % max(1, self.config.epochs // 10) == 0:
                print(f"Epoch {epoch:>4}/{self.config.epochs}, Loss={loss:.6f}")

        return losses

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        _, _, y_hat = self.forward(X)
        return np.mean((X - y_hat) ** 2, axis=1)


def make_dataset(
    normal_samples: int = 1000,
    anomaly_samples: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成二维数据：
    - 正常样本来自均值 0、方差较小的高斯分布；
    - 异常样本来自远离中心的分布。
    """
    rng = np.random.default_rng(seed)
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(normal_samples, 2))
    X_anom = rng.normal(loc=6.0, scale=0.8, size=(anomaly_samples, 2))

    X = np.vstack([X_normal, X_anom])
    y = np.hstack([np.zeros(normal_samples, dtype=int), np.ones(anomaly_samples, dtype=int)])
    return X, y


def zscore_normalize(X_train: np.ndarray, X_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X_train.mean(axis=0, keepdims=True)
    sigma = X_train.std(axis=0, keepdims=True)
    sigma[sigma == 0] = 1.0
    return (X_train - mu) / sigma, (X_all - mu) / sigma, (mu, sigma)


def main() -> None:
    parser = argparse.ArgumentParser(description="基于自编码器的异常检测（NumPy 版）")
    parser.add_argument("--normal", type=int, default=1000, help="正常样本数量")
    parser.add_argument("--anomaly", type=int, default=50, help="异常样本数量")
    parser.add_argument("--hidden", type=int, default=8, help="隐藏层维度")
    parser.add_argument("--epochs", type=int, default=500, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.01, help="学习率")
    parser.add_argument("--threshold-quantile", type=float, default=0.95, help="阈值分位数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    X, y = make_dataset(args.normal, args.anomaly, args.seed)

    # 仅使用正常样本训练自编码器（常见做法）
    X_train = X[y == 0]
    X_train_norm, X_all_norm, _ = zscore_normalize(X_train, X)

    model = SimpleAutoencoder(
        AutoencoderConfig(
            input_dim=X.shape[1],
            hidden_dim=args.hidden,
            learning_rate=args.lr,
            epochs=args.epochs,
            seed=args.seed,
        )
    )
    model.fit(X_train_norm)

    train_errors = model.reconstruction_error(X_train_norm)
    threshold = np.quantile(train_errors, args.threshold_quantile)

    all_errors = model.reconstruction_error(X_all_norm)
    y_pred = (all_errors > threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y == 1)))
    fp = int(np.sum((y_pred == 1) & (y == 0)))
    fn = int(np.sum((y_pred == 0) & (y == 1)))
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)

    print("\n===== 检测结果 =====")
    print(f"阈值（训练集误差的 {args.threshold_quantile:.2%} 分位数）: {threshold:.6f}")
    print(f"检测为异常数量: {y_pred.sum()} / {len(y_pred)}")
    print(f"真实异常数量: {y.sum()} / {len(y)}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")


if __name__ == "__main__":
    main()
