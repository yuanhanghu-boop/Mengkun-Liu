"""WP4 的第三条基线：在合成数据上训练的小型 U-Net（PyTorch，CPU）。

输入：N_T 个温度的光电流图（先除以整叠图的最大值）加一个薄膜掩模通道。
输出两个通道：归一化的局部 Tc，(Tc − TC_REF)/TC_SCALE；缺陷的对数几率（经 sigmoid 是概率）。
三层下采样（每层 2×2 最大池化）。图的边长不是 8 的整数倍时，在外圈补零凑够（薄膜之外的输入本来就是 0），输出再裁回原来的大小；
边长已经是 8 的整数倍时与不补完全一样。
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .synth import add_noise

TC_REF, TC_SCALE = 8.2, 0.2          # 输出的归一化：Tc = TC_REF + TC_SCALE × 网络输出 (K)


def _block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(4, c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(4, c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_channels, base=24):
        super().__init__()
        c = [base, 2 * base, 4 * base, 8 * base]
        self.enc = nn.ModuleList([_block(in_channels, c[0]), _block(c[0], c[1]), _block(c[1], c[2])])
        self.mid = _block(c[2], c[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, stride=2), nn.ConvTranspose2d(c[2], c[1], 2, stride=2),
                                 nn.ConvTranspose2d(c[1], c[0], 2, stride=2)])
        self.dec = nn.ModuleList([_block(c[3], c[2]), _block(c[2], c[1]), _block(c[1], c[0])])
        self.head = nn.Conv2d(c[0], 2, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        ny, nx = x.shape[-2:]
        py, px = -ny % 8, -nx % 8                            # 要补的行数、列数
        if py or px:
            x = nn.functional.pad(x, (px // 2, px - px // 2, py // 2, py - py // 2))
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)[..., py // 2:py // 2 + ny, px // 2:px // 2 + nx]


def to_input(stack, mask):
    """把（带噪声的）图叠 (N, N_T, ny, nx) 变成网络输入：每个样本除以薄膜内的最大值，薄膜外置 0，加掩模通道。"""
    stack = np.asarray(stack, np.float32)
    scale = np.abs(stack[:, :, mask]).max(axis=(1, 2))[:, None, None, None]
    x = np.where(mask, stack / np.maximum(scale, 1e-30), 0.0)
    m = np.broadcast_to(mask[None, None].astype(np.float32), (len(stack), 1, *mask.shape))
    return np.concatenate([x, m], axis=1).astype(np.float32)


def predict(model, stack, mask, batch=32):
    """对一批图叠给出 (Tc 图 (K), 缺陷概率图)，形状都是 (N, ny, nx)；薄膜之外是 NaN 和 0。"""
    model.eval()
    x = torch.from_numpy(to_input(stack, mask))
    with torch.no_grad():
        y = torch.cat([model(x[k:k + batch]) for k in range(0, len(x), batch)]).numpy()
    tc = np.where(mask, TC_REF + TC_SCALE * y[:, 0], np.nan)
    return tc, np.where(mask, 1 / (1 + np.exp(-y[:, 1])), 0.0)


def train(data, val, mask, snr_range, line_fraction, base=24, epochs=60, batch_size=16, lr=2e-3, seed=0,
          seg_weight=0.5, pos_weight=10.0, log=print):
    """训练 U-Net。data、val 是字典：stack (N, N_T, ny, nx)（无噪声）、tc、defect_mask，可选 ref (N,)。

    ref 是定义信噪比用的参考信号（见 synth.add_noise）；没有给就用每叠图自己的最大值。

    每个批次现加噪声（信噪比在 snr_range 内对数均匀取，另加逐行偏移），并随机做左右、上下翻转
    （器件对两条中线都对称）。损失 = 薄膜内 Tc 的 Smooth-L1 + seg_weight × 缺陷的加权交叉熵。
    返回 (模型, 训练记录)。验证指标是信噪比 30 时全部薄膜像素上 Tc 的方均根误差 (K)：含缺陷，也含评估窗口之外的展宽段，
    所以比报告里的"背景误差"大。
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet(data["stack"].shape[1] + 1, base)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(data["stack"]) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    m = torch.from_numpy(mask.astype(np.float32))[None]
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_weight))
    huber = nn.SmoothL1Loss(reduction="none", beta=0.25)
    ref = lambda d, i: None if d.get("ref") is None else d["ref"][i]
    val_noisy = np.stack([add_noise(s, 30.0, np.random.default_rng(1000 + k), line_fraction, ref(val, k))[0]
                          for k, s in enumerate(val["stack"])])
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = rng.permutation(len(data["stack"]))
        for k in range(0, len(order), batch_size):
            idx = np.sort(order[k:k + batch_size])
            snr = np.exp(rng.uniform(np.log(snr_range[0]), np.log(snr_range[1]), len(idx)))
            noisy = np.stack([add_noise(data["stack"][i], s, rng, line_fraction, ref(data, i))[0] for i, s in zip(idx, snr)])
            x = torch.from_numpy(to_input(noisy, mask))
            t_tc = torch.from_numpy((data["tc"][idx] - TC_REF) / TC_SCALE).float()
            t_def = torch.from_numpy(data["defect_mask"][idx].astype(np.float32))
            for dim in (2, 3):                                   # 翻转：输入和目标一起翻（掩模对称，不变）
                if rng.random() < 0.5:
                    x, t_tc, t_def = x.flip(dim), t_tc.flip(dim - 1), t_def.flip(dim - 1)
            y = model(x)
            loss = ((huber(y[:, 0], t_tc) + seg_weight * bce(y[:, 1], t_def)) * m).sum() / (m.sum() * len(idx))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if epoch % 5 == 0 or epoch == epochs:
            tc, _ = predict(model, val_noisy, mask)
            rmse = float(np.sqrt(np.mean((tc - val["tc"])[:, mask] ** 2)))
            history.append({"epoch": epoch, "train_loss": total / len(order), "val_tc_rmse_all_film_K": rmse})
            log(f"    第 {epoch} 轮：训练损失 {total / len(order):.4f}，验证 Tc 方均根误差 {rmse * 1e3:.1f} mK")
    return model, history
