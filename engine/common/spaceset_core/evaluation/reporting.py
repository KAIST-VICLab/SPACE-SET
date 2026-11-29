"""Training logs and sample-weighted validation summaries."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def write(log, string):
    """Flush stdout and append a line to a log file handle."""
    sys.stdout.flush()
    log.write(string + '\n')
    log.flush()


class Report:
    """Append-mode text logger that also echoes to stdout."""

    def __init__(self, save_dir, type):
        filename = os.path.join(save_dir, f'{type}_log.txt')
        if not os.path.exists(save_dir):
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        mode = 'a' if os.path.exists(filename) else 'w'
        self.logFile = open(filename, mode)

    def write(self, string):
        print(string)
        write(self.logFile, string)

    def __del__(self):
        self.logFile.close()


class Train_Report:
    """Accumulates the running training loss over a logging interval."""

    def __init__(self):
        self.total_loss = []
        self.num_examples = 0

    def update(self, batch_size, total_loss):
        self.num_examples += batch_size
        self.total_loss.append(total_loss * batch_size)

    def compute_mean(self):
        self.total_loss = np.sum(self.total_loss) / self.num_examples

    def result_str(self, lr, period_time):
        self.compute_mean()
        return (f'Total Loss: {self.total_loss:.6f}\t'
                f'learning rate: {lr:.7f}\tTime: {period_time:.4f}')


class Test_Report:
    """Accumulates per-batch metrics and reports their means."""

    def __init__(self):
        self.psnr = []
        self.ssim = []
        self.scc = []
        self.lpips = []
        self.fid = []
        self.is_mean = []
        self.is_std = []
        self.dists = []
        self.dists_num_examples = 0
        self.num_examples = 0

    def update(self, batch_size, metrics):
        self.num_examples += batch_size
        self.psnr.append(metrics['psnr'])
        self.ssim.append(metrics['ssim'])
        self.scc.append(metrics['scc'])
        self.lpips.append(metrics['lpips'])
        self.fid.append(metrics['fid'])
        self.is_mean.append(metrics['is_mean'])
        self.is_std.append(metrics['is_std'])
        if 'dists' in metrics:
            self.dists.append(metrics['dists'] * batch_size)
            self.dists_num_examples += batch_size

    def compute_mean(self):
        self.psnr = np.sum(self.psnr) / self.num_examples
        self.ssim = np.sum(self.ssim) / self.num_examples
        self.scc = np.sum(self.scc) / self.num_examples
        self.lpips = np.sum(self.lpips) / self.num_examples
        self.fid = np.sum(self.fid) / self.num_examples
        self.is_mean = np.sum(self.is_mean) / self.num_examples
        self.is_std = np.sum(self.is_std) / self.num_examples
        if self.dists_num_examples:
            self.dists = np.sum(self.dists) / self.dists_num_examples

    def result_str(self, lpips_label='LPIPS'):
        self.compute_mean()
        dists_text = f'DISTS: {self.dists:.6f}\t' if self.dists_num_examples else ''
        return (f'PSNR: {self.psnr:.6f}\tSSIM: {self.ssim:.6f}\t'
                f'SCC: {self.scc:.6f}\t{lpips_label}: {self.lpips:.6f}\t'
                f'{dists_text}FID: {self.fid:.6f}\tIS-mean: {self.is_mean:.6f}\t'
                f'IS-std: {self.is_std:.6f}')
