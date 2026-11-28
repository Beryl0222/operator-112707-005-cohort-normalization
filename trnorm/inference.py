"""推理端运行统计存储。

只保存并对外暴露**已接受**步骤的运行均值/方差；未接受步骤的任何中间量
都不会出现在这里。发布按 (步骤标识, 步骤版本) 去重，重复接受同一版本是
幂等操作，运行统计不会被二次衰减。
"""
from __future__ import annotations

import threading

import numpy as np


class InferenceStore:
    def __init__(self, initial_mean, initial_var):
        mean = np.asarray(initial_mean, dtype=np.float32)
        var = np.asarray(initial_var, dtype=np.float32)
        if mean.shape != var.shape:
            raise ValueError("初始运行均值与方差形状必须一致")
        if not (np.isfinite(mean).all() and np.isfinite(var).all()):
            raise ValueError("初始运行统计必须全部有限")
        self._mean = mean.copy()
        self._var = var.copy()
        self._accepted_step = None
        self._accepted_version = None
        self._lock = threading.RLock()

    @property
    def shape(self):
        return self._mean.shape

    def snapshot(self):
        """返回最后一次接受的运行统计只读副本。

        即使尚无任何步骤接受，也始终可以查到初始统计。
        """
        with self._lock:
            mean = self._mean.copy()
            var = self._var.copy()
            mean.setflags(write=False)
            var.setflags(write=False)
            return {
                "running_mean": mean,
                "running_var": var,
                "step": self._accepted_step,
                "version": self._accepted_version,
            }

    def publish(self, step_id, version_label, new_mean, new_var, occupied):
        """发布一次整步接受后的运行统计。

        ``occupied`` 为布尔 (G, F)：本步存在有效观测的组特征才更新，
        空分组保留原运行统计。同一 (step_id, version_label) 重复发布时
        原样返回且不再次衰减。
        """
        with self._lock:
            if (
                self._accepted_step == step_id
                and self._accepted_version == version_label
            ):
                return False
            if new_mean.shape != self._mean.shape:
                raise ValueError("运行统计形状与初始化不一致")
            occupied = np.asarray(occupied, dtype=bool)
            self._mean = np.where(occupied, np.asarray(new_mean, np.float32),
                                  self._mean).astype(np.float32)
            self._var = np.where(occupied, np.asarray(new_var, np.float32),
                                 self._var).astype(np.float32)
            self._accepted_step = step_id
            self._accepted_version = version_label
            return True

    def accepted_version(self):
        with self._lock:
            return self._accepted_step, self._accepted_version
