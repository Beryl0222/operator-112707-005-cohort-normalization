"""活动工作区与可变外存预算。

训练机按约定只能使用有限的活动内存（难以分配到进程的归约张量、缓存和临时
数组）与可变中间外存。已冻结输入与已发出结果由调用者持有，不计入这里的
活动工作区；分片数据始终由输入方按版本提供，协调器只做分块读取。
"""
from __future__ import annotations

import threading
from pathlib import Path


class MemoryLedger:
    """跟踪协调器自身分配的活动内存峰值。

    所有分块缓冲（tile）都通过 :meth:`tile` 申请，超出 ``limit_bytes`` 直接
    抛出 :class:`MemoryError`。``peak_bytes`` 供测试核对预算。
    """

    def __init__(self, limit_bytes):
        self.limit_bytes = int(limit_bytes)
        self._current = 0
        self._peak = 0
        self._lock = threading.RLock()

    @property
    def current_bytes(self):
        return self._current

    @property
    def peak_bytes(self):
        return self._peak

    def tile(self, shape, dtype):
        """分配一块计入预算的零初始化数组。"""
        import numpy as np

        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        with self._lock:
            if self._current + nbytes > self.limit_bytes:
                raise MemoryError(
                    f"活动工作区预算不足：需要 {nbytes} 字节，"
                    f"已用 {self._current}/{self.limit_bytes}"
                )
            self._current += nbytes
            self._peak = max(self._peak, self._current)
        return np.zeros(shape, dtype=dtype)

    def free(self, array):
        """归还一块通过 :meth:`tile` 申请的数组。"""
        nbytes = array.size * array.dtype.itemsize
        with self._lock:
            self._current -= nbytes
            if self._current < 0:  # 防御性检查，正常不会发生
                self._current = 0

    def __repr__(self):
        return (
            f"MemoryLedger(limit={self.limit_bytes}, "
            f"current={self._current}, peak={self._peak})"
        )


class Spool:
    """受限的可变中间外存，用于在调用者未提供结果目录时物化小数组。

    所有落盘文件都在该步骤专属目录内，总量受 ``limit_bytes`` 约束；
    :meth:`cleanup` 后目录清空，不保留整步输入的永久副本。
    """

    def __init__(self, root, limit_bytes):
        self.root = Path(root)
        self.limit_bytes = int(limit_bytes)
        self.root.mkdir(parents=True, exist_ok=True)
        self._files = {}
        self._total = 0

    @property
    def total_bytes(self):
        return self._total

    def allocate(self, name, shape, dtype):
        """在外存中分配一个 ``.npy`` 数组并返回可读写的内存映射。"""
        import numpy as np

        path = self.root / f"{name}.npy"
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if self._total + nbytes > self.limit_bytes:
            raise MemoryError(
                f"可变外存预算不足：需要 {nbytes} 字节，"
                f"已用 {self._total}/{self.limit_bytes}"
            )
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        self._files[name] = (path, nbytes)
        self._total += nbytes
        return array

    def release(self, name):
        """释放指定的外存数组（重交/版本作废时回收预算）。"""
        entry = self._files.pop(name, None)
        if entry is None:
            return
        path, nbytes = entry
        try:
            path.unlink(missing_ok=True)
        finally:
            self._total -= nbytes

    def cleanup(self):
        """删除外存中的全部中间文件与专属目录。"""
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)
        self._files.clear()
        self._total = 0

    def __repr__(self):
        return f"Spool(root={self.root!s}, used={self._total}/{self.limit_bytes})"
