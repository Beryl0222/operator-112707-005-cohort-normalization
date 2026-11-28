"""协调器的异常类型。"""


class TrNormError(Exception):
    """trnorm 所有错误的基类。"""


class InvalidInput(TrNormError):
    """未屏蔽的 NaN/无穷值，或形状、掩码等输入不合法。"""


class StaleToken(TrNormError):
    """前向令牌或伴随引用的分片版本已被替换，需要重新领取前向。

    异常文本始终给出重新领取所需的信息（步骤、工作进程、当前版本号）。
    """

    def __init__(self, message, *, step, worker, current_revision):
        super().__init__(message)
        self.step = step
        self.worker = worker
        self.current_revision = current_revision

    def reclamation_hint(self):
        """返回工作进程重新领取前向所需的提示字典。"""
        return {
            "step": self.step,
            "worker": self.worker,
            "current_revision": self.current_revision,
            "action": "claim_forward",
            "reason": "referenced revision has been superseded",
        }


class BlockedCommit(TrNormError):
    """整步接受被阻止：缺少正确版本的反传，或存在空/未领取的分片。

    未接受时运行统计保持不变。``reasons`` 逐条给出阻止原因，工作进程可据此
    重新领取前向并提交当前版本的伴随。
    """

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons) or "commit blocked")
