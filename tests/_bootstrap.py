"""测试护栏：所有测试模块必须先 import 本模块（效果见下方注释）。

默认无条件禁止真实下载与真实训练，即使本机有 GPU：
- socket 级补丁：任何网络连接尝试直接抛异常（禁下载、禁联网）；
- 训练护栏：MINIME_TESTS_ALLOW_TRAIN 环境变量默认为关，
  minime.train.run_real_backend_training 只有显式设为 1 才放行
  （几分钟级玩具任务，CI 不跑这条路径）。
"""

import os
import socket

os.environ.setdefault("MINIME_TESTS_ALLOW_TRAIN", "0")

_ORIGINAL_CONNECT = socket.socket.connect


def _blocked_connect(self, address):
    raise RuntimeError(
        f"测试护栏：禁止网络访问（尝试连接 {address!r}）。"
        "MiniMe 测试必须离线可跑，真实下载一律不允许。"
    )


socket.socket.connect = _blocked_connect


def _blocked_create_connection(*args, **kwargs):
    raise RuntimeError("测试护栏：禁止网络访问（socket.create_connection）。")


socket.create_connection = _blocked_create_connection
