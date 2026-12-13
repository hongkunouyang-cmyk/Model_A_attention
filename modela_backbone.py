"""ModelA 主干入口。返回本目录 PhysicsNeMo 源码中的原生 Transolver。"""

from pathlib import Path
import sys


def build_transolver(
    state_dim: int, forcing_dim: int, embedding_dim: int, *,
    plus: bool = False, time_input: bool = False,
    n_layers: int = 4, n_hidden: int = 256, n_head: int = 8, slice_num: int = 32,
):
    """fx 的最后一维依次为上一步状态和本步激励，输出宽度等于 state_dim。"""
    if min(state_dim, forcing_dim, embedding_dim, n_layers, n_hidden, n_head, slice_num) < 1:
        raise ValueError("通道数和网络尺寸必须为正整数")
    checkout = Path(__file__).resolve().parent / "physicsnemo-main"
    source = checkout / "physicsnemo" / "models" / "transolver" / "transolver.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))

    from physicsnemo.models.transolver import Transolver

    if Path(sys.modules[Transolver.__module__].__file__).resolve() != source.resolve():
        raise ImportError("当前进程已载入其他版本的 PhysicsNeMo，请在新进程启动本入口")
    return Transolver(
        functional_dim=state_dim + forcing_dim, embedding_dim=embedding_dim,
        out_dim=state_dim, structured_shape=None, unified_pos=False,
        n_layers=n_layers, n_hidden=n_hidden, n_head=n_head, slice_num=slice_num,
        time_input=time_input, use_te=False, plus=plus,
    )
