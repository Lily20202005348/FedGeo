from .cosplace import CosPlace
from .convap import ConvAP
from .gem import GeMPool
from .mixvpr import MixVPR

# NetVLAD 延迟导入：因为它需要 faiss，而 faiss 在 Windows 上安装较复杂
# 只有在实际使用 NetVLAD 时才会导入（在 helper.py 中处理）
# 这样可以避免在不需要 NetVLAD 时安装 faiss