"""Lớp cơ sở cho toán tử đồ thị (SimGraphOp - lan truyền qua cạnh) và toán tử thông điệp (SimMessageOp - gộp các hop)."""
import torch
import platform
import numpy as np
import torch.nn as nn
import scipy.sparse as sp

from torch import Tensor
from operators.utils import csr_sparse_dense_matmul, cuda_csr_sparse_dense_matmul


class SimGraphOp:
    """Xây dựng ma trận kề chuẩn hóa và thực hiện prop_steps bước lan truyền đặc trưng trên đồ thị."""

    def __init__(self, prop_steps):
        self.prop_steps = prop_steps
        self.adj = None

    def construct_adj(self, adj):
        """Lớp con định nghĩa cách chuẩn hóa ma trận kề."""
        raise NotImplementedError

    def propagate(self, adj, feature):
        """Trả về danh sách các FloatTensor [X, A_norm X, A_norm^2 X, ..., A_norm^K X]."""
        self.adj = self.construct_adj(adj)
        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")
        prop_feat_list = [feature]
        for _ in range(self.prop_steps):
            feat_temp = ada_platform_one_step_propagation(self.adj, prop_feat_list[-1])
            prop_feat_list.append(feat_temp)
        return [torch.FloatTensor(feat) for feat in prop_feat_list]


class SimMessageOp(nn.Module):
    """Lớp cơ sở cho toán tử gộp (aggregate/combine) danh sách đặc trưng từ nhiều bước lan truyền."""

    def __init__(self, start=None, end=None):
        super(SimMessageOp, self).__init__()
        self.aggr_type = None
        # Phạm vi chỉ số hop được sử dụng: [start, end)
        self.start, self.end = start, end

    def aggr_type(self):
        # Lưu ý: bị thuộc tính instance self.aggr_type che khuất (không ảnh hưởng khi gọi)
        return self.aggr_type

    def combine(self, feat_list):
        """Lớp con cài đặt cách kết hợp danh sách tensor đặc trưng."""
        return NotImplementedError

    def aggregate(self, feat_list):
        """Kiểm tra kiểu dữ liệu đầu vào rồi gọi combine()."""
        if not isinstance(feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The feature matrices must be tensors!")
        return self.combine(feat_list)
    
def ada_platform_one_step_propagation(adj, x):
    """Chọn tự động phép nhân ma trận thưa: dùng thư viện C/OpenMP trên Linux, fallback về scipy.dot trên hệ điều hành khác."""
    if platform.system() == "Linux":
        one_step_prop_x = csr_sparse_dense_matmul(adj, x)
    else:
        one_step_prop_x = adj.dot(x)
    return one_step_prop_x