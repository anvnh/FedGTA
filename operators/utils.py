"""Tiện ích cho operators/: gọi thư viện C/CUDA nhân ma trận thưa (operators/csrc/), chuẩn hóa ma trận kề và cộng có trọng số."""
import torch
import scipy
import numpy as np
import os.path as osp
import scipy.sparse as sp
import numpy.ctypeslib as ctl

from ctypes import c_int
from torch import Tensor
from torch_sparse import coalesce
from scipy.sparse import csr_matrix
from torch_scatter import scatter_add
from torch_geometric.utils import add_self_loops


def csr_sparse_dense_matmul(adj, feature):
    """Nhân ma trận thưa CSR với ma trận đặc trên CPU bằng OpenMP (./csrc/libmatmul.so)."""
    file_path = osp.abspath(__file__)
    dir_path = osp.split(file_path)[0]
    ctl_lib = ctl.load_library("./csrc/libmatmul.so", dir_path)
    arr_1d_int = ctl.ndpointer(
        dtype=np.int32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    arr_1d_float = ctl.ndpointer(
        dtype=np.float32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    ctl_lib.FloatCSRMulDenseOMP.argtypes = [arr_1d_float, arr_1d_float, arr_1d_int, arr_1d_int, arr_1d_float,
                                            c_int, c_int]
    # Lưu ý: tên đúng trong ctypes là restype (mặc định không ảnh hưởng hàm trả void)
    ctl_lib.FloatCSRMulDenseOMP.restypes = None
    answer = np.zeros(feature.shape).astype(np.float32).flatten()
    data = adj.data.astype(np.float32)
    indices = adj.indices
    indptr = adj.indptr
    mat = feature.flatten()
    mat_row, mat_col = feature.shape
    ctl_lib.FloatCSRMulDenseOMP(answer, data, indices, indptr, mat, mat_row, mat_col)
    return answer.reshape(feature.shape)

def cuda_csr_sparse_dense_matmul(adj, feature):
    """Nhân ma trận thưa CSR với ma trận đặc trên GPU qua cuSPARSE (./csrc/libcudamatmul.so)."""
    file_path = osp.abspath(__file__)
    dir_path = osp.split(file_path)[0]
    ctl_lib = ctl.load_library("./csrc/libcudamatmul.so", dir_path)
    arr_1d_int = ctl.ndpointer(
        dtype=np.int32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    arr_1d_float = ctl.ndpointer(
        dtype=np.float32,
        ndim=1,
        flags="CONTIGUOUS"
    )
    ctl_lib.FloatCSRMulDense.argtypes = [arr_1d_float, c_int, arr_1d_float, arr_1d_int, arr_1d_int, arr_1d_float, c_int,
                                         c_int]
    # Lưu ý: tên đúng trong ctypes là restype
    ctl_lib.FloatCSRMulDense.restypes = c_int
    answer = np.zeros(feature.shape).astype(np.float32).flatten()
    data = adj.data.astype(np.float32)
    data_nnz = len(data)
    indices = adj.indices
    indptr = adj.indptr
    mat = feature.flatten()
    mat_row, mat_col = feature.shape
    ctl_lib.FloatCSRMulDense(answer, data_nnz, data, indices, indptr, mat, mat_row, mat_col)
    return answer.reshape(feature.shape)

def adj_to_symmetric_norm(adj, r):
    """Chuẩn hóa ma trận kề có self-loop theo công thức tổng quát: D^{-r} (A + I)^T D^{r-1}."""
    adj = adj + sp.eye(adj.shape[0])
    degrees = np.array(adj.sum(1))
    r_inv_sqrt_left = np.power(degrees, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    adj_normalized = adj.dot(r_mat_inv_sqrt_left).transpose().dot(r_mat_inv_sqrt_right)
    return adj_normalized

def one_dim_weighted_add(feat_list, weight_list):
    """Tổng có trọng số dùng chung 1 vector trọng số 1D [K] cho mọi nút (chế độ simple / simple_allow_neg)."""
    if not isinstance(feat_list, list) or not isinstance(weight_list, Tensor):
        raise TypeError("This function is designed for list(feature) and tensor(weight)!")
    elif len(feat_list) != weight_list.shape[0]:
        raise ValueError("The feature list and the weight list have different lengths!")
    elif len(weight_list.shape) != 1:
        raise ValueError("The weight list should be a 1d tensor!")
    feat_shape = feat_list[0].shape
    feat_reshape = torch.vstack([feat.view(1, -1).squeeze(0) for feat in feat_list])
    weighted_feat = (feat_reshape * weight_list.view(-1, 1)).sum(dim=0).view(feat_shape)
    return weighted_feat

def two_dim_weighted_add(feat_list, weight_list):
    """Tổng có trọng số riêng cho từng nút dùng ma trận trọng số 2D [N, K] qua batch matmul (chế độ gate / ori_ref / jk)."""
    if not isinstance(feat_list, list) or not isinstance(weight_list, Tensor):
        raise TypeError("This function is designed for list(feature) and tensor(weight)!")
    elif len(feat_list) != weight_list.shape[1]:
        raise ValueError("The feature list and the weight list have different lengths!")
    elif len(weight_list.shape) != 2:
        raise ValueError("The weight list should be a 2d tensor!")
    # feat_reshape: [N, d, K], weight_reshape: [N, K, 1] -> bmm ra [N, d]
    feat_reshape = torch.stack(feat_list, dim=2)
    weight_reshape = weight_list.unsqueeze(dim=2)
    weighted_feat = torch.bmm(feat_reshape, weight_reshape).squeeze(dim=2)
    return weighted_feat

def squeeze_first_dimension(feat_list):
    """Loại bỏ chiều batch thừa nếu tensor đầu vào có 3 chiều (vd: [1, N, d] -> [N, d])."""
    if isinstance(feat_list, Tensor):
        if len(feat_list.shape) == 3:
            feat_list = feat_list[0]
    elif isinstance(feat_list, list):
        if len(feat_list[0].shape) == 3:
            for i in range(len(feat_list)):
                feat_list[i] = feat_list[i].squeeze(dim=0)
    return feat_list