"""Toán tử đồ thị tính ma trận kề Laplacian chuẩn hóa đối xứng D^{-r} (A + I)^T D^{r-1} ở dạng CSR."""
import scipy.sparse as sp

from operators.base_operator import SimGraphOp
from operators.utils import adj_to_symmetric_norm


class SymSimLaplacianGraphOp(SimGraphOp):
    """Dùng làm pre_graph_op cho SimGAMLP để lan truyền đặc trưng qua nhiều hop (mặc định r=0.5)."""

    def __init__(self, prop_steps, r=0.5):
        super(SymSimLaplacianGraphOp, self).__init__(prop_steps)
        self.r = r

    def construct_adj(self, adj):
        """Chuyển sang COO để chuẩn hóa rồi trả lại ma trận thưa CSR phục vụ nhân ma trận nhanh."""
        adj = adj.tocoo()
        adj_normalized = adj_to_symmetric_norm(adj, self.r)
        return adj_normalized.tocsr()
