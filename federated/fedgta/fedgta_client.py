"""Cài đặt Client của thuật toán FedGTA: train GNN cục bộ, lan truyền nhãn (LP), tính graph moment và trọng số entropy ngược."""
import math
import torch
import torch.nn.functional as F

from federated.base import Client
from gnn_model.gm import compute_moment
from tasks.node_cls import SGLNodeClassification
from gnn_model.scalable.sim_gamlp import SimGAMLP
from gnn_model.label_propagation import NonParaLP
from utils import sparse_mx_to_torch_sparse_tensor


def info_entropy_rev(vec, num_neig, eps=1e-8):
    """Tính trọng số tổng hợp dựa trên entropy ngược có trọng số bậc nút (degree-weighted reversed entropy).

    Công thức: sum_v d_v * (C * e^{-1} + sum_c p_{v,c} * log(p_{v,c} + eps))
    - vec: phân bố xác suất mềm sau LP (kích thước [N, C]), nhiệt độ làm mềm T = args.temperature
    - num_neig: bậc của từng nút d_v (tổng hàng của ma trận kề)
    - Phân bố càng tự tin (entropy thấp) và nút càng nhiều hàng xóm => trọng số agg_w càng lớn.
    """
    return (num_neig.sum()) * vec.shape[1] * math.exp(-1) + torch.sum(torch.multiply(num_neig, torch.sum(torch.multiply(vec, torch.log(vec+eps)), dim=1)))


class FedGTAClient(Client):
    """Client FedGTA sở hữu mô hình SimGAMLP cục bộ, tác vụ phân loại nút và bộ lan truyền nhãn NonParaLP."""

    def __init__(self, client_id, dataset, args, device):
        super(FedGTAClient, self).__init__(client_id, dataset, args, device)

    def init_model(self, param=None):
        """Khởi tạo mô hình SimGAMLP, tác vụ SGLNodeClassification, NonParaLP và bậc nút của subgraph."""
        print(f"Client {self.client_id} initialize, "
              f"please wait (depending on the size of subgraph)...")
        # Lưu ý: đang hardcode prop_steps=3, r=0.5, num_layers=3 (chưa đọc args.gnn_num_layers)
        self.model = SimGAMLP(prop_steps=3, r=0.5, feat_dim=self.input_dim, output_dim=self.output_dim,
                                hidden_dim=self.hidden_dim, num_layers=3, dropout=self.gnn_dropout)
        if param is not None:
            self.set_state_dict_deep_copy(param)
        # Trong __init__ của SGLNodeClassification sẽ tiền xử lý lan truyền đặc trưng [X, AX, A^2X, A^3X] một lần duy nhất
        self.task = SGLNodeClassification(args=self.args, dataset=self.local_subgraph, model=self.model,
                                         device=self.device)
        # Bộ lan truyền nhãn phi tham số (không cần train) dùng để sinh đặc trưng cấu trúc-nhãn
        self.LP = NonParaLP(prop_steps=self.args.lp_prop, num_class=self.output_dim, subgraph=self.local_subgraph, device=self.device)
        # Tính bậc của từng nút (số láng giềng) trên đồ thị con để cân trọng số entropy ngược
        self.num_neig = torch.sparse.sum(
            sparse_mx_to_torch_sparse_tensor(self.local_subgraph.adj), dim=1).to_dense().to(self.device)

    def client_execute(self, round_id):
        """Thực hiện 1 vòng FL tại client: train cục bộ -> softmax -> LP -> tính moment & trọng số gửi lên Server."""
        client_output = {}
        # 1. Huấn luyện mô hình SimGAMLP trên subgraph cục bộ trong gnn_num_epochs epoch
        _, _, local_model, _, eval_output, loss_train = self.task.execute(round_id, self.client_id)
        client_output["local_models"] = local_model
        # 2. Chuyển logits (ở epoch cuối) thành xác suất mềm (soft labels)
        eval_output = F.softmax(eval_output.detach(), dim=1)
        # 3. Gán soft labels cho các nút chưa gán nhãn (val | test) rồi chạy lan truyền nhãn
        self.LP.preprocess(soft_label=eval_output)
        lp_labels, lp_labels_dis = self.LP.propagate()
        # 4. Tính Graph Moments theo chiều nút (dim="v") trên nhãn sau LP và duỗi thành vector 1D
        lp_moment_v = compute_moment(x=lp_labels, num_moments=self.args.num_moments, dim="v", moment_type=self.args.moment_type)
        client_output["lp_moment_v"] = lp_moment_v.view(-1)
        # 5. Tính trọng số tin cậy tổng hợp dựa trên entropy ngược của phân bố nhãn LP (làm mềm theo temperature)
        client_output["agg_w"] = info_entropy_rev(lp_labels_dis, self.num_neig)
        return client_output

    def update_local(self, client_input):
        """Cập nhật trọng số mô hình cục bộ bằng mô hình đã được Server tổng hợp riêng cho client này."""
        aggregated_model = client_input["aggregated_model"]
        self.set_state_dict_deep_copy(aggregated_model)
