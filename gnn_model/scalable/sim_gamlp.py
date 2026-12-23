"""Mô hình cục bộ SimGAMLP (phiên bản rút gọn của GAMLP) được sử dụng trong FedGTA."""
from gnn_model.scalable.base_model import SimBaseSGModel
from gnn_model.scalable.simple_models import SimMultiLayerPerceptron
from operators.graph_operator.symmetrical_simgraph_laplacian_operator import SymSimLaplacianGraphOp
from operators.message_operator.sim_message_operator.sim_learnable_weighted_messahe_op import SimLearnableWeightedMessageOp

class SimGAMLP(SimBaseSGModel):
    """Lắp ghép 3 thành phần: lan truyền Laplacian đối xứng -> tổng hợp trọng số kiểu JK (có attention) -> MLP."""

    def __init__(self, prop_steps, r, feat_dim, output_dim, hidden_dim, num_layers, dropout):
        super(SimGAMLP, self).__init__(prop_steps, feat_dim, output_dim)
        # 1. Tính [X, A_norm X, ..., A_norm^K X] một lần ở bước tiền xử lý
        self.pre_graph_op = SymSimLaplacianGraphOp(prop_steps, r=r)
        # 2. Tổng hợp các hop 0..prop_steps bằng cơ chế attention kiểu Jumping Knowledge ("jk")
        self.pre_msg_op = SimLearnableWeightedMessageOp(0, prop_steps + 1, "jk", prop_steps, feat_dim)
        # 3. Mạng MLP phân loại đầu ra logits [N, output_dim]
        self.base_model = SimMultiLayerPerceptron(feat_dim, hidden_dim, num_layers, output_dim, dropout)