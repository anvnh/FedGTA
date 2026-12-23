"""Các lớp cơ sở (abstract base classes) định nghĩa vai trò chung Role, Server và Client trong FL."""
import copy


class Role:
    """Lớp cha lưu thông số mô hình và siêu tham số huấn luyện dùng chung cho cả Server và Client."""

    def __init__(self, dataset, args, device):
        self.args = args
        self.model_name = args.gnn_model
        self.input_dim = dataset.input_dim
        self.output_dim = dataset.output_dim
        self.device = device
        self.model = None
        self.gnn_lr = args.gnn_lr
        self.gnn_weight_decay = args.gnn_weight_decay
        self.gnn_num_epochs = args.gnn_num_epochs
        self.gnn_dropout = args.gnn_dropout
        self.hidden_dim = 64  # Kích thước tầng ẩn mặc định của MLP

    def init_model(self):
        raise NotImplementedError

    def set_state_dict_deep_copy(self, state_dict):
        """Nạp trọng số mô hình bằng deep copy để tránh các client/server dùng chung tham chiếu bộ nhớ."""
        self.model.load_state_dict(state_dict=copy.deepcopy(state_dict))


class Server(Role):
    """Lớp cơ sở của Server: giữ thông tin toàn cục (dataset.global_data) và thực hiện tổng hợp mô hình."""

    def __init__(self, dataset, args, device):
        super(Server, self).__init__(dataset, args, device)
        self.dataset = dataset
        self.global_data = dataset.global_data
        self.num_nodes = self.global_data.num_nodes
        self.init_model()

    def init_model(self):
        raise NotImplementedError

    def server_execute(self, server_input):
        """Nhận output từ các client được chọn, thực hiện tổng hợp và trả kết quả cho từng client."""
        raise NotImplementedError


class Client(Role):
    """Lớp cơ sở của Client: giữ đồ thị con cục bộ (local_subgraph) và huấn luyện trên dữ liệu riêng."""

    def __init__(self, client_id, dataset, args, device):
        super(Client, self).__init__(dataset, args, device)
        self.client_id = client_id
        self.local_subgraph = dataset.subgraphs[client_id]
        self.num_nodes = self.local_subgraph.num_nodes

    def init_model(self, param):
        raise NotImplementedError

    def client_execute(self, round_id):
        """Thực thi huấn luyện cục bộ trong một vòng FL và đóng gói dữ liệu gửi lên Server."""
        raise NotImplementedError

    def update_local(self, client_input):
        """Cập nhật mô hình cục bộ bằng trọng số đã tổng hợp từ Server."""
        raise NotImplementedError

