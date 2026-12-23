"""Cấu hình toàn bộ siêu tham số (hyperparameters) cho FedGTA qua dòng lệnh (argparse)."""
import argparse


# Khởi tạo bộ phân tích tham số dòng lệnh
parser = argparse.ArgumentParser()

# --- Cấu hình chung & dữ liệu ---
parser.add_argument('--seed', help='seed everything', type=int, default=2023)                   # Seed cố định để tái lập kết quả
parser.add_argument('--root', help='data root', type=str, default="./data")                   # Thư mục gốc chứa dữ liệu
parser.add_argument('--name', help='data name', type=str, default="PubMed")                   # Tên bộ dữ liệu: Cora, CiteSeer, PubMed
# Lưu ý: argparse dùng type=bool nên mọi chuỗi khác rỗng (kể cả "False") đều bị ép thành True
parser.add_argument('--use_cuda', help='use gpu', type=bool, default=True)                    # Bật/tắt GPU nếu CUDA khả dụng
parser.add_argument('--gpu_id', help='gpu id', type=int, default=0)                           # Chỉ số GPU sử dụng
parser.add_argument('--num_normalize_train', help='number of normalized train times', type=int, default=1)  # Số lần lặp thí nghiệm để tính mean ± std
parser.add_argument('--eval_lr', help='learning rate: eval global or eval single client', type=float, default=1e-2)  # LR cho đánh giá global/isolated (chưa dùng trong main)

# --- Cấu hình Federated Learning ---
parser.add_argument('--fl_method', help='federated learning method', type=str, default='fedgta')  # Tên thuật toán FL
parser.add_argument('--partition', help='graph partition method', type=str, default='Louvain')    # Cách chia đồ thị: Louvain hoặc Metis
parser.add_argument('--num_clients', help='number of clients', type=int, default=10)               # Số lượng client (số đồ thị con)
parser.add_argument('--num_rounds', help='number of fl rounds', type=int, default=100)            # Tổng số vòng giao tiếp FL
parser.add_argument('--client_sample_ratio', help='client sample ratio', type=float, default=1.0) # Tỉ lệ client tham gia mỗi vòng (1.0 = toàn bộ)
parser.add_argument('--eval', help='eval federated train', action='store_true', default=False)    # Cờ đánh giá (hiện chưa được gọi trong main.py)

# --- Cấu hình mô hình GNN cục bộ (SimGAMLP) ---
parser.add_argument('--gnn_model', help='gnn model', type=str, default="gamlp")               # Tên mô hình GNN cục bộ
parser.add_argument('--gnn_num_epochs', help='number of epochs', type=int, default=3)         # Số epoch train cục bộ mỗi vòng FL
parser.add_argument('--gnn_lr', help='learning rate of gnn model', type=float, default=1e-2)  # Learning rate cho Adam optimizer
parser.add_argument('--gnn_weight_decay', help='weight decay of gnn model', type=float, default=5e-4)  # Hệ số L2 regularization
parser.add_argument('--gnn_num_layers', help='number of gnn layers', type=int, default=3)     # Số tầng MLP (lưu ý: client/server đang hardcode=3)
parser.add_argument('--gnn_dropout', help='drop out of gnn model', type=float, default=0.5)   # Tỉ lệ dropout trong MLP

# --- Cấu hình đặc trưng FedGTA: Label Propagation & Graph Moments ---
parser.add_argument('--lp_prop', help='prop steps of label propagation', type=int, default=5) # Số bước lan truyền nhãn (NonParaLP)
parser.add_argument('--temperature', help='temperature of label propagation', type=int, default=20)  # Nhiệt độ làm mềm softmax trước khi tính entropy ngược
parser.add_argument('--moment_type', help='type of moments', type=str, default="origin")      # Loại moment: origin, mean, hybrid (gợi ý: cora=hybrid, citeseer=hybrid, pubmed=origin)
parser.add_argument('--num_moments', help='order of moments', type=int, default=13)           # Bậc moment tối đa (gợi ý: cora=6, citeseer=20, pubmed=13)
parser.add_argument('--gm_alpha', help='gm alpha', type=float, default=0.65)                  # Ngưỡng cosine similarity để chọn client tương đồng (gợi ý: cora=0.5, citeseer=0.60, pubmed=0.65)

# Phân tích tham số ngay khi import module này
args = parser.parse_args()


