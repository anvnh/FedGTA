"""Điểm vào chính (entry point) để chạy huấn luyện FedGTA trên bài toán phân loại nút liên kết."""
import torch
import datetime

from config import args
from utils import seed_everything
from data.fgl_dataset import FGLDataset
from federated.trainer import NormalizeTrainer
from federated.fedgta.fedgta_server import FedGTAServer as FLServer
from federated.fedgta.fedgta_client import FedGTAClient as FLClient


if __name__ == "__main__":
    # Ẩn cảnh báo để log huấn luyện gọn gàng hơn
    import warnings
    warnings.filterwarnings('ignore')
    print(f"program start: {datetime.datetime.now()}")
    print(args,"\n")

    # Bước 1: Cố định toàn bộ seed ngẫu nhiên (Python, NumPy, PyTorch, cuDNN)
    seed_everything(args.seed)

    # Bước 2: Chọn thiết bị tính toán (GPU nếu bật use_cuda và có CUDA, ngược lại CPU)
    device = torch.device('cuda:{}'.format(args.gpu_id) if (args.use_cuda and torch.cuda.is_available()) else 'cpu')

    # Bước 3: Tải đồ thị gốc và các đồ thị con (subgraph) theo từng client (tỉ lệ train/val/test = 20/40/40)
    dataset = FGLDataset(
        root=args.root,
        name=args.name,
        num_clients=args.num_clients,
        partition=args.partition,
        train=0.2,
        val=0.4,
        test=0.4,
        device=device
    )

    # Bước 4: Khởi tạo Server trung tâm (tính cosine similarity & tổng hợp mô hình cá nhân hóa)
    server = FLServer(
        dataset=dataset,
        args=args,
        device=device
    )

    # Bước 5: Khởi tạo danh sách các Client cục bộ, mỗi client giữ một subgraph riêng
    clients = []
    for client_id in range(args.num_clients):
        client = FLClient(
            client_id=client_id,
            dataset=dataset,
            args=args,
            device=device
        )
        clients.append(client)

    # Bước 6: Tạo bộ điều phối vòng lặp huấn luyện liên kết và bắt đầu training
    trainer = NormalizeTrainer(
        server=server,
        clients=clients,
        args=args,
        device=device
    )
    trainer.normalize_train()

