# Ghi chú chi tiết toàn bộ mã nguồn FedGTA

Tài liệu này giải thích kiến trúc, luồng thực thi, ý nghĩa từng file, từng hàm/đoạn code và các công thức chính trong repo **FedGTA** (*Topology-aware Averaging for Federated Graph Learning*).

> [!NOTE]
> Toàn bộ 21 file Python cốt lõi của FedGTA cũng đã được bổ sung docstring & comment tiếng Việt trực tiếp trong code (không thay đổi bất kỳ logic nào). Tài liệu này là bản tổng hợp tra cứu nhanh và giải thích sâu hơn.

---

## 1. Tổng quan & luồng chạy End-to-End

FedGTA là thuật toán **Federated Graph Learning (FGL)** theo hướng **cá nhân hóa (personalized aggregation)**: thay vì trộn tất cả client thành một mô hình toàn cục duy nhất (như FedAvg), mỗi client chỉ tổng hợp mô hình từ những client có **đặc trưng cấu trúc-nhãn (Graph Moments sau Label Propagation)** tương đồng với mình, có trọng số theo **độ tự tin nhãn (reversed entropy có trọng số bậc nút)**.

```mermaid
flowchart TD
    A["main.py: Đọc config.py & seed_everything"] --> B["FGLDataset: Tải Planetoid + chia subgraph (Louvain/Metis)"]
    B --> C["Khởi tạo FedGTAServer & K FedGTAClient"]
    C --> D["Client.init_model: Tiền xử lý [X, AX, A^2X, A^3X] 1 lần + tạo NonParaLP"]
    D --> E["Vòng FL (round_id = 0 .. num_rounds-1)"]
    E --> F["Chọn ngẫu nhiên sample_idx theo client_sample_ratio"]
    F --> G["Client: Train SimGAMLP cục bộ (gnn_num_epochs epoch)"]
    G --> H["Client: Softmax logits -> NonParaLP.propagate()"]
    H --> I["Client: compute_moment (lp_moment_v) & info_entropy_rev (agg_w)"]
    I --> J["Server: Tính cosine_similarity(lp_moment_v[i], lp_moment_v[j])"]
    J --> K["Server: Lọc client j có sim > gm_alpha, gộp mô hình theo trọng số agg_w"]
    K --> L["Client.update_local: Nạp state_dict cá nhân hóa"]
    L --> M["Đánh giá val/test acc trung bình có trọng số theo số nút"]
    M --> E
```

---

## 2. Cấu trúc thư mục repo

| Đường dẫn | Vai trò |
| --- | --- |
| [main.py](file:///home/anvnhi/Projects/FedGTA/main.py) | Entry point: khởi tạo seed, device, dataset, server, clients, trainer và chạy training. |
| [config.py](file:///home/anvnhi/Projects/FedGTA/config.py) | Định nghĩa toàn bộ hyperparameter bằng `argparse`. |
| [utils.py](file:///home/anvnhi/Projects/FedGTA/utils.py) | Tiện ích dùng chung: sparse conversion, chuẩn hóa ma trận kề, wrapper gọi `.so` trong `models/csrc/`, `seed_everything`. |
| [data/fgl_dataset.py](file:///home/anvnhi/Projects/FedGTA/data/fgl_dataset.py) | Lớp `FGLDataset` (kế thừa PyG `Dataset`) tải đồ thị gốc Planetoid và đọc/tạo subgraph từng client. |
| [data/utils.py](file:///home/anvnhi/Projects/FedGTA/data/utils.py) | Phân hoạch đồ thị bằng Louvain/Metis, cắt cụm cân bằng, tách train/val/test và tạo PyG `Data` + CSR `adj`. |
| [federated/base.py](file:///home/anvnhi/Projects/FedGTA/federated/base.py) | Lớp trừu tượng `Role`, `Server`, `Client`. |
| [federated/trainer.py](file:///home/anvnhi/Projects/FedGTA/federated/trainer.py) | `NormalizeTrainer`: vòng lặp FL chuẩn, plus 2 baseline `evaluate_data_isolate` và `evaluate_global`. |
| [federated/fedgta/fedgta_client.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_client.py) | `FedGTAClient` + hàm `info_entropy_rev`. |
| [federated/fedgta/fedgta_server.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_server.py) | `FedGTAServer`: lọc client theo cosine similarity và tổng hợp mô hình có trọng số. |
| [tasks/base_task.py](file:///home/anvnhi/Projects/FedGTA/tasks/base_task.py) | Lớp cơ sở `BaseTask` lưu siêu tham số optimizer và `CrossEntropyLoss`. |
| [tasks/node_cls.py](file:///home/anvnhi/Projects/FedGTA/tasks/node_cls.py) | `SGLNodeClassification`: tiền xử lý đặc trưng 1 lần, train bằng Adam, eval val/test. |
| [tasks/utils.py](file:///home/anvnhi/Projects/FedGTA/tasks/utils.py) | Các hàm `train`, `evaluate`, `accuracy`, `view_grad`. |
| [gnn_model/gm.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/gm.py) | Tính Graph Moments (`origin`, `mean`, `hybrid`) và hàm lan truyền có `decay`. |
| [gnn_model/label_propagation.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/label_propagation.py) | `NonParaLP`: lan truyền nhãn phi tham số kết hợp nhãn thật (`train`) và nhãn mềm (`val`/`test`). |
| [gnn_model/scalable/base_model.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/base_model.py) | `SimBaseSGModel`: khung Scalable (decoupled) GNN 3 giai đoạn pre/base/post. |
| [gnn_model/scalable/sim_gamlp.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/sim_gamlp.py) | `SimGAMLP`: lắp ghép `SymSimLaplacianGraphOp` + `SimLearnableWeightedMessageOp("jk")` + `SimMultiLayerPerceptron`. |
| [gnn_model/scalable/simple_models.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/simple_models.py) | `SimMultiLayerPerceptron`: mạng MLP phân loại đầu ra. |
| [operators/base_operator.py](file:///home/anvnhi/Projects/FedGTA/operators/base_operator.py) | `SimGraphOp`, `SimMessageOp` và `ada_platform_one_step_propagation`. |
| [operators/utils.py](file:///home/anvnhi/Projects/FedGTA/operators/utils.py) | Wrapper gọi `.so` trong `operators/csrc/`, `adj_to_symmetric_norm`, `one_dim_weighted_add`, `two_dim_weighted_add`, `squeeze_first_dimension`. |
| [operators/graph_operator/symmetrical_simgraph_laplacian_operator.py](file:///home/anvnhi/Projects/FedGTA/operators/graph_operator/symmetrical_simgraph_laplacian_operator.py) | `SymSimLaplacianGraphOp`: chuẩn hóa ma trận kề Laplacian đối xứng. |
| [operators/message_operator/sim_message_operator/sim_learnable_weighted_messahe_op.py](file:///home/anvnhi/Projects/FedGTA/operators/message_operator/sim_message_operator/sim_learnable_weighted_messahe_op.py) | `SimLearnableWeightedMessageOp`: 5 chế độ attention gộp đặc trưng nhiều hop (`simple`, `simple_allow_neg`, `gate`, `ori_ref`, `jk`). |
| `operators/csrc/` & `models/csrc/` | Mã C/CUDA và thư viện `.so` nhân ma trận thưa CSR × dense (CPU OpenMP / AVX & GPU cuSPARSE). |
| `louvain/` | Thư viện ngoài `python-louvain` v0.15 dùng cho phát hiện cộng đồng khi chia đồ thị. |

---

## 3. Công thức toán học cốt lõi

1. **Chuẩn hóa ma trận kề tổng quát** ([utils.py](file:///home/anvnhi/Projects/FedGTA/utils.py#L41-L60), [operators/utils.py](file:///home/anvnhi/Projects/FedGTA/operators/utils.py#L74-L85)):
   $$\tilde{A} = A + I, \qquad \hat{A} = D^{-r} \tilde{A}^T D^{r-1}$$
   Với đồ thị vô hướng và $r = 0.5$: $\hat{A} = D^{-1/2}(A+I)D^{-1/2}$.

2. **Label Propagation có residual** ([gnn_model/label_propagation.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/label_propagation.py#L51-L75)):
   - Khởi tạo $Z_0$: one-hot nhãn thật trên `train_idx`, xác suất mềm `softmax(eval_output)` trên `val_idx | test_idx`.
   - Lặp `lp_prop` bước:
     $$Z^{(t+1)} = \alpha \hat{A} Z^{(t)} + (1-\alpha) Z_0, \qquad Z^{(t+1)}_{\text{train}} \leftarrow Z^{(t+1)}_{\text{train}} + Z_{0,\text{train}}$$
   - Xuất 2 phân bố (đặt lại chính xác one-hot cho `train_idx`):
     - `output_raw = softmax(Z)` → dùng để tính Graph Moments.
     - `output_dis = softmax(Z / T)` (với $T =$ `temperature`) → dùng để tính trọng số entropy ngược.

3. **Graph Moments** ([gnn_model/gm.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/gm.py#L91-L162)):
   - Raw (`origin`) moment bậc $p$: $M_p(X) = \mathbb{E}[X^p]$
   - Central (`mean`) moment bậc $p$: $\tilde{M}_p(X) = \mathbb{E}[(X - \mathbb{E}[X])^p]$
   - `hybrid`: ghép dọc `[origin; mean]` từ bậc $1$ đến `num_moments`.
   - Trong `FedGTAClient`, `dim="v"` (`dim=0`) tính moment qua các nút cho từng lớp → shape `[num_moments, C]` (hoặc `[2*num_moments, C]` với `hybrid`), rồi `.view(-1)` thành vector chữ ký cấu trúc-nhãn gửi lên server.

4. **Entropy ngược có trọng số bậc nút (`info_entropy_rev`)** ([federated/fedgta/fedgta_client.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_client.py#L14-L23)):
   $$w_i = \sum_{v \in V_i} d_v \cdot C e^{-1} + \sum_{v \in V_i} d_v \sum_{c=1}^{C} p_{v,c} \log(p_{v,c} + \epsilon)$$
   - Dự đoán càng sắc nét (entropy càng thấp) và nút càng có bậc lớn → trọng số tổng hợp $w_i$ càng lớn.

5. **Tổng hợp cá nhân hóa trên Server** ([federated/fedgta/fedgta_server.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_server.py#L24-L57)):
   - Với mỗi client $i$: chọn tập láng giềng mô hình $S_i = \{j : \cos(\mathbf{m}_i, \mathbf{m}_j) > \alpha_{\text{gm}}\}$.
   - Trọng số mới cho client $i$:
     $$\theta_i^{\text{new}} = \sum_{j \in S_i} \frac{w_j}{\sum_{k \in S_i} w_k} \theta_j$$

---

## 4. Giải thích chi tiết từng file FedGTA

### 4.1 Cấu hình & Entry point

#### [config.py](file:///home/anvnhi/Projects/FedGTA/config.py)
- Tạo `parser = argparse.ArgumentParser()` và **chạy `args = parser.parse_args()` ngay khi import module**.
- Các nhóm tham số chính:
  - Dữ liệu & runtime: `--seed` (2023), `--root` (`./data`), `--name` (`PubMed` / `Cora` / `CiteSeer`), `--use_cuda`, `--gpu_id`, `--num_normalize_train` (số lần lặp thí nghiệm).
  - FL: `--fl_method`, `--partition` (`Louvain` / `Metis`), `--num_clients` (10), `--num_rounds` (100), `--client_sample_ratio` (1.0).
  - GNN cục bộ: `--gnn_model` (`gamlp`), `--gnn_num_epochs` (3), `--gnn_lr` (0.01), `--gnn_weight_decay` (5e-4), `--gnn_num_layers` (3), `--gnn_dropout` (0.5).
  - FedGTA: `--lp_prop` (5), `--temperature` (20), `--moment_type`, `--num_moments`, `--gm_alpha`.
- Gợi ý siêu tham số ghi sẵn trong comment code gốc:
  - `Cora`: `moment_type=hybrid`, `num_moments=6`, `gm_alpha=0.5`
  - `CiteSeer`: `moment_type=hybrid`, `num_moments=20`, `gm_alpha=0.60`
  - `PubMed`: `moment_type=origin`, `num_moments=13`, `gm_alpha=0.65`

#### [main.py](file:///home/anvnhi/Projects/FedGTA/main.py)
- 6 bước tuyến tính:
  1. `warnings.filterwarnings('ignore')` và in cấu hình.
  2. `seed_everything(args.seed)` cố định seed.
  3. Chọn `device` (`cuda:{gpu_id}` hoặc `cpu`).
  4. Tạo `FGLDataset(..., train=0.2, val=0.4, test=0.4, device=device)`.
  5. Tạo 1 `FedGTAServer` và danh sách `num_clients` `FedGTAClient`.
  6. Tạo `NormalizeTrainer` và gọi `trainer.normalize_train()`.

#### [utils.py](file:///home/anvnhi/Projects/FedGTA/utils.py)
- `view_grad`: dùng `torchviz.make_dot` vẽ đồ thị gradient.
- `sparseTensor_to_coomatrix`: chuyển `edge_index` `[2, E]` sang `scipy.sparse.coo_matrix`.
- `sparse_mx_to_torch_sparse_tensor`: chuyển ma trận thưa SciPy sang `torch.sparse.FloatTensor`.
- `homo_adj_to_symmetric_norm`: chuẩn hóa $D^{-r}(A+I)^T D^{r-1}$.
- `csr_sparse_dense_matmul`: gọi hàm `FloatCSRMulDenseOMP` từ `./models/csrc/libmatmul.so` qua `ctypes` để nhân CSR × dense trên CPU đa luồng OpenMP.
- `cuda_csr_sparse_dense_matmul`: gọi hàm `FloatCSRMulDense` từ `./models/csrc/libcudamatmul.so` (cuSPARSE GPU).
- `seed_everything`: cố định `random`, `numpy`, `torch`, `cuda` và đặt cuDNN về chế độ tất định (`deterministic=True`, `benchmark=False`, `enabled=False`).

---

### 4.2 Tầng dữ liệu (`data/`)

#### [data/fgl_dataset.py](file:///home/anvnhi/Projects/FedGTA/data/fgl_dataset.py)
- Kế thừa `torch_geometric.data.Dataset`:
  - `processed_dir`: `./data/{name}/Client{num_clients}/{partition}`.
  - `processed_file_names`: `['data0.pt', ..., f'data{num_clients-1}.pt']`.
  - `raw_file_names` trả `[]` và `download()` rỗng vì dữ liệu giải nén từ `data/*.zip`.
  - `process()`: chạy tự động nếu thiếu `data{i}.pt` — gọi `load_global_graph()` -> `data_partition()` -> `torch.save()`.
  - `load_global_graph()`: tải `Planetoid(root, name)` và dựng ma trận kề CSR `global_data.adj`.
  - `load_data()`: nạp toàn bộ `subgraphs[i]` và cộng dồn `global_train_idx`, `global_val_idx`, `global_test_idx` về đồ thị gốc.
  - `__init__`: chuyển `self.subgraphs[i].y` lên `device`.

#### [data/utils.py](file:///home/anvnhi/Projects/FedGTA/data/utils.py)
- `idx_to_mask(index, size)`: tạo boolean tensor mask dài `size`.
- `louvain_partition(graph, num_clients)`:
  1. Gọi `community_louvain.best_partition(graph)` phát hiện cộng đồng.
  2. Nhóm nút theo cộng đồng.
  3. Cắt đôi/chia nhỏ mọi cộng đồng lớn hơn `num_nodes // num_clients`.
  4. Sắp xếp các cụm theo kích thước giảm dần.
  5. Gán tham lam từng cụm vào các client còn chỗ (`owner_nodes_len + 1`).
- `data_partition(...)`: chuyển PyG graph sang NetworkX vô hướng, chọn `Louvain` hoặc `Metis` (`metispy`), sau đó gọi `construct_subgraph_dict_from_node_dict`.
- `construct_subgraph_dict_from_node_dict(...)`:
  - Shuffle chỉ số cục bộ và chia 20% train / 40% val / 40% test.
  - Tạo cả mask cục bộ (`train_idx`, `val_idx`, `test_idx`) lẫn mask ánh xạ về đồ thị gốc (`global_*_idx`).
  - **Chỉ giữ cạnh nội bộ trong subgraph** (loại bỏ các cạnh nối giữa 2 client khác nhau) và nhân đôi thành 2 chiều vô hướng.
  - Dựng PyG `Data` kèm `subgraph.adj` ở định dạng SciPy CSR.

---

### 4.3 Tầng Federated Learning (`federated/`)

#### [federated/base.py](file:///home/anvnhi/Projects/FedGTA/federated/base.py)
- `Role`: lưu cấu hình chung (`model_name`, `input_dim`, `output_dim`, `hidden_dim=64`, `gnn_lr`, `gnn_weight_decay`, `gnn_num_epochs`, `gnn_dropout`, `device`) và hàm `set_state_dict_deep_copy`.
- `Server(Role)`: giữ `dataset`, `global_data`, `num_nodes` và gọi `init_model()`.
- `Client(Role)`: giữ `client_id`, `local_subgraph`, `num_nodes`.

#### [federated/trainer.py](file:///home/anvnhi/Projects/FedGTA/federated/trainer.py)
- `NormalizeTrainer.__init__`: copy toàn bộ thuộc tính của `args` vào `self`.
- `normalize_train()`:
  - Lặp `num_normalize_train` lần: reset server & client, chạy `num_rounds` vòng FL.
  - Mỗi vòng: chọn ngẫu nhiên `int(num_clients * client_sample_ratio)` client → gọi `client_execute` → gom các dict kết quả thành dict các list → gọi `server_execute` → gọi `update_local` cho từng client tham gia.
  - Đánh giá **toàn bộ** client sau mỗi vòng, tính trung bình có trọng số `num_nodes / server.num_nodes`, lưu lại `avg_test_acc` tại vòng có `avg_val_acc` cao nhất.
  - Cuối cùng in `Mean ± Std` (với `ddof=1`).
- `evaluate_data_isolate()` & `evaluate_global()`: hai baseline tham chiếu (train cô lập từng client & train tập trung trên toàn đồ thị), hiện không được gọi từ `main.py`.

#### [federated/fedgta/fedgta_client.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_client.py)
- `info_entropy_rev(vec, num_neig, eps=1e-8)`: tính trọng số tin cậy của client dựa trên entropy ngược có trọng số bậc nút.
- `FedGTAClient.init_model(param=None)`:
  - Tạo `SimGAMLP(prop_steps=3, r=0.5, ..., num_layers=3, dropout=...)`.
  - Deep-copy trọng số khởi điểm từ server (nếu có).
  - Tạo `SGLNodeClassification` (tự tiền xử lý đặc trưng 1 lần).
  - Tạo `NonParaLP` và tính bậc từng nút `self.num_neig`.
- `FedGTAClient.client_execute(round_id)`:
  1. Train cục bộ qua `self.task.execute`.
  2. Lấy `eval_output` epoch cuối, detach & áp `F.softmax(..., dim=1)`.
  3. Chạy `self.LP.preprocess(soft_label)` và `self.LP.propagate()` → `(lp_labels, lp_labels_dis)`.
  4. Tính `compute_moment(lp_labels, num_moments, dim="v", moment_type)` và duỗi 1D thành `lp_moment_v`.
  5. Tính `agg_w = info_entropy_rev(lp_labels_dis, self.num_neig)`.
  6. Trả dict `{"local_models", "lp_moment_v", "agg_w"}`.
- `FedGTAClient.update_local`: nạp `aggregated_model` bằng deep copy.

#### [federated/fedgta/fedgta_server.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_server.py)
- `init_model()`: tạo mô hình `SimGAMLP` mẫu trên server để phát trọng số ban đầu.
- `server_execute(server_input)`:
  1. Tính ma trận tương đồng cosine giữa từng cặp `(lp_moment_v[i], lp_moment_v[j])`.
  2. Với mỗi client `i`, chọn `agg_client_list[i]` gồm các client có `sim > args.gm_alpha`.
  3. Trung bình có trọng số các `state_dict` trong `agg_client_list[i]` theo tỉ lệ `agg_w[j] / sum(agg_w)`.
  4. Trả về danh sách `server_output` chứa mô hình cá nhân hóa riêng cho từng client.

---

### 4.4 Tầng Task (`tasks/`)

#### [tasks/base_task.py](file:///home/anvnhi/Projects/FedGTA/tasks/base_task.py)
- Khởi tạo `labels`, `lr`, `weight_decay`, `epochs`, `loss_fn = nn.CrossEntropyLoss()`.

#### [tasks/node_cls.py](file:///home/anvnhi/Projects/FedGTA/tasks/node_cls.py)
- `SGLNodeClassification.__init__`: tạo `Adam`, gọi `model.preprocess(dataset.adj, dataset.x)` một lần, chuyển model & labels lên `device`.
- `execute(round_id, client_id)`: chạy `self.epochs` epoch (`train` -> `evaluate`), theo dõi `best_val`/`best_test`, in log epoch cuối và trả `(best_val, best_test, model, train_output, eval_output, loss_train)`.
- `eval()`: chạy `evaluate()` không cập nhật trọng số.

#### [tasks/utils.py](file:///home/anvnhi/Projects/FedGTA/tasks/utils.py)
- `train`: `model.train()`, forward trên `train_idx`, tính `CrossEntropyLoss`, `accuracy`, `zero_grad` -> `backward` -> `step`.
- `evaluate`: `model.eval()`, forward trên `range(len(val_idx))` (toàn bộ nút vì `val_idx` là boolean mask dài `N`), tính `acc_val`, `acc_test` và trả kèm toàn bộ logits `output`.
- `accuracy`: `argmax` so khớp nhãn thật.
- `view_grad`: hàm vẽ đồ thị gradient bằng `torchviz`.

---

### 4.5 Tầng Mô hình (`gnn_model/`)

#### [gnn_model/gm.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/gm.py)
- `adj_to_symmetric_norm(adj, r, decay=0.8)`: chuẩn hóa ma trận kề có `decay * adj` và giữ đường chéo self-loop tối thiểu 1 (`maximum(..., eye)`).
- `propagate`: lan truyền `prop_steps` bước (dùng C/OpenMP trên Linux), trả `[A^1 X, ..., A^K X]` (bỏ hop 0).
- `decay_adj_to_symmetric_norm`, `decay_propagate`: phiên bản tách riêng có `decay`, trả kết quả bước cuối.
- `origin_moment(x, moment, dim)`: $\mathbb{E}[x^{\text{moment}}]$.
- `mean_moment(x, moment, dim)`: $\mathbb{E}[(x - \bar{x})^{\text{moment}}]$.
- `GM_process_h`, `GM_process_v`: hàm tiện ích tính moments qua nhiều hop (không dùng trực tiếp trong luồng chính).
- `compute_moment(x, num_moments, dim, moment_type)`: hàm chính được `FedGTAClient` gọi với `dim="v"`.

#### [gnn_model/label_propagation.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/label_propagation.py)
- `NonParaLP.__init__`: tạo mask `label_idx` (nút train) và `unlabel_idx` (nút val | test), one-hot `self.label` và `self.adj` chuẩn hóa đối xứng.
- `preprocess(soft_label)`: điền xác suất mềm từ GNN cục bộ vào các nút `unlabel_idx`.
- `init_lp_propagate(feature, init_label, alpha)`: vòng lặp `prop_steps` bước lan truyền residual có cộng thêm nhãn gốc ở nút train.
- `propagate()`: trả về `(output_raw, output_dis)` sau softmax và khôi phục nhãn one-hot gốc cho `label_idx`.

#### [gnn_model/scalable/base_model.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/base_model.py)
- `SimBaseSGModel`:
  - `preprocess`: chạy `pre_graph_op.propagate(adj, feature)` **một lần duy nhất** và lưu `processed_feat_list`. Nếu `pre_msg_op` có tham số học được (`learnable_weighted`, `proj_concat`, `iterate_learnable_weighted`) thì đặt `pre_msg_learnable = True` để gộp lại ở mỗi lần `forward`.
  - `postprocess`: tùy chọn lan truyền dự đoán đầu ra (không dùng trong SimGAMLP).
  - `forward`: cắt từng tensor trong `processed_feat_list` theo `idx`, đẩy lên `device`, gọi `pre_msg_op.aggregate(...)`, sau đó đưa qua `base_model` (MLP).

#### [gnn_model/scalable/sim_gamlp.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/sim_gamlp.py)
- Lắp ghép mô hình `SimGAMLP` gồm:
  1. `pre_graph_op = SymSimLaplacianGraphOp(prop_steps, r=r)`
  2. `pre_msg_op = SimLearnableWeightedMessageOp(0, prop_steps + 1, "jk", prop_steps, feat_dim)`
  3. `base_model = SimMultiLayerPerceptron(feat_dim, hidden_dim, num_layers, output_dim, dropout)`

#### [gnn_model/scalable/simple_models.py](file:///home/anvnhi/Projects/FedGTA/gnn_model/scalable/simple_models.py)
- `SimMultiLayerPerceptron`: MLP tối thiểu 2 tầng gồm chuỗi `Linear -> (BatchNorm1d nếu bn=True) -> PReLU -> Dropout`, tầng cuối xuất logits `[N, output_dim]`, khởi tạo trọng số Xavier uniform (gain theo ReLU). Có nhánh phụ cho tác vụ cạnh khi `query_edges != None`.

---

### 4.6 Tầng Toán tử (`operators/`)

#### [operators/base_operator.py](file:///home/anvnhi/Projects/FedGTA/operators/base_operator.py)
- `SimGraphOp`: khung lan truyền qua `prop_steps` bước, trả danh sách `[X, A_norm X, ..., A_norm^K X]`.
- `SimMessageOp`: khung gộp danh sách các hop (`aggregate()` kiểm tra kiểu rồi gọi `combine()`).
- `ada_platform_one_step_propagation`: trên Linux gọi `csr_sparse_dense_matmul` (C/OpenMP), hệ điều hành khác fallback về `adj.dot(x)`.

#### [operators/utils.py](file:///home/anvnhi/Projects/FedGTA/operators/utils.py)
- `csr_sparse_dense_matmul` & `cuda_csr_sparse_dense_matmul`: gọi `./csrc/libmatmul.so` và `./csrc/libcudamatmul.so`.
- `adj_to_symmetric_norm`: chuẩn hóa $D^{-r}(A+I)^T D^{r-1}$.
- `one_dim_weighted_add`: cộng có trọng số dùng 1 vector 1D `[K]` chung cho mọi nút.
- `two_dim_weighted_add`: cộng có trọng số riêng cho từng nút dùng `torch.bmm` với ma trận `[N, K]`.
- `squeeze_first_dimension`: bỏ chiều batch dư nếu tensor có 3 chiều.

#### [operators/graph_operator/symmetrical_simgraph_laplacian_operator.py](file:///home/anvnhi/Projects/FedGTA/operators/graph_operator/symmetrical_simgraph_laplacian_operator.py)
- `SymSimLaplacianGraphOp`: chuẩn hóa ma trận kề ở dạng COO rồi trả về CSR để tối ưu phép nhân thưa.

#### [operators/message_operator/sim_message_operator/sim_learnable_weighted_messahe_op.py](file:///home/anvnhi/Projects/FedGTA/operators/message_operator/sim_message_operator/sim_learnable_weighted_messahe_op.py)
- `SimLearnableWeightedMessageOp`: hỗ trợ 5 chế độ kết hợp các hop `[start, end)`:
  - `simple`: vector trọng số 1D học được, qua `softmax(sigmoid(w))`.
  - `simple_allow_neg`: vector trọng số 1D trực tiếp (cho phép giá trị âm).
  - `gate`: `Linear(d, 1)` tính điểm cho từng hop độc lập.
  - `ori_ref`: `Linear(2d, 1)` ghép hop 0 với từng hop $k$.
  - **`jk` (được SimGAMLP dùng)**: ghép toàn bộ chuỗi `[H^(0), ..., H^(K)]` với từng hop $H^{(k)}$, đưa qua `Linear((K+2)d, 1)` rồi `softmax(sigmoid(...))` để tạo trọng số attention riêng cho từng nút và từng hop.

---

## 5. Tóm tắt tổng quan `operators/csrc/` (`models/csrc/`) và `louvain/`

### 5.1 Nhân ma trận thưa C/CUDA (`operators/csrc/` & `models/csrc/`)
- Mục đích: tăng tốc phép nhân ma trận kề thưa CSR ($N \times N$) với ma trận đặc trưng dày ($N \times d$) khi lan truyền đồ thị (`SimGraphOp`, `NonParaLP`, `gm.py`).
- [operators/csrc/matmul.c](file:///home/anvnhi/Projects/FedGTA/operators/csrc/matmul.c) & [matmul.h](file:///home/anvnhi/Projects/FedGTA/operators/csrc/matmul.h): cài đặt 12 biến thể (6 cho `float`, 6 cho `double`) gồm `RAW`, `OMP` (OpenMP đa luồng), `AVX128`, `AVX256`, `AVX128OMP`, `AVX256OMP`. Python hiện chỉ gọi `FloatCSRMulDenseOMP`.
- [operators/csrc/cudamatmul.c](file:///home/anvnhi/Projects/FedGTA/operators/csrc/cudamatmul.c) & [cudamatmul.h](file:///home/anvnhi/Projects/FedGTA/operators/csrc/cudamatmul.h): hàm `FloatCSRMulDense` dùng `cudaHostAllocMapped`, 3 CUDA streams và `cusparseSpMM` (`CUSPARSE_SPMM_CSR_ALG2`). Hiện chưa được luồng chính gọi mặc định.
- `models/csrc/` chứa bản biên dịch sẵn (`libmatmul.so`, `libcudamatmul.so`) được [utils.py](file:///home/anvnhi/Projects/FedGTA/utils.py) load; `operators/csrc/` chứa bản `.so` tương ứng được [operators/utils.py](file:///home/anvnhi/Projects/FedGTA/operators/utils.py) load.

### 5.2 Thư viện cộng đồng đồ thị (`louvain/`)
- Bản vendored của `python-louvain` v0.15 (Thomas Aynaud, BSD license).
- Repo chỉ gọi duy nhất hàm `community_louvain.best_partition(graph)` từ [data/utils.py](file:///home/anvnhi/Projects/FedGTA/data/utils.py#L24).
- Các module chính trong `louvain/community/`:
  - `community_status.py`: lớp `Status` lưu cấu trúc dữ liệu trạng thái phân cụm (bậc nút, trọng số nội bộ cụm, `node2com`).
  - `community_louvain.py`: thuật toán Louvain tối ưu hóa modularity (`best_partition`, `generate_dendrogram`, `partition_at_level`, `induced_graph`, `modularity` cùng các hàm nội bộ `__one_level`, `__neighcom`, `__remove`, `__insert`, `__modularity`).
- Các thư mục/file còn lại trong `louvain/` (`docs/`, `test_community.py`, `setup.py`, `.devcontainer/`, `.travis.yml`, `.vscode/`) là tài liệu/test/cấu hình đóng gói gốc của thư viện.

---

## 6. Các lưu ý & quirk nhỏ trong code gốc

Khi đọc hoặc mở rộng code này, cần chú ý các điểm sau (tất cả đều giữ nguyên để không làm lệch hành vi gốc):

1. **`--use_cuda` dùng `type=bool` trong [config.py](file:///home/anvnhi/Projects/FedGTA/config.py#L13)**: truyền `--use_cuda False` trên CLI vẫn được parse thành `True` vì `bool("False") == True`.
2. **Hardcode tham số `SimGAMLP`**: cả [fedgta_client.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_client.py#L36-L37) và [fedgta_server.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_server.py#L18-L19) đều cố định `prop_steps=3, r=0.5, num_layers=3` thay vì đọc `--gnn_num_layers`.
3. **Trùng lặp hàm & thư viện `.so`**: `csr_sparse_dense_matmul`, `cuda_csr_sparse_dense_matmul` và chuẩn hóa kề tồn tại song song ở cả `utils.py` (`models/csrc/*.so`) và `operators/utils.py` (`operators/csrc/*.so`).
4. **Typo `restypes` thay vì `restype` trong `ctypes`**: xuất hiện ở [utils.py](file:///home/anvnhi/Projects/FedGTA/utils.py#L80) và [operators/utils.py](file:///home/anvnhi/Projects/FedGTA/operators/utils.py#L35). Không gây lỗi do hàm C trả `void` hoặc `int` (mặc định `c_int`).
5. **Typo nhỏ / code thừa không ảnh hưởng luồng chính**:
   - `self.lp_moment_v = None` lặp 2 dòng ở [fedgta_server.py](file:///home/anvnhi/Projects/FedGTA/federated/fedgta/fedgta_server.py#L21-L22).
   - `clients[i].task.epoch` (đúng là `.epochs`) trong baseline `evaluate_data_isolate` ở [trainer.py](file:///home/anvnhi/Projects/FedGTA/federated/trainer.py#L117).
   - `np.std(..., ddof=1)` in ra `nan` khi `num_normalize_train == 1`.
   - `NonParaLP.eval()` tham chiếu `self.output_2` chưa được định nghĩa.
   - Kiểm tra `if acc_val > best_val:` lặp lại sau vòng lặp ở [tasks/node_cls.py](file:///home/anvnhi/Projects/FedGTA/tasks/node_cls.py#L46-L49).
   - Tên file `sim_learnable_weighted_messahe_op.py` viết sai chính tả (`messahe` thay vì `message`) nhưng đã được import đúng theo tên đó.
   - `SimMessageOp.aggr_type` vừa là attribute vừa là tên method (attribute instance ưu tiên nên không lỗi).
6. **Gọi `update_local` theo chỉ số**: trong [trainer.py](file:///home/anvnhi/Projects/FedGTA/federated/trainer.py#L69-L70), `server_output[client_id]` giả định `sample_idx` khớp vị trí `0..len(sample_idx)-1` — đúng với mặc định `client_sample_ratio=1.0`, nhưng sẽ lệch chỉ số (hoặc `IndexError`) nếu giảm `client_sample_ratio < 1.0`.
7. **Tương thích NumPy**: `sparseTensor_to_coomatrix` dùng `dtype=np.int` (đã deprecated ở NumPy >= 1.20 / bị bỏ ở NumPy >= 1.24; repo đang pin `numpy==1.20.3`).
