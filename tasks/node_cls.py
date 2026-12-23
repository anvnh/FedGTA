"""Tác vụ phân loại nút (node classification) dành cho mô hình Scalable GNN (SGL)."""
import time

from torch.optim import Adam

from tasks.base_task import BaseTask
from tasks.utils import train, evaluate, accuracy
from collections import OrderedDict
import copy


class SGLNodeClassification(BaseTask):
    """Đóng gói quá trình tiền xử lý đặc trưng, huấn luyện Adam và đánh giá val/test cho một đồ thị (subgraph hoặc global)."""

    def __init__(self, args, dataset, model, device):
        super(SGLNodeClassification, self).__init__(args, dataset, model, device)
        self.optimizer = Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # Tiền xử lý lan truyền đặc trưng một lần duy nhất (A^k X) trước khi bắt đầu các vòng FL
        self.model.preprocess(self.dataset.adj, self.dataset.x)
        self.model = self.model.to(self.device)
        self.labels = self.labels.to(self.device)


    def execute(self, round_id, client_id):
        """Huấn luyện mô hình trong self.epochs epoch, in kết quả epoch cuối và trả về output cho FedGTA."""
        best_val = 0.
        best_test = 0.
        for epoch in range(self.epochs):
            t = time.time()
            # 1 bước forward + backward trên tập train_idx
            loss_train, acc_train, train_output = train(self.model, self.dataset.train_idx, self.labels, self.device,
                                                        self.optimizer, self.loss_fn)
            # Đánh giá trên toàn bộ nút, lấy acc_val/acc_test và logits (eval_output) dùng cho Label Propagation
            acc_val, acc_test, eval_output = evaluate(self.model, self.dataset.val_idx, self.dataset.test_idx,
                                            self.labels, self.device)
            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
        print('Round:{}, Client: {}'.format(round_id, client_id),
                ',Epoch: {:03d}'.format(epoch + 1),
                'loss_train: {:.4f}'.format(loss_train),
                'acc_train: {:.4f}'.format(acc_train),
                'acc_val: {:.4f}'.format(acc_val),
                'acc_test: {:.4f}'.format(acc_test),
                'time: {:.4f}s'.format(time.time() - t))
        # Kiểm tra lặp thừa trong code gốc (đã kiểm tra trong vòng lặp phía trên)
        if acc_val > best_val:
            best_val = acc_val
            best_test = acc_test
        return best_val, best_test, self.model, train_output, eval_output, loss_train

    def eval(self):
        """Đánh giá mô hình hiện tại trên tập validation và test (không cập nhật trọng số)."""
        acc_val, acc_test, eval_output = evaluate(self.model, self.dataset.val_idx, self.dataset.test_idx,
                                        self.labels, self.device)
        return acc_val, acc_test, eval_output

