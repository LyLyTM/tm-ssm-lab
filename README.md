# tm-ssm-lab

Mô phỏng Python thuần cơ chế **TM-SSM** trong bài *Diagonal State Space Models Are Rational Dictionaries: Closed-Form Orthogonalization Removes Kernel-Bank Collapse* ([arXiv:2612.21828](https://arxiv.org/abs/2612.21828), nộp 14/12/2026).

Một mode SSM chéo đã chuẩn hoá với cực `a` trong đĩa đơn vị có dãy hệ số `sqrt(1-|a|^2) * conj(a)^t` — một Szegő kernel. Repo dựng hệ Takenaka–Malmquist (TM) từ cùng các cực có thứ tự, rồi đo hạng hiệu dụng entropy của Gram, tính trực chuẩn ở chân trời hữu hạn, nhận dạng kernel dưới ngân sách gradient, ridge/nhiễu, cực cụm/lặp, thứ tự cực và giới hạn span.

## Kết quả chính (mô phỏng tổng hợp)

- **Sụp hạng là bão hoà theo bán kính, không phải cứ thêm mode là thêm chiều:** vòng cực bán kính 0,8 có hạng hiệu dụng 5,38 → 6,10 → 6,14 → 6,14 khi N = 8 → 16 → 32 → 64 (tỉ lệ 67,3% → 9,6%). Bán kính 0,99 thì gần như không sụp: 59,90/64. Muốn hạng hiệu dụng ~5 ở N=64 trong họ vòng đều này cần bán kính khoảng 0,76.
- **TM trực chuẩn thật, kể cả cực lặp:** 12 cực ngẫu nhiên ở T=256 có lệch ngoài đường chéo tối đa ~2e-16; một cực lặp 16 lần cho hạng hiệu dụng raw = 1, TM = 16. Nhưng trực chuẩn là phát biểu chân trời vô hạn: ở T=8, TM còn lệch ngoài đường chéo 0,281 và đường chéo nhỏ nhất 0,039.
- **Cùng span thì cùng nghiệm tối ưu:** với cực phân biệt, TM không thêm khả năng biểu diễn. Lợi ích là điều kiện hoá/tối ưu: N=64, bán kính 0,9, GD readout raw sau 10 bước còn NRMSE 0,102, sau 1.000 bước 0,0033; TM chạm sàn chung 0,0012 sau 1 bước. Nếu ngân sách là nghiệm chính xác, hai cơ sở hoà nhau.
- **Cùng λ ridge không phải cùng prior:** λ=0,1 trên mục tiêu sạch, raw đạt NRMSE 0,065 so với TM 0,096; dưới nhiễu σ=0,03, raw λ=0,1 đạt 0,189 trong khi TM tốt nhất trong lưới là 0,247. Trực chuẩn hoá gỡ cả regularisation ngầm của toạ độ raw — đúng cảnh báo regime-dependent của bài báo, và λ phải chỉnh lại sau khi đổi cơ sở.
- **Thứ tự cực chỉ đổi tiền tố:** xấp xỉ bằng 5 hàm TM đầu tiên: xếp bán kính giảm dần NRMSE 0,059, tăng dần 0,164, trộn 0,172; dùng đủ 14 hàm cả ba đều 0,00452.
- **TM không sửa lệch span:** ngân hàng bán kính 0,9 gặp mục tiêu bán kính 0,99 thì sàn sai số là 0,713 dù dùng cơ sở nào; cực vẫn phải bao phủ thang thời gian của mục tiêu.

Số liệu đầy đủ: [docs/benchmark-results.md](docs/benchmark-results.md).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 12 test
python3 benchmarks/bench_tm_ssm.py          # 10 bảng, ~38 giây
```

Không cần thư viện ngoài: số phức, Jacobi cho ma trận Hermitian và khử Gauss đều tự cài.

## Giới hạn

- Mục tiêu là kernel tổng hợp một cực; không huấn luyện SSM, không tái lập số liệu Mamba-1 hay benchmark của bài báo.
- GD ở đây tối ưu readout tuyến tính với cực cố định, bước `1/lambda_max`; huấn luyện đầu-cuối còn có động học của cực và preconditioner.
- Hạng hiệu dụng entropy phụ thuộc họ cực: vòng đều bán kính cố định là một họ cụ thể, không phải mọi khởi tạo SSM.

## English summary

Pure-Python simulation of TM-SSM-style Takenaka–Malmquist orthogonalization for diagonal SSM kernel banks (arXiv:2612.21828). Ring-initialized raw kernels saturate in entropy effective rank as modes are added at fixed radius, while the TM system is orthonormal (including repeated poles) and reaches the shared exact readout optimum in one gradient step. The same ridge lambda is a different prior in each coordinate system: raw coordinates keep useful implicit regularization under noise, so lambda must be retuned after orthogonalization. Pole ordering changes TM prefixes but not the full span, and orthogonalization cannot repair a span/time-scale mismatch.
