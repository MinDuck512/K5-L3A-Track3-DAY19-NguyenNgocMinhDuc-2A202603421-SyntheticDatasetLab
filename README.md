# LAB 19 · Dataset hóa đơn và tồn kho

Environment một bước cho model tính hóa đơn, cập nhật tồn kho giả rồi dùng code chấm và lọc thành dataset SFT. Chạy miễn phí trên Colab, không cần API key.

## Task và verifier

`reset(seed)` tạo đơn 1–3 mặt hàng với giá, số lượng, tồn kho, coupon và phí giao hàng; tiền là số nguyên nghìn VND, đơn luôn đủ hàng. `step(output_json)` kết thúc lượt, trả reward 0/1 và lý do PASS/FAIL.

Output có đúng hai khóa: `total = max(0, sum(price * quantity) - coupon) + shipping` và `stock[i] = initial_stock[i] - quantity[i]`. Verifier tính lại từ trạng thái gốc, kiểm khóa, kiểu số nguyên, độ dài và từng giá trị; nhận JSON trần hoặc một khối mã JSON bao trọn output. Lời giải tham chiếu kiểm tính giải được trên 300 seed, không đưa đáp án vào prompt sinh dữ liệu.

## Kết quả thật · 03/12/2026

Qwen2.5-1.5B-Instruct trên Colab Tesla T4, **24 task × 3 lượt**, không có lỗi suy luận.

| Sinh và lọc | Số lượng |
|---|---:|
| Tổng lượt / PASS / FAIL | 72 / 12 / 60 |
| Tỷ lệ PASS trên mọi lượt | 16,67% |
| PASS trùng bị loại / mẫu giữ lại | 5 / **7** |
| Task có PASS / có cả PASS và FAIL | 7 / 6 |

17 task không có PASS. FAIL gồm 4 sai độ dài tồn kho, 46 sai tồn kho, 10 sai tiền. Loại trùng theo prompt + JSON đáp án chuẩn hóa.

- [lab.py](lab.py), [test_lab.py](test_lab.py): environment, verifier, sinh/lọc và kiểm thử.
- [data/runs.jsonl](data/runs.jsonl): đủ 72 output gốc, kể cả FAIL và lý do; prompt, seed, token IDs, cấu hình.
- [data/dataset.jsonl](data/dataset.jsonl): 7 mẫu PASS dạng `messages`; [data/report.json](data/report.json): số liệu từng task, red team và hash.

## Chạy lại và kiểm chứng

Offline, Python 3.11+, không cần thư viện ML:

```powershell
python -B -m unittest -v test_lab
python -B lab.py audit
python -B lab.py redteam
```

Đã đạt **14/14 kiểm thử, audit PASS, 21/21 ca red team** (3 hợp lệ, 18 không hợp lệ). Audit chấm lại mọi output, dựng lại dataset, đối chiếu số liệu và hash code/dữ liệu.

Sinh lại: mở [colab.ipynb](colab.ipynb), tải hai file Python vào ngăn Tệp và chạy từ trên xuống: kiểm thử → pilot 6 × 2 → chính 24 × 3 → tải ZIP. [Phiên đã chạy](https://colab.research.google.com/drive/1a18Xwusa1Zn-1CqMbSIOxhB-dkXBP74y).

## Thử lừa và giới hạn

Đã thử hằng số, rỗng/quá dài, nhiều đáp án, khóa trùng/thừa, boolean/float/NaN, tồn kho âm/sai, text ra lệnh và đáp án của đơn khác. Verifier yếu tìm chuỗi số bị lừa bởi đáp án sai kèm số đúng trong chú thích; bản hiện tại chặn được. Báo cáo lưu output và kết quả từng ca.

Hiệu chỉnh 0.5B đạt 0/30 rồi 0/12; đã thu nhỏ số, thêm hai ví dụ và chuyển 1.5B. Parser v1 loại cả đáp án đúng bọc code fence; v2 chấm lại toàn bộ 12 output cũ được 3 PASS, 9 FAIL, giữ nguồn sinh và kết quả cũ qua `regrade`. [Bằng chứng hiệu chỉnh](https://colab.research.google.com/drive/1fg0-8vxjvbflcyJ1_SLfkwn18xl6DSJh).

7 mẫu chỉ minh họa quy trình; chưa train hay đo cải thiện model. Chỉ kiểm kết quả cuối, chưa kiểm suy luận, thuế, hoàn hàng, thiếu hàng, tiền lẻ hay nhiều lượt tool. 21 ca thử không chứng minh verifier đúng tuyệt đối. Seed có thể cho output khác giữa các runtime; giữ dữ liệu gốc để chấm lại.

Nguồn: [Qwen2.5-1.5B-Instruct · Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; Transformers 4.57.1, PyTorch FP16. Prompt tiếng Anh, hai ví dụ cố định, temperature 0.7, top_p 0.9, top_k 40, tối đa 128 token; hash và runtime trong báo cáo. Có dùng Codex hỗ trợ code/kiểm thử. Tiêu chí: [RUBRIC.md](RUBRIC.md), [guide](guide/index.html).
