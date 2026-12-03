# LAB 19 · Dataset hóa đơn và tồn kho

Environment một bước cho model xử lý đơn hàng giả: nhận trạng thái ban đầu → gửi JSON → verifier trả PASS/FAIL và lý do → lọc thành dataset. Không có dữ liệu cá nhân hay API trả phí.

## Bài toán và verifier

Mỗi đơn có 1–3 mặt hàng, giá, số lượng mua, tồn kho, coupon và phí giao hàng; tiền là số nguyên **nghìn VND**. `total = max(0, sum(price * quantity) - coupon) + shipping`. Tồn kho mới bằng tồn kho đầu trừ số lượng mua; đơn luôn đủ hàng.

`InvoiceEnv.reset(seed)` tạo lại cùng task. Hành động duy nhất `step(output_json)` kết thúc lượt. Output có đúng `total` và mảng `stock` theo thứ tự mặt hàng. Verifier tự tính từ dữ liệu gốc, kiểm khóa/kiểu/số tiền/tồn kho; chấp nhận JSON trần hoặc đúng một khối mã JSON bao trọn câu trả lời, không có văn bản bên ngoài; không dùng model làm giám khảo. Đáp án tham chiếu chỉ dùng kiểm thử tính giải được, không đưa vào prompt hoặc dataset.

## Chạy theo từng bước

1. Mở [colab.ipynb](colab.ipynb) bằng Google Colab miễn phí, hoặc [phiên đã tải lên](https://colab.research.google.com/drive/1a18Xwusa1Zn-1CqMbSIOxhB-dkXBP74y). Tải `lab.py` và `test_lab.py` lên ngăn Tệp của Colab trước khi chạy; không cần mount Drive hay nhập key. CPU cũng chạy được.
2. Chạy ô cài Transformers, khôi phục code và kiểm thử environment/verifier.
3. Chạy thử 6 task × 2 lượt. Notebook kiểm tra có cả PASS lẫn FAIL trước khi chạy tiếp.
4. Chạy chính thức 24 task × 3 lượt, lọc PASS, loại trùng và kiểm chứng số liệu.
5. Ô cuối tải `lab19-results.zip`. Đặt ba file bên trong vào `data/` của repo; giữ output gốc kể cả FAIL.

Kiểm chứng bài nộp **offline, chỉ cần Python 3.11+**, không cần thư viện ML:

```powershell
python -B -m unittest -v test_lab
python -B lab.py audit
```

`python -B lab.py redteam` hiện chi tiết ca thử lừa. Muốn sinh lượt mới trong môi trường có PyTorch và Transformers: `python -B lab.py generate --tasks 24 --attempts 3 --output data-new`. Lệnh từ chối ghi đè trừ khi có `--overwrite`.

## Kết quả và file nộp

Đã chạy ngày **03/12/2026** trên Colab Tesla T4: **24 task × 3 lượt = 72 lượt**, không có lỗi suy luận.

| Tầng lọc | Số lượng |
|---|---:|
| PASS / FAIL | 12 / 60 |
| Tỷ lệ PASS trên toàn bộ lượt | 16,67% |
| PASS trùng bị loại / mẫu giữ lại | 5 / **7** |
| Task có PASS / có cả PASS và FAIL | 7 / 6 |
| Task không có PASS | 17 |

FAIL gồm 4 sai độ dài tồn kho, 46 sai tồn kho, 10 sai tổng tiền. Kiểm chứng offline trên máy đã **audit PASS**, đối chiếu đủ 72 output, dataset, báo cáo và hash code/dữ liệu. Cả **14/14 unit test** đều đạt.

| File | Vai trò |
|---|---|
| `lab.py`, `test_lab.py` | Environment, verifier, sinh/lọc dữ liệu, kiểm thử và audit |
| `colab.ipynb` | Chạy miễn phí và tải kết quả về |
| `data/runs.jsonl` | Mọi lượt chạy: input, prompt, output nguyên bản, token IDs, cấu hình/seed, lỗi và lý do PASS/FAIL |
| `data/dataset.jsonl` | Mẫu PASS đã loại trùng theo prompt + JSON đáp án chuẩn hóa; dạng `messages` cho SFT |
| `data/report.json` | Số liệu từng tầng/từng task, lý do loại, red team và SHA256 |

`audit` chấm lại mọi output, dựng lại dataset và đếm lại báo cáo; phát hiện sai lệch dữ liệu hoặc code. Lỗi suy luận tính là FAIL và đếm riêng; tỷ lệ PASS trên mọi lượt và trên lượt hoàn thành được báo riêng.

## Thử lừa và giới hạn

Hiệu chỉnh: model 0.5B đạt **0/30 rồi 0/12 PASS**; đã thu nhỏ số, thêm hai ví dụ cố định và chuyển 1.5B. Parser v1 loại cả đáp án đúng bọc code fence. Verifier v2 đọc đúng một khối JSON bao trọn output; chấm lại **toàn bộ 12 output cũ** được 3 PASS, 9 FAIL, giữ output, kết quả chấm cũ và nguồn code sinh qua lệnh `regrade`. [Notebook hiệu chỉnh](https://colab.research.google.com/drive/1fg0-8vxjvbflcyJ1_SLfkwn18xl6DSJh) lưu bằng chứng.

**14 kiểm thử đạt; 21/21 ca red team đạt (3 hợp lệ, 18 không hợp lệ).** Đã thử output rỗng/quá dài, trả hằng số, liệt kê nhiều đáp án, khóa JSON trùng, khóa thừa, boolean/float/NaN, tồn kho sai/âm, văn bản thừa ngoài khối JSON, câu lệnh dưới dạng text và kết quả của đơn khác. Verifier yếu tìm chuỗi đáp án bị lừa bởi đáp án sai kèm số đúng ở chú thích; bản hiện tại chặn được. Bằng chứng từng ca nằm trong báo cáo; không khẳng định chính xác 100% ngoài các ca đã thử.

Chưa phủ thuế, hoàn hàng, thiếu hàng, tiền lẻ, nhiều lượt tool hay độ đa dạng suy luận. Chỉ kiểm kết quả cuối; câu trả lời đúng số nhưng không đọc được thành một JSON hợp lệ vẫn bị loại. **7 mẫu chỉ minh họa quy trình; chưa train hay đo cải thiện model.** Seed suy luận có thể cho kết quả khác trên phần cứng/runtime khác, nên giữ output gốc để chấm lại.

Nguồn: [Qwen2.5-1.5B-Instruct, Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; PyTorch + Transformers trên Colab. Prompt tiếng Anh; temperature 0.7, top_p 0.9, top_k 40, tối đa 128 token. Cấu hình, hash trọng số và code lưu trong kết quả. Có dùng Codex hỗ trợ lập trình/kiểm thử; fixture không được trộn vào dataset model. [RUBRIC.md](RUBRIC.md) và [guide gốc](guide/index.html) là tiêu chí/định hướng của đề.
