# I31 · Phạm vi Git diff

Đối chiếu với `nhungdang-hub/DS201-FINAL` tại `main` SHA `98ea6e759dcbd30844b64b3a3135b1e2be2573d5`. Kết quả ghi từ index tạm để kiểm diff trên Linux. Overlay chứa 337 file. So với HEAD, có 314 file thêm, 7 file sửa, 16 file được mang theo giống HEAD. So với HEAD + I14 Revised, có 159 file thêm, 7 file sửa và 171 file cùng byte. Git không có đường dẫn xóa.

| Phạm vi | Thêm so với HEAD | Sửa so với HEAD | Nội dung |
| --- | ---: | ---: | --- |
| `configs/mt5/` | 25 | 0 | Config I14, config lịch sử 1024, training config 768 và seeds 43/44, hồ sơ inference I31 |
| `models/mt5/` | 4 | 6 | Luồng checkpoint/Kaggle từ I14, Beam 4, provenance cho hồ sơ cuối và evaluator chung nguyên bản |
| `scripts/mt5/` | 17 | 0 | Công cụ I14, kiểm lại I31, export I29, benchmark I30 và source tái lập lịch sử |
| `reports/mt5/` | 261 | 0 | Evidence I14 đến I30, 4 file I31 và chỉ mục |
| `tests/mt5/` | 3 | 0 | Test offline, suite I14-QA và 11 case I31 |
| `notebooks/` | 2 | 0 | Hai notebook TV2 từ I14 phục vụ Kaggle offline |
| Cài đặt Kaggle ở root | 2 | 0 | `requirements-mt5-kaggle.txt` và `constraints-mt5-kaggle.txt` từ I14 |
| `README.md` | 0 | 1 | Dòng TV2, kết quả Linux của mT5 và hướng dẫn TV2 |

Bảy file sửa so với HEAD + I14 là `README.md`, `configs/mt5/best.yaml`, `models/mt5/evaluate.py`, `models/mt5/inference.py`, `models/mt5/train.py`, `models/mt5/utils.py` và `scripts/mt5/provenance.py`. Trong đó, năm file vốn nằm trong ZIP I14. Bản cũ của best config được lưu nguyên byte tại `configs/mt5/experiments/best_i14.yaml`.

67 file tracked ngoài phạm vi overlay khớp HEAD theo byte. Các tài liệu TV1/TV3, tiền xử lý và đoạn README của các phần chung khớp bản HEAD. Chạy `git diff --cached --check` với index tạm sau khi stage riêng danh sách overlay. Tệp cấu hình, báo cáo và notebook trong overlay được kiểm đường dẫn, kiểu tệp và CRC. ZIP nằm ngoài Git. Bằng chứng đầy đủ về toàn văn, predictions JSONL và trọng số nằm ở các gói riêng.

Trong repo Windows đã stage I14, kiểm tra diff staged hiện tại trước khi cập nhật. Sau khi khối áp overlay trong [handoff](I31_HANDOFF.md) bảo toàn các tệp ngoài phạm vi, stage đúng danh sách từ ZIP và rà soát mục `git diff --cached --name-status`. HEAD xác minh ở trên là căn cứ cho README và phạm vi review.
