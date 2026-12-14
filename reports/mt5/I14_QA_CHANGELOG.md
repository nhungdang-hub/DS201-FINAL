# I14-QA · Changelog

Base kiểm định `484fa2ff1ebf79353e1e4adef37f1bc60581e2ef`. Bản này được đóng gói để RCC review trước khi commit.

| Finding | Thay đổi so với I14 ban đầu |
|---|---|
| QA-01 | Sửa cell `i06-04` của preparation notebook để đọc Git archive có directory entries. Giữ base manifest `b91ee08`. Bổ sung quy trình tạo overlay bằng Git index tạm trước commit. |
| QA-02 | Tập trung kiểm tra config, dataset/model/manifest identity và consistency của checkpoint trong `scripts/mt5/provenance.py`. Controller áp dụng cùng quy trình cho baseline và cache. Candidate được ghi qua checkpoint transaction đã có. |
| QA-03 | Liên kết báo cáo export, training config, summary, history, hash checkpoint và asset. Dùng allowlist khi pack. Kiểm hash member ZIP và publish artifact vào tên mới. Packer giữ nguyên thư mục export đầu vào. |
| QA-04 | Evaluator ghi provenance có hash, protocol và identity. Input Length Analysis nhận hai path checkpoint lịch sử, từ chối thiếu metadata, sai dataset, sai protocol hoặc prediction bị sửa. |
| QA-05 | `export_best` và `pack_best` được ghi rõ là entry point cho winner lịch sử I14. Kiểm tra hash/config trước khi export. Dùng `best.yaml` có sẵn và evidence đã công bố. |
| Handoff | Bổ sung 43 regression CPU dưới `tests/mt5/qa/`. Cập nhật handoff, code review, kết quả kiểm thử và bản Git diff cho RCC. |

Best giữ nguyên mT5-small, input 1024, LR 3e-4, epoch 5 và validation ROUGE-L 0.26967994370236054. Evidence lịch sử, config đã chạy và core training được xác nhận bằng so sánh byte. Trọng số và checkpoint thật được bàn giao riêng theo quy trình của nhóm.
