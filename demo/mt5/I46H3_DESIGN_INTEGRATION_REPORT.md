# I46H.3 — Design integration report

**DS201 · TV2 · AI Defending Itself**

Một HTML standalone kết hợp bố cục Scientific Atlas × Exploded Computation với replay I46H.1. Mở tệp, chọn bài nếu cần và bấm **Trình diễn**. Reveal giữ kết quả sau khi phát hết.

## Hệ thiết kế

- Dùng màu Unified nguyên gốc cho vai trò chính. Nền giấy `#FBF9F5`, mực `#1B1C1A`, lam Phổ `#00324B`, lục verdigris `#246A56` và đỏ vermilion `#8B1911`. Chấm lưới, viền mảnh, nhãn plate và figure caption theo bảy màn hình Unified.
- Đóng gói Inter và Cormorant Garamond có đủ glyph tiếng Việt. Cormorant Garamond là lựa chọn offline dự phòng cho EB Garamond. Chú giải kỹ thuật dùng Source Code Pro nếu có sẵn, sau đó Consolas và monospace hệ thống.
- Các tấm tensor nghiêng, dải dữ liệu và hai mặt lọc dùng Canvas, SVG đồ họa kỹ thuật và CSS. Giao diện dùng icon ký tự, CSS nội tuyến và font nhúng. CSP giới hạn tài nguyên runtime ở dữ liệu cục bộ đã nhúng.
- Variation 2/3 được tham khảo cho lát tensor và nhánh Beam Search. Bản tích hợp có một giao diện Unified.

## Đối chiếu hình ảnh

Gói ảnh có bảy cặp Stitch–Integrated và các ảnh giữa chừng. Stitch xuất ở 1280×1024. Ảnh tích hợp ở 1366×768 và 1920×1080. Hình đối chiếu giữ tỷ lệ gốc từng ảnh.

| Figure | Bố cục đối chiếu với Stitch | Điều chỉnh khi chuyển sang trace hoạt động |
| --- | --- | --- |
| 1.1 · Read | Tấm tài liệu trái, dải token trung tâm, phiến embedding phải, hai ribbon phân luồng | Dùng văn bản thật và trạng thái chọn câu theo trace. Hai ngân sách nằm dưới tấm tài liệu và mở được văn bản của IS0/IS4a. |
| 2.1 · Encode | Token, embedding, stack axonometric, hidden và attention nối thành một hình ngang. Liên kết attention nằm dưới các tấm. | Dồn bộ lọc encoder/head vào hàng gọn. Mỗi phiến ghi kích thước thực, lớp hoạt động và lớp/head lấy lát có nhãn riêng. |
| 3.1 · Challenge | Hai ribbon đi qua cùng một core xếp lớp và ra hai bảng phân phối song song | Core sơ đồ thay lưới weight giả. Context/EOS và mục đồng bộ prefix dùng đúng trace. |
| 4.1 · Contrast | Hai vector logit hội tụ vào operator nghiêng rồi tới bảng bên phải | Bảng theo dõi thứ hạng và xác suất tại hai đầu đo của cùng run. α hiển thị theo run đã ghi. |
| 5.1 · Defend | Hai mặt lọc nghiêng, đường sống màu lục và đường loại nét đứt đỏ, bảng phía dưới | Candidate và xác suất chuyển động qua đúng mặt lọc; so sánh `log β` và trạng thái mask nằm sát sơ đồ. |
| 6.1 · Decide | Các cột thời gian, đường nối nhánh và dải chuỗi thắng theo ngôn ngữ hình học của Stitch | Mỗi frame vẽ quan hệ parent–child thật. Phần prefix trước frame rút gọn để giữ nhịp xem và chừa chỗ cho nhánh, điểm số và điều khiển bước. |
| 7.1 · Reveal | Headline hero viền lục, dải token, ô mask đỏ và bảng editorial | Dải dùng token sinh và guard event có ghi. Bảng mở rộng thành sáu lượt sinh thay cho bảng so sánh hai cấu hình trong Stitch. |

## Replay và kiểm chứng

- Giữ một bộ điều khiển `requestAnimationFrame`. Pause/resume, restart, tốc độ 0,5×/1×/1,5×/2×, chọn case, điều hướng giai đoạn và progress dùng cùng state. Read đến Defend giữ 3,2 / 2,8 / 3,0 / 3,5 / 4,2 giây ở 1×. Decide giữ 340 ms/frame và Reveal giữ 2,3 giây trước khi dừng.
- Đối chiếu toàn bộ replay projection với I46H.1 và đối chiếu phần nhúng với trace gốc. Kết quả kiểm tra tensor, giá trị cuối, điều khiển và ảnh theo viewport nằm trong JSON bàn giao.
- QA trực quan thực hiện trên WebKitGTK cục bộ. Ảnh giữa chừng dùng các mốc cố định của đồng hồ replay để so tiến độ giữa viewport; video dùng một lượt autoplay thực. Chromium/Chrome và Edge trên Windows chưa được kiểm tra trực tiếp trong môi trường này.
