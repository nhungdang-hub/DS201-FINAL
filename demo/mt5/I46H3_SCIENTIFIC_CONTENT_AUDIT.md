# I46H.3 — Scientific content audit

**DS201 · TV2 · AI Defending Itself**

Đối chiếu cả bảy export Unified và năm màn hình bổ sung của Variation 2/3. Dữ liệu hiển thị lấy từ hai case trong ZIP trace I46H. Metadata, cơ chế encode và guard được kiểm tra theo ZIP Trace Exporter, gồm `configs/mt5/cad_pilot.yaml`, `visualization/exporter.py`, `scripts/mt5/i39_cad.py` và `methods/contrastive_decoding_v2/decoder.py`. SHA-256 của checkpoint trong cấu hình khớp định danh trong manifest.

| Cảnh / hạng mục | Sai lệch hoặc giới hạn của Stitch | Tích hợp đã sửa |
| --- | --- | --- |
| 01 · Văn bản nguồn | Bài mẫu nói về lễ xuất quân MOSWC 2024. Các khoảng token và ánh xạ cụm từ gắn cứng. “IS0 · [0..1274]” dùng số token nguồn như độ dài đầu vào. | Dùng bài validation trong trace, đánh dấu chỉ số câu được IS4a giữ, lấy token theo `shown_positions` và `input_ids`. Case 02 có 1.275 token nguồn, 768 IS0 và 765 IS4a. Case 01 có 712 token nguồn và 712 cho cả hai nhánh. Có thể mở văn bản đầu vào đầy đủ của từng nhánh. |
| 01–02 · Tensor | Read tạo 40×16 ô theo seed. Encode tạo hai ma trận 32×16 và một heatmap 24×24 có nhấn đường chéo do công thức mockup. Một số token và trọng số attention là caption gắn cứng. | Canvas dùng embedding và final hidden state 40×32 của IS0/IS4a. Self-attention encoder dùng lát 40×40 tại head/layer được chọn. Decoder cross-attention dùng các query đã xuất và 40 key đầu của IS0. Màu ánh xạ từ giá trị ô trong từng lát; đường nối lấy trọng số của query hiện tại. |
| 02 · Layer và RMSNorm | Chú thích `RMSNorm: μ, σ` gợi ý trừ trung bình và chia độ lệch chuẩn. Hình lớp L8 dễ làm người xem hiểu mọi tensor cạnh nó đều đo ở L8. | Ghi RMSNorm theo RMS của đầu vào. Tách sơ đồ lớp, embedding đầu vào, hidden cuối encoder và tên lớp/head thực tế trên tấm attention. Chỉ dùng dữ liệu exporter có ghi. |
| 03 · Sơ đồ hai nhánh | Mockup ghi IS0 1.275×512 và cross-attention của nhánh đối chứng bị tắt. Weight core dùng lưới 14×14 sinh theo seed. | Context chứa đúng input IDs IS0. Nhánh đối chứng chứa một EOS với mask `[1]`. Cùng decoder prefix và code forward. Shared weights core được ghi là schematic. Bảng phân biệt context logit, no-context logit và xác suất riêng từng lượt forward. |
| Vocabulary | `250.100` xuất hiện với nghĩa kích thước LM head. | Metadata I29 phân biệt `tokenizer_length=250100` và `model_vocab_size=250112`. Read ghi số mục tokenizer. Challenge và Contrast ghi số logits của đầu ra mô hình. |
| 03–04 · Logits và fusion | Các logit của mockup không khớp trace. 99,93% của `·MOS` bị đặt vào bảng no-context, còn một số xác suất fused xuất hiện ở bảng context. Slider α vẽ lại score từ số hardcode. | `z_fused = (1+α)z_c − αz_u`, dùng α ghi trong run. Hai bảng đầu hiển thị logit đo được và giá trị sau khi nhân với hệ số tương ứng. Kết quả fusion lấy trực tiếp từ trace. Softmax dùng các log-probability đã ghi. Khi nội suy thanh và hạng, giao diện để trống giá trị số trung gian. |
| 05 · Nguyên nhân guard | Caption “Winner” gắn với top-1 tại một bước. Giá trị residual mass và status được gắn cứng. Một số sơ đồ ngụ ý mọi token bị loại đã thất bại từ legal mask. | Kết quả ở từng mặt lọc dùng `legal`, `plausible`, `kept`, `allowed_count` và `fallback` từ cùng prefix. `·MOS` qua legal mask nhưng dưới ngưỡng contextual plausibility. Các candidate đi tiếp chỉ mang xác suất đã chuẩn hóa sau guard. |
| 06 · Beam và điểm | Cây, nhãn B1/B2/B3, mốc thời gian và các số điểm là mẫu tĩnh. Chúng gộp các giả thuyết thuộc nhiều bước. | Vẽ `active`, `expansions`, `parent_beam`, `status`, `total` theo frame thật. Phần từ start mô tả prefix dạng rút gọn. Vùng kết quả dùng chuỗi thắng và cumulative log-probability đúng lượt sinh. Nhấn nhánh để đọc prefix và điểm của chính frame đó. |
| 07 · Headline, token path và score | Dải “provenance” gán cụm từ cho khoảng token nguồn, head attention và nhãn *grounded* không có đối chứng. Bảng chỉ cho hai phương pháp và dùng nhận định định tính thay cho một điểm tìm kiếm. | Hiển thị 6 tiêu đề mỗi bài, cùng mọi token count và length-normalized sequence score tương ứng. Dải dưới headline chính ghi thứ tự token **sinh**, và quan sát guard được chú giải riêng theo step. Cảnh cho thấy cả điểm tích lũy lẫn điểm chuẩn hóa qua nhãn tách biệt. Không có phép đo ROUGE, BERTScore hay factuality cho hai case trong trace. |

## Đối chứng tại prefix của guard

| Case / token | Context logit | No-context logit | Fused logit | Context | No-context | Fused | Guarded | Guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 02 / `·MOS` · step 1, beam 1 | −0,341 | −20,398 | 39,774 | 0,0123% | 1,48 × 10⁻⁸% | 99,93% | 0% | Legal, dưới ngưỡng |
| 01 / `?` · step 23, beam 1 | 4,429 | −3,112 | 19,510 | 0,77% | 8,70 × 10⁻⁴% | 97,48% | 0% | Legal, dưới ngưỡng |

Case 02 đối chiếu được với Stress CAD tại cùng prefix. `·MOS` có contextual margin −6,589, nhỏ hơn log β = −2,303. Còn 27 token qua guard, fallback chưa kích hoạt. Composite hiển thị 3 token có xác suất sau guard cao nhất trong frame. Case 01 dùng phân phối trước và sau guard trong Guarded stress CAD vì Stress CAD đã đi sang prefix khác.

## Quy ước kiểm tra

- So khớp SHA-256 hai case trước khi build. Kiểm tra lại phần trace nhúng theo các trường nguồn của 12 lượt chạy. Phần dữ liệu replay vốn có của I46H.1 giữ nguyên về giá trị.
- Đếm token từ dãy thắng, bỏ decoder start và tính EOS nếu xuất hiện. Số frame là số bước tìm kiếm đã ghi và có thể lớn hơn số token của chuỗi thắng.
- RMSNorm tham khảo định nghĩa chuẩn hóa theo root mean square. Các thông số kiến trúc ngoài kích thước slice chỉ dùng khi có nguồn xác minh. Dữ liệu checkpoint I29 dùng metadata trong exporter và manifest, còn config công khai dùng để đối chiếu model base. [RMSNorm](https://proceedings.neurips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html) · [mT5-small config](https://huggingface.co/google/mt5-small/blob/main/config.json)
