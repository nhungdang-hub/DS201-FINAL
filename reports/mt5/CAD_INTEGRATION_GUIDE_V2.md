# Tích hợp Guarded CAD v2

## Khởi tạo

Giải nén I39 và I42B vào cùng một checkout để hai import cùng khả dụng. V2 thêm namespace `methods.contrastive_decoding_v2`. Đường import và mã I39 tiếp tục dùng được để tái lập các run cũ.

```python
from methods.contrastive_decoding_v2 import CADConfig, T5CADAdapter, decode, t5_vocabulary

adapter = T5CADAdapter(model.eval(), tokenizer, max_input_tokens=768, task_prefix="")
vocabulary = t5_vocabulary(adapter)
settings = CADConfig(
    alpha=0.25,
    beam_size=3,
    max_new_tokens=64,
    legal_mask=True,
    plausibility_beta=0.1,
)
result = decode(adapter, article_text, settings, vocabulary=vocabulary)
prediction = tokenizer.decode(list(result.token_ids[1:]), skip_special_tokens=True)
```

Cách này dùng cho mT5 và ViT5 với cùng checkpoint và tokenizer của baseline tương ứng. Với ViT5, truyền đúng tokenizer, input limit và task prefix của run chung. Xác minh raw token IDs alpha 0 với cả hai guards tắt ở greedy và beam trước khi đánh giá I42B trên ViT5. Tạo `LegalVocabulary` một lần trên mỗi cặp model/tokenizer rồi tái dùng giữa các bài. Có thể gọi `generate_cad(model, tokenizer, article, ...)` với tham số ban đầu như I39 và thêm tùy chọn guard theo keyword.

| Tham số | Mặc định | Vai trò |
| --- | --- | --- |
| `legal_mask` | `False` | Bật lọc sentinel, PAD, UNK tùy cấu hình và ID không được tokenizer hỗ trợ |
| `plausibility_beta` | `None` | Bật ngưỡng contextual khi truyền giá trị trong `(0, 1]` |
| `suppress_unk` | `True` | Loại UNK nếu legal mask bật |
| `suppressed_token_ids` | `()` | Thêm ID cấm của mô hình riêng. EOS không nằm trong danh sách này. |
| `trace_top_k` | `None` | Khi đặt số nguyên, xuất trace của chuỗi thắng. Giá trị 0 giữ log xác suất mà bỏ top-k. |
| `guard_trace_details` | `False` | Bật chi tiết pre/post mask cho đường không guard khi cần chẩn đoán. Đường guarded tự ghi chi tiết khi bật trace. |
| `trace_watch_ids` | `()` | Thêm ID cần theo dõi vào trace ở từng bước, kể cả khi ID bị chặn. |

## Diễn giải trace

`context_logprob` và `no_context_logprob` là log xác suất từ hai phân phối riêng trước lọc. `candidates` chứa token được chọn, các ID theo dõi và các top-k trước hoặc sau guard. Mỗi mục có raw logits của hai nhánh, raw fused logit, fused log-probability trước mask, khả năng được chọn và guarded log-probability. Guarded log-probability của token bị chặn là `None` để JSON giữ giá trị hợp lệ. `parent_beam` là vị trí của prefix ở vòng trước. Trace chỉ nối các parent của kết quả cuối. `fallback_used` cho biết giao legal–plausibility rỗng và đã giữ lại một token legal theo contextual argmax.

Tắt trace trong lần đo latency. Dùng preflight để thu trace trên prefix lỗi cụ thể. Ngưỡng beta có thể loại EOS ở một bước khi EOS ra ngoài tập plausible. Legal mask luôn giữ EOS và fallback có thể chọn EOS khi EOS có contextual logit cao nhất trong tập legal.

## GRU và Input Selection

Dùng adapter full-prefix trong `CAD_INTEGRATION_GUIDE.md` của I39. Adapter GRU cung cấp device, BOS, EOS và hai closure nhận cùng prefix. Closure trả raw logits từ `decoder.step` trước khi áp bất kỳ token mask nào. Khởi tạo danh mục từ vocabulary thực của head mô hình.

```python
from methods.contrastive_decoding_v2 import CADConfig, LegalVocabulary, decode

vocabulary = LegalVocabulary.from_tokenizer(
    tokenizer, model.decoder.output.out_features, model.eos_id,
)
settings = CADConfig(
    alpha=0.25, beam_size=5, max_new_tokens=64,
    legal_mask=True, plausibility_beta=0.1,
    suppressed_token_ids=(model.pad_id, model.bos_id),
)
result = decode(gru_adapter, article_text, settings, vocabulary=vocabulary)
prediction = tokenizer.decode(result.token_ids[1:])
```

Đặt đúng `max_new_tokens` của run GRU. Đối chiếu bằng greedy alpha 0 với các guard tắt trước, giữ PAD/BOS suppression nếu baseline đã dùng. Beam gốc GRU có chính sách finalization riêng, vì vậy cần kiểm tra parity và chốt chính sách của TV1 trước khi so sánh Beam 5. Checklist cho mT5 và ViT5 dùng beam của Transformers đã ghim.

Khi ghép với IS, gọi selector của TV1 trước rồi truyền văn bản đã chọn vào `decode`. Nhánh prior vẫn dùng đầu vào rỗng hợp lệ và task prefix nếu có. Giữ reference ngoài inference và thêm vào JSONL phục vụ chấm điểm.
