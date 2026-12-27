# Tích hợp Context-Aware Decoding

## Interface dùng chung

`decode(adapter, article, CADConfig(...))` nhận một bài báo và trả về `SearchResult`. Adapter công bố `device`, `decoder_start_token_id`, `eos_token_id` và `prepare(article_or_none)`. Mỗi lời gọi `prepare` trả về hàm nhận toàn bộ prefix dạng `LongTensor[beam, prefix_length]` và xuất raw logits dạng `FloatTensor[beam, vocab]`. Cả hai hàm được tạo từ cùng checkpoint và nhận cùng prefix ở mỗi bước. `None` dành cho đầu vào encoder chỉ có task prefix và special token hợp lệ.

`token_ids` bắt đầu bằng decoder start ID và chứa EOS nếu EOS được sinh. `steps` là số vòng search, có thể dài hơn tiêu đề thắng nếu nó đã kết thúc trước các beam khác. `cumulative_logprob` là tổng log xác suất token. Với beam, `sequence_score` là tổng này chia cho số token đã sinh lũy thừa length penalty, tính cả EOS và bỏ decoder start. Ở greedy, điểm trả về là tổng log xác suất. `stop_reason` của chuỗi thắng là `eos` hoặc `max_new_tokens`.

Bật `trace_top_k=5` để ghi theo đường đi của chuỗi thắng. Mỗi bước có ID token, parent beam, log xác suất của hai nhánh và CAD, tổng log xác suất đến bước đó và tối đa năm cặp ID/log xác suất CAD. Đổi sang xác suất bằng `math.exp(logprob)`. Dùng `None` khi đo latency và `0` để lấy log xác suất token được chọn mà bỏ danh sách top-k.

Decoder xử lý một mẫu mỗi lần, một EOS, greedy hoặc beam tất định. Nếu baseline có logit processors bổ sung, đối chiếu quy tắc của baseline trước khi so sánh token ID. Với TV1, `suppressed_token_ids` loại PAD/BOS sau phép kết hợp và trước log-softmax, giữ lexical mask giống GRU.

## TV3 · ViT5

Tải checkpoint và tokenizer đã freeze giống baseline của TV3, gọi `model.eval()` ở FP32. Kế hoạch nhóm dùng giới hạn 1024 và Beam 3 cho ViT5. Kiểm tra giới hạn thực tế của checkpoint đã dùng khi chạy baseline chung. `configs/vit5/config.yaml` ở HEAD hiện ghi 512 cho cấu hình huấn luyện, còn `models/vit5/inference.py` đọc giá trị từ thư mục run nếu có.

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

from methods.contrastive_decoding import CADConfig, decode
from methods.contrastive_decoding.mt5_adapter import T5CADAdapter

device = torch.device("cuda:0")
model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_dir, torch_dtype=torch.float32).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
adapter = T5CADAdapter(model, tokenizer, max_input_tokens=1024, task_prefix=baseline_task_prefix)
config = CADConfig(alpha=0.0, beam_size=3, max_new_tokens=64, length_penalty=1.0, early_stopping=True)

baseline_config = GenerationConfig(
    num_beams=3, max_new_tokens=64, length_penalty=1.0, early_stopping=True, do_sample=False,
    forced_eos_token_id=None, use_cache=True, pad_token_id=tokenizer.pad_token_id,
    eos_token_id=adapter.eos_token_id, decoder_start_token_id=adapter.decoder_start_token_id,
)
with torch.inference_mode():
    result = decode(adapter, article_text, config)
    baseline_ids = model.generate(**adapter.encode_input(article_text), generation_config=baseline_config)
assert list(result.token_ids) == baseline_ids[0].tolist()
prediction = tokenizer.decode(list(result.token_ids[1:]), skip_special_tokens=True).strip()
```

Dùng `baseline_task_prefix=""` nếu checkpoint ViT5 từng nhận trực tiếp nội dung bài báo. Với prefix đã dùng khi huấn luyện, truyền đúng chuỗi và dấu cách như baseline. Lặp phép đối chiếu bằng chính đường gọi baseline của TV3 để kiểm tra thêm tokenizer, giới hạn, quy tắc EOS và hậu xử lý. Chạy Beam 1 lẫn Beam 3 trên các ID cố định có và không bị truncation. So sánh tiêu đề CAD0 với dự đoán baseline đã chốt, rồi mới chạy dải alpha trên 300 ID.

## TV1 · GRU + Attention

Mẫu adapter dưới đây dùng `Seq2SeqGRU.encode` và `decoder.step` tại HEAD hiện tại. Nó dùng cùng quy tắc thêm EOS và giữ EOS khi cắt nguồn của `Seq2SeqCollator`. Nhánh no-context có một token EOS, độ dài nguồn 1 và một vị trí attention hợp lệ. Khởi tạo lại hidden state từ trạng thái encoder của từng nhánh khi nhận prefix mới.

```python
import torch

from methods.contrastive_decoding import CADConfig, decode


class GRUAdapter:
    def __init__(self, model, tokenizer, max_input_tokens=512):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.decoder_start_token_id = model.bos_id
        self.eos_token_id = model.eos_id
        self.max_input_tokens = max_input_tokens

    def prepare(self, article):
        ids = self.tokenizer.encode("" if article is None else article, add_eos=True)
        ids = ids[:self.max_input_tokens]
        ids[-1] = self.eos_token_id
        source = torch.tensor([ids], device=self.device)
        lengths = torch.tensor([len(ids)])
        encoded, initial = self.model.encode(source, lengths)
        mask = source.ne(self.model.pad_id)
        attention = self.model.decoder.attention
        keys = attention.project_keys(encoded) if attention is not None else None

        def next_logits(prefixes):
            width = prefixes.shape[0]
            hidden = initial.expand(-1, width, -1).contiguous()
            expanded_encoder = encoded.expand(width, -1, -1)
            expanded_mask = mask.expand(width, -1)
            expanded_keys = keys.expand(width, -1, -1) if keys is not None else None
            for tokens in prefixes.unbind(dim=1):
                logits, hidden, _ = self.model.decoder.step(
                    tokens, hidden, expanded_encoder, expanded_mask, expanded_keys
                )
            return logits

        return next_logits


adapter = GRUAdapter(model, tokenizer)
settings = CADConfig(
    alpha=0.0, beam_size=1, max_new_tokens=64,
    suppressed_token_ids=(model.pad_id, model.bos_id),
)
result = decode(adapter, article_text, settings)
prediction = tokenizer.decode(result.token_ids[1:])
```

Bắt đầu với greedy và dùng đúng `max_new_tokens` của baseline GRU thực tế. Khi so raw ID với `model.generate` của GRU, bỏ BOS ở `result` vì baseline GRU chỉ trả về token đã sinh. Beam hiện có trong repo xếp hạng riêng từng parent, đưa EOS vào danh sách kết thúc theo quy tắc riêng và ưu tiên pool đã kết thúc. Beam CAD dùng chính sách Transformers. TV1 cần đối chiếu CAD0 và điều chỉnh chính sách search theo baseline GRU nếu có sai khác trước khi nghiệm thu Beam 5. Nếu sau này thêm cache hidden state, dùng cùng parent index để reorder cả hai nhánh.

## Ghép với Input Selection

Gọi `select_input` của TV1 trước, truyền `selected_text` dưới dạng `article` và lưu `selection_info` cạnh metadata của CAD. Cấp cho selector đúng tokenizer và hàm định dạng input của checkpoint để tính prefix và special tokens trong budget. Adapter giữ cùng cách định dạng cho hai nhánh. Dữ liệu đầu vào của adapter chỉ gồm bài báo hoặc văn bản đã chọn. Tiêu đề tham chiếu được ghép vào JSONL để chấm điểm sau khi suy luận.
