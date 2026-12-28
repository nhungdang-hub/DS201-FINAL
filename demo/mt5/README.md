# AI Defending Itself · I46H.3

Mở `I46_AI_Defending_Itself_Integrated.html` trong trình duyệt và bấm **Trình diễn**. Toàn bộ HTML, CSS, JavaScript, font và dữ liệu replay đã nhúng sẵn. Trên Windows có thể mở bằng Chrome hoặc Edge từ Explorer.

Gói chứa source trong `src/`, font và giấy phép trong `fonts/`, metadata I29 trong `checkpoint.json`, QA trong `qa/` và hai báo cáo bàn giao.

## Build từ trace gốc

```sh
python build.py "TV2_I46H_VISUALIZATION_TRACES.zip" I46_AI_Defending_Itself_Integrated.html
python qa/verify_trace.py I46_AI_Defending_Itself_Integrated.html "TV2_I46H_VISUALIZATION_TRACES.zip"
```

Python chỉ dùng để build hoặc kiểm tra source. Presentation chạy từ HTML đã build.

## Kiểm tra lại bằng Chromium

Nếu có Python Playwright và Chromium, chạy lệnh dưới đây để chụp ảnh theo mốc và kiểm tra cả hai case ở hai viewport. Có thể thêm `--executable` để dùng bản Chrome cài sẵn.

```sh
python qa/chromium.py I46_AI_Defending_Itself_Integrated.html qa-chromium
```


## Final evaluation evidence

The interface now includes a **Kết quả test** dialog that separates the final aggregate evaluation from the 12 recorded replay runs:

- CAD α=0.10 on full validation: Δ ROUGE-L +0.1108, 95% CI [−0.2075; +0.4357]; CAD was not used in final test.
- Final test: 3,000 articles, IS0 primary vs IS1b ablation, paired bootstrap (10,000 resamples, seed 42).
- All reported IS1b–IS0 confidence intervals contain zero. Test factuality was not evaluated.

The replay itself remains a seven-scene offline presentation built from 2 validation articles × 6 recorded configurations. The historical IS4a trace and Guarded stress CAD are diagnostic material, not the final test configuration. The two replay cases are not a representative evaluation sample.

## Browser QA

`qa/chromium.py` runs the replay in offline Chromium at 1366×768 and 1920×1080, checks both cases, playback controls, scene progression, trace endpoints, overflow and external requests, and saves screenshots plus `chromium-results.json`.

The original `I46H3_TEST_RESULTS.json` records the I46H.3 WebKitGTK run. The Chromium workflow added after I46H.3 produces a separate artifact for the updated demo; do not treat the earlier WebKitGTK hash as a verification of later HTML changes.
