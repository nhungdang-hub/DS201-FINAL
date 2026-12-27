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
