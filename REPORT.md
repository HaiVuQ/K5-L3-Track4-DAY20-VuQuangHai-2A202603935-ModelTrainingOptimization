# Vũ Quang Hải (2A202603935) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & Model:** Phát hiện trang bị bảo hộ lao động trên công trường (Object Detection, 12 lớp: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `none`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `no_vest` / `forklift` — đủ 12 lớp của bộ chuẩn) bằng mô hình nhỏ **YOLO26n** (`yolo26n.pt`, Ultralytics `8.4.226`).
- **Dữ liệu, nguồn & license:** Bộ dữ liệu `construction-ppe` (nguồn Ultralytics, giấy phép **CC BY 4.0**), gồm **1,000 ảnh** chụp tại công trường. Dữ liệu được tải và chia lại sạch bằng `tools/prepare_data.py --source construction-ppe` theo tỷ lệ **600 train / 200 val / 200 test** (không dùng tập `coco128` bị rò rỉ; ảnh giữa 3 tập tách biệt hoàn toàn, kiểm chứng dấu vân tay SHA-256 ở `run.json`).
- **Metric đánh giá:** Metric chính là **val `mAP50-95`** (đo chất lượng định vị hộp và phân loại tổng quát); metric phụ là **val `recall`** (và theo dõi thêm `mAP50`, `precision`) để bảo đảm cải thiện mAP không đánh đổi khả năng phát hiện đối tượng.
- **Người dùng & chi phí lỗi:** Người dùng cuối là **kỹ sư an toàn lao động (HSE) / hệ thống camera giám sát công trường**. Với họ, **lỗi bỏ sót (False Negative — recall thấp)** đối với vi phạm bảo hộ (`no_helmet`, `no_vest`, `no_boots`, `no_gloves`, `no_goggle`) đắt hơn nhiều so với báo nhầm (False Positive), vì bỏ sót người không đội mũ hoặc không đi giày bảo hộ có thể dẫn đến tai nạn nghiêm trọng, trong khi báo nhầm chỉ tốn vài giây kiểm tra lại ảnh cảnh báo.

## 2. Baseline

- **Cấu hình (`base_s0`):** `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0`, lịch LR mặc định (`linear`), `optimizer=AdamW`, `lr0=0.002`.
- **LR thật sự trong log (`runs/base_s0/results.csv`):** Vì chỉ định rõ `optimizer=AdamW lr0=0.002` (không để `optimizer=auto` vốn sẽ bỏ qua `lr0`), LR khởi đầu ở warmup và đạt **đỉnh `lr/pg0 = 0.001852`** tại epoch 3 (thấp hơn `0.002` do lịch linear của Ultralytics bắt đầu giảm ngay trong lúc warmup), sau đó giảm tuyến tính xuống **`0.000086`** ở epoch 30.
- **Thiết bị & thời gian:** Google Colab **Tesla T4** (Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.226`), tốn **8.00 phút** cho 1 run 30 epoch.
- **Kết quả trên `val` (`runs/base_s0/eval_val.json`):** `mAP50-95 = 0.5167`, `mAP50 = 0.7395`, `Precision = 0.8540`, `Recall = 0.6765`.
- **Lệnh chạy lại:**

```bash
python tools/prepare_data.py --source construction-ppe
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong huấn luyện của base_s0](runs/base_s0/n20_curves.png)

- **Đọc đường cong (`runs/base_s0/n20_curves.png`):**
  - Cả `train box loss` (từ `1.70` xuống `1.17`) và `val box loss` (từ `1.85` xuống `1.10`) đều giảm đều đến tận epoch 30, **không có dấu hiệu overfit** (`val box loss` không ngóc lên).
  - `val mAP50-95` tăng nhanh từ `0.06` lên `0.46` ở epoch 10, `0.50` ở epoch 20 và đạt `0.517` ở epoch 30, vẫn còn xu hướng nhích lên nhẹ nhưng chậm lại rõ rệt ở cuối kỳ vì lịch `linear` kéo LR giảm đều ngay sau epoch 3 (từ `0.001852` về `0.000086`). Điều này cho thấy mô hình **chưa hội tụ tối đa và bị giảm LR tuyến tính quá sớm**.
- **Soi lỗi trên tập `val` (`figures/val_batch0_labels.jpg` vs `figures/val_batch0_pred.jpg`):**
  - *Ví dụ 1 — Nhầm lớp do điều kiện ánh sáng/màu sắc (hàng 2, cột 3 — `ultralytics-ppe-nov2026-127.jpg`):* Công nhân mặc áo thường (`no_vest`), nhưng mô hình dự đoán nhầm thành `vest 0.6`, đồng thời chấm `no_gloves` với độ tin cậy rất thấp (`0.3`).
  - *Ví dụ 2 — Báo nhầm trên nền phức tạp thiếu sáng (hàng 3, cột 3 — `ultralytics-ppe-nov2026-188.jpg`):* Trong nhà xưởng tối, mô hình báo nhầm (False Positive) một khung `Person` và `no_helmet` ngay trên đống ống thép bên trái dù không có người, và nhận nhầm tay đeo găng thành `no_gloves 0.3`.
  - *Ví dụ 3 — Bỏ sót vật nhỏ ở xa / ngược sáng (hàng 1, cột 4 — `ultralytics-ppe-nov2026-177.jpg`):* Hai công nhân đứng trước giàn pin mặt trời ngược sáng; mô hình bỏ sót hoàn toàn nhãn nhỏ `no_goggle` trên khuôn mặt và dự đoán nhầm `no_gloves 0.6` lên vùng đầu.

| Nhãn thật trên `val` (`val_batch0_labels.jpg`) | Dự đoán của `base_s0` (`val_batch0_pred.jpg`) |
|---|---|
| ![Nhãn thật val_batch0](figures/val_batch0_labels.jpg) | ![Dự đoán base_s0 val_batch0](figures/val_batch0_pred.jpg) |

- **Ba giả thuyết kiểm chứng ở Phần 4:**
  1. **Giả thuyết H1 (Lịch LR WSD):** Giữ LR ổn định ở đỉnh `0.002` trong 80% thời gian train rồi mới hạ dần ở 20% cuối (`--schedule wsd --decay 0.2`) sẽ khắc phục tình trạng LR giảm quá sớm của lịch linear, giúp tăng `val mAP50-95` và `recall`.
  2. **Giả thuyết H2 (Tăng augmentation độ sáng `hsv_v=0.6`):** Mở rộng biên độ biến thiên độ sáng (`hsv_v` từ mặc định `0.4` lên `0.6`) sẽ giúp mô hình bớt nhầm lẫn giữa `vest`/`no_vest` và `gloves`/`no_gloves` ở các cảnh công trường ngược sáng hoặc thiếu sáng.
  3. **Giả thuyết H3 (LP-FT — đóng băng 10 lớp backbone trong 10 epoch đầu):** Vì tập train nhỏ (600 ảnh), đóng băng backbone 10 epoch đầu rồi mở khóa fine-tune 20 epoch sau với LR nhỏ hơn 10 lần (`0.0002`) có thể bảo toàn đặc trưng pretrained trên COCO và giảm báo nhầm trên nền vật thể (như đống ống thép).

## 4. Thí nghiệm

Tất cả các run đều dùng chung `yolo26n.pt`, `data/construction-ppe/data.yaml`, `epochs=30`, `imgsz=640`, `batch=16`, `optimizer=AdamW`, `lr0=0.002` trên Tesla T4; mỗi kỹ thuật chỉ đổi **đúng một yếu tố** so với baseline cùng seed.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | val mAP50-95 | val Recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (lịch `linear`, `hsv_v=0.4`, full FT) | — | 0.5167 | 0.6765 | 8.00 | Baseline (seed 0); `mAP50=0.7395`, `P=0.8540` |
| `wsd_s0` | `--schedule wsd --decay 0.2` | H1: LR linear giảm quá sớm | **0.5200** | **0.6798** | 7.83 | **Cải thiện** (+0.0033 mAP50-95, +0.0034 recall); đỉnh LR giữ trọn `0.002000` |
| `hsv_s0` | `hsv_v=0.6` | H2: tăng bền vững ánh sáng | 0.5128 | 0.6686 | 7.98 | **Thất bại** (−0.0039 mAP50-95, −0.0079 recall); biên độ sáng mạnh làm nhiễu màu áo phản quang/găng tay |
| `lpft_s0` | `--lpft 10 --freeze-layers 10` (stage 2 `lr0=0.0002`) | H3: giữ đặc trưng pretrained | 0.4882 | 0.6212 | 7.89 | **Thất bại rõ** (−0.0285 mAP50-95, −0.0553 recall); Precision cao (`0.9025`) nhưng LR stage 2 giảm 10× khiến backbone chưa kịp thích nghi trong 20 epoch |
| `base_s1` | Baseline ở `seed=1` | Đối chứng ghép cặp | 0.5146 | 0.6746 | 7.90 | Baseline (seed 1); `mAP50=0.7275`, `P=0.8499` |
| `wsd_s1` | `--schedule wsd --decay 0.2` ở `seed=1` | Xác nhận H1 trên seed 1 | **0.5176** | **0.6871** | 7.90 | **Cải thiện** (+0.0030 mAP50-95, +0.0126 recall); cùng chiều với seed 0 |

![So sánh val mAP50-95 bốn cấu hình ở seed 0](runs/val_bars.png)

- **Giải thích các kỹ thuật thất bại:**
  - `hsv_s0` (`hsv_v=0.6`) làm tụt cả `mAP50-95` lẫn `recall` vì bài toán PPE phụ thuộc mạnh vào sắc độ và độ tương phản bề mặt (áo phản quang `vest`, găng tay sáng màu); kéo độ sáng quá mạnh khiến đặc trưng phân biệt giữa có/không mang bảo hộ bị mờ đi trong ngân sách 30 epoch.
  - `lpft_s0` đạt Precision rất cao (`0.9025`) nhưng Recall tụt sâu (`0.6212`) vì 10 epoch đầu khóa 10 lớp backbone và 20 epoch sau dùng `lr0=0.0002` (đỉnh LR thực tế chỉ `0.000200`, cuối cùng `0.000012`) quá nhỏ để mạng điều chỉnh bộ trích chọn đặc trưng cho các lớp PPE nhỏ không có trong COCO.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Kết quả so sánh ghép cặp trên tập `val` từ `tools/compare.py` (`runs/compare_base_vs_wsd_val_map50_95.json` và `runs/compare_base_vs_wsd_val_recall.json`) với 2 seed `[0, 1]`:

```text
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.5167  B 0.5200  B-A +0.00330
  seed 1:  A 0.5146  B 0.5176  B-A +0.00297
mean B-A +0.00314   [min, max] of 2 paired differences [+0.00297, +0.00330] (too few seeds for a CI)   sign-flip p = 0.500
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.6765  B 0.6798  B-A +0.00335
  seed 1:  A 0.6746  B 0.6871  B-A +0.01258
mean B-A +0.00797   [min, max] of 2 paired differences [+0.00335, +0.01258] (too few seeds for a CI)   sign-flip p = 0.500
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

- **Đánh giá trung thực:** `wsd` vượt `base` trên **cả 2 cặp seed** ở cả metric chính `map50_95` (khoảng `[+0.00297, +0.00330]`, không cắt 0) lẫn metric phụ `recall` (khoảng `[+0.00335, +0.01258]`, không bị đánh đổi recall), với thời gian train tương đương (~7.87 phút vs ~7.95 phút).
- **Mức độ tin cậy:** Do mới có **2 seed ghép cặp**, `p_signflip` nhỏ nhất có thể là `0.500` và không tính được CI bootstrap 95% (cần ≥ 5 cặp). Vì vậy kết quả cho thấy **xu hướng cải thiện nhất quán và cùng chiều**, chứ **chưa phải bằng chứng thống kê tuyệt đối** — cần chạy thêm seed (≥ 5 seed) để khẳng định chắc chắn.

## 6. Ngưỡng

![Đường cong Precision, Recall và F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

- **Quy tắc chọn trên `val` (`runs/wsd_s0/threshold.json`):** Sử dụng `tools/calibrate.py runs/wsd_s0` theo quy tắc tối ưu **F1** trên tập `val` của mô hình chốt `wsd_s0`.
- **So sánh ngưỡng chọn vs mặc định thư viện (`0.25`):**
  - **Ngưỡng chọn (F1 tối ưu): `conf = 0.4104`** → `Precision = 0.8955`, `Recall = 0.6672` (`F1 ≈ 0.7647`).
  - **Mặc định thư viện: `conf = 0.2503`** → `Precision = 0.7904`, `Recall = 0.7095` (`F1 ≈ 0.7478`).
- **Khuyến nghị cho người dùng ở Mục 1:** Với kỹ sư an toàn công trường (nơi lỗi bỏ sót vi phạm đắt hơn báo nhầm), ngưỡng `0.4104` giúp tăng Precision thêm `+0.105` (giảm đáng kể cảnh báo giả) nhưng làm giảm Recall đi `−0.042`. Nếu triển khai thực tế ưu tiên an toàn tuyệt đối (cần Recall ≥ 0.70–0.75), người dùng nên giữ ngưỡng thấp hơn quanh **`0.20–0.25`** (hoặc hiệu chỉnh theo `--rule recall --target 0.75` trên val) và chấp nhận lọc thêm cảnh báo giả ở bước hậu kiểm. Trong phạm vi thí nghiệm này, ngưỡng `0.4104` được chốt trên val để đo trung thực trên test.

## 7. Test (một lần)

- **Số lượt đánh giá test theo `runs/TEST_LOG.txt`:** **1 lần** (`2026-12-04 12:32:39  wsd_s0  threshold=0.4104`).
- **Kết quả trên tập `test` (`runs/wsd_s0/eval_test.json`, 200 ảnh, 12 lớp):**
  - **`mAP50-95 = 0.5247`** (so với val `0.5200`, chênh `+0.0047`)
  - **`mAP50 = 0.7373`** (so với val `0.7418`, chênh `−0.0045`)
  - **`Precision = 0.8622`** (so với val ở ngưỡng `0.4104` là `0.8955`, chênh `−0.0333`)
  - **`Recall = 0.6735`** (so với val ở ngưỡng `0.4104` là `0.6672`, chênh `+0.0063`)
- **Nhận xét:** Kết quả trên `test` rất sát với `val` (`mAP50-95` chỉ lệch `+0.0047`, `Recall` lệch `+0.0063`), cho thấy tập chia sạch không bị rò rỉ và không xảy ra hiện tượng overfit quá mức vào tập `val` dù ngưỡng `0.4104` có độ Precision giảm nhẹ `−0.033` do biến thiên mẫu tự nhiên trên 200 ảnh test.

## 8. Hạn chế và bước tiếp

- **Hạn chế hiện tại:**
  - Số seed còn ít (**2 seed**) nên chưa tính được khoảng tin cậy bootstrap (`p_signflip = 0.5`), độ cải thiện `+0.0031 mAP50-95` còn nhỏ.
  - Số epoch còn ngắn (30 epoch, mất ~8 phút/run trên T4) nên đường cong loss chưa hoàn toàn đi ngang.
  - Tập dữ liệu nhỏ (600 ảnh train, 200 ảnh val/test) đến từ một nguồn duy nhất (`construction-ppe`), và việc chọn kỹ thuật + ngưỡng cùng thực hiện trên 200 ảnh val có thể gây sai lệch nhỏ.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn, việc làm ưu tiên:**
  1. **Có thêm 500 ảnh có nhãn:** Ưu tiên thu thập và gán nhãn thêm các ca khó từ chẩn đoán ở Mục 3 — đặc biệt các lớp nhỏ dễ bị bỏ sót/nhầm (`no_goggle`, `goggles`, `gloves`/`no_gloves`) trong điều kiện ngược sáng và thiếu sáng trong nhà xưởng (tác động mạnh nhất tới Recall).
  2. **Có thêm 20 giờ GPU:** Chạy mở rộng lên **5 seed ghép cặp** cho `base` và `wsd` để có CI bootstrap 95% chặt chẽ; thử tăng `epochs=60` kết hợp `imgsz=800` (hoặc `yolo26s.pt`) để giải quyết vật nhỏ; và thử nghiệm export ONNX/INT8 đo độ trễ (ms/ảnh) kèm mức sụt Recall khi triển khai thực tế.

## 9. Cách chạy lại

- **Môi trường đã chạy:** Google Colab (Tesla T4, Linux `6.6.159+`, Python `3.13.16`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.226`). Notebook chạy trên Colab: `notebooks/n20_colab.ipynb`.
- **Lệnh đầy đủ từ repo sạch đến bảng Mục 4 và kết quả Test Mục 7:**

```bash
pip install -r requirements.txt

# 0. Chuẩn bị dữ liệu sạch (600/200/200)
python tools/prepare_data.py --source construction-ppe

# 1. Baseline (seed 0) + chẩn đoán
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
python tools/plots.py runs/base_s0

# 2. Thử 3 kỹ thuật ở seed 0 (mỗi lần đổi 1 yếu tố)
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml

python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/lpft_s0 --data data/construction-ppe/data.yaml

python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png

# 3. So sánh ghép cặp ở seed 1 cho baseline và cấu hình thắng trên val (wsd)
python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml

python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=1
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall

# 4. Chọn ngưỡng trên val và đo test 1 lần duy nhất
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse

# 5. Kiểm tra cấu trúc hồ sơ nộp
python verify.py
```
