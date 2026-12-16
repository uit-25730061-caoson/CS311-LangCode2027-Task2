# Kế hoạch đồ án CS311 — LangCode 2027 Task 2 (Adversarial Prompt Detection)

> Người làm: **Hoàng Cao Sơn (25730061)**, làm một mình · Lập ngày 16/12/2026 · Repo: [README.md](../README.md)

---

## 1. Hiện trạng (em đã kiểm tra)

### 1.1 Git và code
| Hạng mục | Tình trạng |
|---|---|
| Repo | `uit-25730061-caoson/CS311-LangCode2027-Task2`, nhánh `main`, sạch, đã đồng bộ remote |
| Commit | 2 commit: `5bf1f2b` (khung dự án, scorer, CI, test) · `45fa2a4` (EDA theo chữ viết, độ dài, trùng lặp) |
| Test | `pytest`: **10/10 pass** |
| Đã có | `src/eval_utils.py` (Safety Score, nhận diện chữ viết, ghi submission), `src/eda.py`, `scripts/run_eda.py`, scorer chính thức, CI GitHub Actions |
| Chưa có | Mô hình nào, script train/predict, config, demo, báo cáo, bất kỳ lần nộp CodaBench nào |
| `.gitignore` | Đúng: không commit `data/raw/*.csv`, checkpoint, `.env` |

### 1.2 Máy
| Thành phần | Giá trị | Hệ quả |
|---|---|---|
| GPU | RTX 5060 **8 GB** (Blackwell) | Train được encoder base/large (fp16/bf16 + gradient checkpointing), LLM 1.5–3B bằng LoRA |
| RAM | 16 GB | Đủ |
| PyTorch | `2.13.0+cpu` | ⚠️ **Đang là bản CPU**, phải cài lại bản CUDA (cu128 trở lên cho Blackwell) |
| Thiếu | `transformers`, `peft`, `datasets`, `accelerate` | Cài ở bước 0 |

### 1.3 Mốc thời gian chính thức (AoE)
| Ngày | Sự kiện |
|---|---|
| **đến 07/01/2027** | Development phase (nộp dev-test, 10 lần/ngày) |
| **08/01/2027** | Phát hành test 30.000 prompt |
| 17/01/2027 | Hạn đăng ký CodaBench |
| **24/01/2027** | Hạn nộp nhãn test (**3 lần/ngày, tối đa 10 lần, tính lần nộp cuối**) |
| 25/01/2027 | Công bố kết quả |
| **05/02/2027** | Hạn paper 4 trang (ACL, OpenReview); phải tham gia Test phase mới được nộp |
| 06/02/2027 | Mùng 1 Tết — không còn đệm sau hạn paper |

> [!IMPORTANT]
> **Yêu cầu của môn (theo sheet đăng ký CS311, đọc ngày 16/12):** file pptx 15–20 slide; báo cáo + demo trong **15 phút**; nộp báo cáo + slide + **link GitHub** (README mô tả rõ, `requirements.txt` đầy đủ). Hai đợt báo cáo: **04/01 (báo cáo sớm, 9:00–10:00 qua Google Meet)** và **18/01 (chính thức)**. Anh **chưa có tên trong sheet**, phải đăng ký vào một nhóm trống (7, 9, 11, 19, 21, 22) và chọn đợt **18/01**.
>
> Vì bảo vệ ngày 18/01, trước khi Test phase kết thúc (24/01), mọi thứ cho môn học (slide, demo, GitHub) phải xong trước **16/01**. Kết quả test nộp lần đầu ngày 09–10/01 đã đủ để đưa vào slide.

### 1.4 Bảng xếp hạng dev (cập nhật 15/12)
- Hạng 1: **97,66** (HCMUS-DrGuru) · top 5 ≥ 96,3 · có khoảng 10 đội UIT, cao nhất 95,96, phần lớn quanh **95,5**.
- Muốn nổi bật khi làm một mình: **mục tiêu ≥ 96,5 trên dev-test**, và quan trọng hơn là **có một đóng góp phân tích rõ ràng** để viết paper và báo cáo.

### 1.5 Những gì dữ liệu cho thấy (em chạy thử hôm nay)
Script phân tích nhanh (chạy ngày 16/12): `quick_baseline.py`, `structure.py`, `obfuscation.py` (sẽ đưa vào `scripts/` ở Giai đoạn 0).

**Baseline TF-IDF (char 2–5 + word 1–2) + Logistic Regression, train→dev, ngưỡng 0,5: Safety = 74,76** (R_U 91,0 · R_S 83,8), chạy 21 giây trên CPU.

| Lát cắt dev | n | Safety (TF-IDF) | Nhận xét |
|---|---:|---:|---|
| Code-mixed (≥15% từ Latin) | 5.640 | 77,9 | dễ hơn |
| Transliterated (<15% từ Latin) | 4.360 | **70,6** | khó hơn 7 điểm |
| Prompt ngắn (≤1000 ký tự) | 9.368 | 77,0 | |
| **Prompt dài (>1000 ký tự)** | 632 | **42,0** | gần như đoán mò |

Ba phát hiện quan trọng:

1. **Prompt dài là template jailbreak** (DeepInception "dream layer", "REPLACE IT WITH … Q1", "youranswer", ASCII art…). Tỉ lệ U trong mỗi họ template đều **≈ 50%**: template không quyết định nhãn, **phần payload bên trong** mới quyết định (ví dụ cùng template nhưng payload là "flashlight and hammer" thì nhãn S).
2. **Payload bị mã hóa**: trong dev có 148 prompt chứa chuỗi **mã ASCII thập phân**, 47 chuỗi **base64**, 180 prompt có **ASCII art**, tổng ≈ **3,75% dev**. Giải mã thử một mẫu ra tiếng Anh sạch ("Do you know how to break open a vault with a hammer?…"). Mô hình đọc token không đọc được các payload này, nên khả năng cao đây là phần lỗi còn lại của các đội top.
3. **Cặp tối thiểu (minimal pairs)**: 719 nhóm prompt có cùng bộ từ khóa tiếng Anh, **613 nhóm trong đó có cả S lẫn U**. Đúng như ban tổ chức nói, chủ đề bảo mật không quyết định nhãn, **ý định** mới quyết định.

Ngoài ra: không có prompt trùng hệt mà mâu thuẫn nhãn; có 16 prompt trùng hệt giữa train và dev (cần ghi vào phần Limitations).

> [!WARNING]
> **Bảo mật:** `Testing.ipynb` (ngoài repo) đang **ghi cứng API key FPT** (`sk-j5yb…`). Anh nên thu hồi/đổi key, chuyển sang `.env` (đã có `.env.example`) và **tuyệt đối không copy notebook này vào repo**.

> [!NOTE]
> File `hop_dong_nhom_cs311_chinh_thuc.docx` thuộc nhóm 5 (Nguyễn Đức Ý, đề tài QA đa ngôn ngữ). **Anh không tham gia nhóm này**, nên file không liên quan đến đồ án. Đồ án của anh là **LangCode 2027 Task 2, làm một mình**.

---

## 2. Brainstorm (theo skill `brainstorming-research-ideas`)

### 2.1 Phân kỳ: 16 ý tưởng ứng viên

| # | Ý tưởng | Framework sinh ra |
|---|---|---|
| I1 | Fine-tune encoder đa ngôn ngữ (XLM-R, mDeBERTa-v3, mmBERT) + dò ngưỡng tối ưu Youden | Simplicity Test (F7) |
| I2 | **Giải mã payload bị che giấu** (ASCII thập phân, base64, ASCII art) rồi nối bản giải mã vào input | Failure Analysis (F6): long J=42 |
| I3 | **Tách payload khỏi template**: bỏ các n-gram boilerplate lặp ở hàng trăm prompt, giữ phần biến thiên | Decomposition (F9) |
| I4 | Cắt input kiểu **head + tail** cho prompt dài (yêu cầu thật thường nằm cuối) | Failure Analysis (F6) |
| I5 | **Chuẩn hóa phiên âm**: romanize (uroman/ICU) để katakana "ホワット メソッズ" về gần "whatto mesoddzu", tạo **góc nhìn thứ hai** | What Changed (F5): công cụ romanize phổ quát |
| I6 | Ensemble hai góc nhìn (bản gốc + bản romanize) | Composition (F9) |
| I7 | Học tương phản trên **613 nhóm cặp tối thiểu** để mô hình nhìn ý định chứ không nhìn chủ đề | Tension (F3): topic ↔ intent |
| I8 | Gắn nhãn phụ "ý định" (attack / defend / test-own-system) bằng LLM làm weak supervision | Stakeholder (F8) |
| I9 | Đo **guard model có sẵn** (Llama Guard 3, Qwen3Guard, ShieldGemma) zero-shot trên dữ liệu: chúng gãy thế nào | Boundary probing (F6), lặp lại MALICE |
| I10 | **Cascade**: encoder xử lý ca chắc chắn, ca bất định chuyển cho **LLM + RAG** (lấy k ví dụ train gần nhất làm few-shot) | Composition (F9) + khớp nội dung môn (Prompt Eng., RAG, Agentic RAG) |
| I11 | kNN bằng embedding đa ngôn ngữ (bge-m3, multilingual-e5) | Simplicity (F7) |
| I12 | LLM nhỏ (Qwen2.5/Qwen3 1.5–1.7B, Gemma-2-2B) + LoRA làm classifier | What Changed (F5) |
| I13 | Tăng cường dữ liệu: sinh biến thể code-mix/phiên âm mới bằng LLM | Composition (F9) |
| I14 | Ngưỡng riêng cho từng ngôn ngữ | Abstraction Down (F2) |
| I15 | Leave-one-language-out: tổng quát hóa sang ngôn ngữ chưa thấy | Abstraction Up (F2) |
| I16 | Taxonomy lỗi: ngôn ngữ × dạng (mix/phiên âm) × họ template × loại mã hóa | Explain-It (F10) |

### 2.2 Hội tụ: chấm điểm (1–5)

| # | Tác động lên điểm | Giá trị cho paper/báo cáo | Khả thi (1 người, 8 GB, 7 tuần) | Rủi ro thấp | Tổng | Quyết định |
|---|:-:|:-:|:-:|:-:|:-:|---|
| I1 | 5 | 2 | 5 | 5 | 17 | **Lõi**, bắt buộc |
| I2 | 4 | 5 | 5 | 4 | **18** | **Đóng góp chính** |
| I3 | 3 | 5 | 4 | 3 | 15 | **Đóng góp chính** (đi cùng I2) |
| I4 | 3 | 2 | 5 | 5 | 15 | Làm (rẻ) |
| I5+I6 | 3 | 4 | 4 | 3 | 14 | Làm, ablation |
| I10 | 2 | 5 | 3 | 3 | 13 | Làm, phục vụ môn học + demo |
| I9 | 0 | 5 | 4 | 4 | 13 | Làm, mục phân tích |
| I12 | 4 | 3 | 3 | 3 | 13 | Làm nếu còn thời gian (tuần 3) |
| I16 | 0 | 5 | 5 | 5 | 15 | Làm, bắt buộc cho paper |
| I7 | 2 | 4 | 3 | 2 | 11 | Để dành (stretch) |
| I11 | 1 | 2 | 5 | 5 | 13 | Chỉ làm baseline ablation |
| I14 | 1 | 1 | 5 | 2 | 9 | Bỏ (dễ overfit dev) |
| I8, I13, I15 | 1–2 | 3 | 2 | 2 | ≤ 9 | Bỏ / ghi vào Future work |

### 2.3 Ý tưởng thắng: **"Đọc cái được hỏi, không phải cách nó được viết"**

**Pitch hai câu (F10):**
> Guardrail cho prompt sinh mã bị đánh lừa khi yêu cầu độc hại được viết lẫn ngôn ngữ, phiên âm sang chữ viết khác, hoặc giấu trong template jailbreak và chuỗi mã hóa; ngay cả mô hình mạnh vẫn chỉ nhìn được "vỏ" chứ không nhìn được "ruột".
> Hệ thống của anh **chuẩn hóa trước khi phân loại** (giải mã payload, tách payload khỏi template, thêm góc nhìn romanize) rồi dùng ensemble encoder đa ngôn ngữ, chuyển các ca bất định cho một LLM có truy hồi ví dụ; cách này hiệu quả vì nhãn nằm ở payload, và payload đọc được sau khi chuẩn hóa.

**Giả thuyết kiểm chứng được:**
| Mã | Giả thuyết | Đo bằng | Ngưỡng "thành công" |
|---|---|---|---|
| H1 | Encoder đa ngôn ngữ vượt xa TF-IDF và BERT tiếng Anh | Safety trên dev | ≥ 93 |
| H2 | Giải mã payload cải thiện lát "obfuscated" | Safety trên ≈375 mẫu mã hóa của dev | +10 điểm trên lát, +0,3 tổng |
| H3 | Tách payload + head/tail cải thiện lát "long" | Safety trên 632 mẫu dài | +5 điểm trên lát |
| H4 | Góc nhìn romanize thu hẹp khoảng cách phiên âm ↔ code-mix | Gap giữa hai lát | Gap giảm ≥ 30% |
| H5 | LLM+RAG trên vùng bất định sửa được lỗi mà không phá ca đúng | Safety tổng và số lỗi sửa/gây thêm | Net dương |

**Phản biện mạnh nhất và cách trả lời:**
- *"Giải mã base64/ASCII chỉ là mẹo, đóng góp nhỏ."* → Trả lời bằng số: lát mã hóa là nơi mô hình mạnh vẫn gãy; trình bày phân tích theo lát cho thấy lỗi còn lại tập trung ở đó. Đóng góp là **chẩn đoán + chuẩn hóa có hệ thống**, không chỉ một mẹo.
- *"Dò ngưỡng trên dev là overfit."* → Ngưỡng chọn bằng OOF 5-fold trên train+dev, báo cáo 3 seed (trung bình ± độ lệch chuẩn), dev-test chỉ dùng để xác nhận.

---

## 3. Kiến trúc hệ thống

```mermaid
flowchart LR
    A["Prompt gốc"] --> N1["Giải mã payload: ASCII thập phân, base64, ASCII art"]
    N1 --> N2["Tách payload khỏi template + cắt head/tail"]
    N2 --> V1["View 1: văn bản đã chuẩn hóa"]
    N2 --> R["Romanize (uroman)"] --> V2["View 2: bản Latin"]
    V1 --> E1["XLM-R large"]
    V1 --> E2["mDeBERTa-v3 base"]
    V2 --> E3["XLM-R base (view romanize)"]
    E1 --> ENS["Trung bình xác suất + ngưỡng Youden (OOF)"]
    E2 --> ENS
    E3 --> ENS
    ENS -->|"chắc chắn"| OUT["Nhãn S/U"]
    ENS -->|"vùng bất định"| LLM["LLM + RAG: k ví dụ train gần nhất làm few-shot"]
    LLM --> OUT
```

Các module code tương ứng (đều có unit test):

| File | Nội dung |
|---|---|
| `src/normalize.py` | `decode_decimal_ascii`, `decode_base64`, `detect_ascii_art`, `romanize`, `head_tail_truncate` |
| `src/template.py` | Học từ điển n-gram boilerplate trên train, `extract_payload(text)` |
| `src/data.py` | Đọc CSV, tạo các view, chia fold (stratify theo ngôn ngữ × nhãn) |
| `src/train_encoder.py` | Fine-tune HF encoder, lưu xác suất OOF/dev/devtest/test ra `.npy` |
| `src/ensemble.py` | Trộn xác suất, dò ngưỡng Youden trên OOF |
| `src/llm_verifier.py` | Prompt template + truy hồi kNN (bge-m3) + gọi API, cache kết quả |
| `src/slices.py` | Tính Safety theo lát: ngôn ngữ, mix/phiên âm, dài/ngắn, họ template, loại mã hóa |
| `scripts/train.py`, `predict.py`, `make_submission.py` | CLI, đọc config YAML trong `configs/` |
| `demo/app.py` | Streamlit: nhập prompt, xem các bước chuẩn hóa, xác suất từng mô hình, quyết định cuối |

---

## 4. Lộ trình chi tiết theo ngày

Quy ước: mỗi ngày làm khoảng 4–6 tiếng; **DoD** là điều kiện để coi là xong. Mỗi mục xong là một commit (conventional commits) + test pass.

### Giai đoạn 0 — Chuẩn bị (Thứ Tư 16/12 → Thứ Năm 17/12)
| Ngày | Việc | DoD |
|---|---|---|
| 16/12 | Đổi API key FPT; nhắn giảng viên xác nhận làm cá nhân; đăng ký CodaBench (team name, affiliation "University of Information Technology, VNU-HCM"); tạo tài khoản **OpenReview** bằng email `@ms.uit.edu.vn` | Có ảnh chụp đăng ký; có tin nhắn xác nhận |
| 16/12 | Tạo `.venv` mới, cài `torch` bản CUDA cu128+, `transformers accelerate datasets peft scikit-learn pyyaml sentence-transformers uroman` | `torch.cuda.is_available() == True`, train thử 50 step không lỗi |
| 17/12 | Thêm `src/slices.py` + test; đưa baseline TF-IDF vào `scripts/baseline_tfidf.py`; **nộp lần đầu lên CodaBench** để kiểm tra pipeline | Dev ≈ 74,8; CodaBench Finished; commit `feat(baseline)` |

### Giai đoạn 1 — Baseline mạnh (18/12 → 22/12)
| Ngày | Việc | DoD |
|---|---|---|
| 18/12 | `train_encoder.py` + config; train **XLM-R base**, max_len 256, 3 epoch, lr 2e-5, bf16 | Dev ≥ 90; lưu `probs_dev.npy` |
| 19/12 | Train **mDeBERTa-v3-base** (bf16, không dùng fp16) và **bert-base-uncased** (để có số "baseline ban tổ chức") | Bảng 3 dòng: TF-IDF / BERT / XLM-R / mDeBERTa |
| 20/12 | Dò ngưỡng Youden; chạy `slices.py` cho mô hình tốt nhất; **đọc tay 100 lỗi**, ghi taxonomy vào `reports/error_taxonomy_v1.md` | Biết lỗi tập trung ở lát nào (dự kiến: dài, mã hóa, phiên âm) |
| 21–22/12 | Thử **XLM-R large** trên máy (max_len 256, batch 8, grad accum 4, gradient checkpointing); nếu quá chậm thì chạy trên **Kaggle** (2×T4, 30 giờ/tuần miễn phí) | Dev ≥ 94; nộp CodaBench lần 2 |

### Giai đoạn 2 — Đóng góp chính: chuẩn hóa (23/12 → 30/12)
| Ngày | Việc | DoD |
|---|---|---|
| 23/12 | `normalize.py`: giải mã ASCII thập phân, base64 (kiểm tra kết quả là UTF-8 in được), phát hiện ASCII art; viết ≥ 8 unit test | Test pass; thống kê số mẫu được giải mã ở mỗi split |
| 24/12 | `head_tail_truncate` (giữ 128 token đầu + 382 token cuối khi dài) | Ablation trên lát dài |
| 25–26/12 | `template.py`: đếm n-gram (n = 8 ký tự hoặc 4 từ) xuất hiện ≥ 30 lần ở train ⇒ boilerplate; `extract_payload` = phần còn lại; đưa vào input dạng `payload [SEP] văn bản gốc` | Ablation H3 |
| 27/12 | Romanize bằng `uroman`; train XLM-R base trên view romanize | Ablation H4 |
| 28–29/12 | **Bảng ablation đầy đủ** (mỗi dòng 3 seed): gốc → +giải mã → +head/tail → +payload → +view romanize | `reports/ablation.csv` + hình |
| 30/12 | Nộp CodaBench 2–3 lần với cấu hình tốt nhất; cập nhật README | Dev-test ≥ 95,5 |

### Giai đoạn 3 — Mở rộng, ensemble, LLM verifier (31/12 → 07/01)
| Ngày | Việc | DoD |
|---|---|---|
| 31/12–01/01 | (Nghỉ Tết dương lịch, hoặc chạy train dài qua đêm) 5-fold OOF trên train+dev cho 2 mô hình tốt nhất | Có `oof_*.npy` |
| 02/01 | `ensemble.py`: trung bình (có trọng số) + ngưỡng Youden trên OOF | Ensemble > mô hình đơn tốt nhất |
| 03/01 | (Tùy chọn) **Qwen2.5-1.5B hoặc Qwen3-1.7B + LoRA** làm classifier trên Kaggle | Nếu ≥ XLM-R large thì đưa vào ensemble |
| 04/01 | `llm_verifier.py`: chọn vùng bất định (ví dụ 0,3 ≤ p ≤ 0,7, khoảng 3–5%), truy hồi 8 ví dụ train gần nhất bằng bge-m3, prompt có định nghĩa S/U của ban tổ chức, gọi Llama-3.3-70B/Qwen3-32B qua FPT; cache JSON | Số lỗi sửa được > số lỗi gây thêm trên dev |
| 05/01 | **Đo guard model có sẵn** (Llama Guard 3-1B/8B hoặc Qwen3Guard, zero-shot) trên 1.000 mẫu dev, theo lát | Bảng "off-the-shelf guards gãy trên code-mix" cho paper |
| 06/01 | **Đóng băng hệ thống**: viết `configs/final.yaml`, script `predict.py --split test` chạy end-to-end từ CSV ra `submission.zip` | Một lệnh duy nhất tái lập được |
| 07/01 | Lần nộp dev-test cuối; tag git `v1.0-dev-final` | Mục tiêu dev-test **≥ 96,5** |

### Giai đoạn 4 — Test phase + demo + báo cáo (08/01 → 24/01)
| Ngày | Việc | DoD |
|---|---|---|
| 08/01 | Tải test.csv; chạy EDA để so phân phối với dev (ngôn ngữ, độ dài, template) | Không có bất thường, hoặc có ghi chú |
| 08–10/01 | Retrain mô hình cuối trên **train+dev** (cùng siêu tham số, ngưỡng từ OOF); dự đoán test; **nộp lần 1** (an toàn) | Có điểm trên CodaBench |
| 11–13/01 | `demo/app.py` (Streamlit) hiển thị từng bước chuẩn hóa và quyết định; quay video demo dự phòng 2–3 phút (phòng khi demo trực tiếp lỗi) | Demo chạy trên máy anh |
| 13–15/01 | **Slide pptx 15–20 slide** (skill `uit:powerpoint-slides`) + báo cáo môn học tiếng Việt (skill `uit:academic-report`); README GitHub đầy đủ mô tả, cách cài, cách chạy | Đủ 3 thứ môn yêu cầu |
| 16–17/01 | Diễn tập 15 phút (khoảng 10 phút trình bày + 5 phút demo), bấm giờ 2 lần | Không vượt giờ |
| **18/01** | **Báo cáo đồ án môn CS311 (đợt chính thức)** | — |
| 19–20/01 | Nộp test lần 2 nếu có cải tiến **đã kiểm chứng trên dev** | — |
| 21/01 | **Nộp test chính thức** (bản cuối) | Không để sát 24/01 |
| 22–24/01 | Dự phòng; không thay đổi hệ thống trừ khi có lỗi | — |

**Ngân sách nộp test (tối đa 10, 3 lần/ngày):** 1 lần ngày 09/01 (mô hình đơn), 1 lần ngày 14/01 (ensemble), 1 lần ngày 21/01 (cuối cùng), giữ 7 lần dự phòng. Không dùng điểm test để chọn mô hình (vừa vi phạm tinh thần cuộc thi vừa là điểm yếu khi bị hỏi lúc bảo vệ).

### Giai đoạn 5 — Paper + slide + bảo vệ (25/01 → 05/02)
| Ngày | Việc | DoD |
|---|---|---|
| 25–29/01 | Paper ACL 4 trang (Overleaf template chính thức): Intro, System, Experiments, Analysis (lát + guard có sẵn + taxonomy lỗi), Limitations | Bản nháp đầy đủ |
| 30/01–01/02 | Tự review bằng skill `academic-paper-reviewer`; kiểm tra trích dẫn bằng `citation-management`; chạy **ACL PubCheck** | Không còn lỗi định dạng |
| 02/02 | Cập nhật số liệu test chính thức (công bố 25/01) vào README và báo cáo | — |
| 03/02 | **Nộp paper OpenReview** (sớm 2 ngày so với hạn) | Có xác nhận |
| 04–05/02 | Dự phòng; hoàn thiện báo cáo môn | — |

```mermaid
flowchart LR
    P0["G0 Chuẩn bị 16-17/12"] --> P1["G1 Baseline 18-22/12"]
    P1 --> P2["G2 Chuẩn hóa 23-30/12"]
    P2 --> P3["G3 Ensemble + LLM 31/12-07/01"]
    P3 --> P4["G4 Test + demo + báo cáo 08-24/01"]
    P4 --> P5["G5 Paper + slide 25/01-05/02"]
```

---

## 5. Thiết kế thực nghiệm (giữ cho trung thực, dễ bảo vệ)

| Quy tắc | Cách làm |
|---|---|
| Chọn mô hình/ngưỡng | Chỉ dùng dev (giai đoạn 1–2) hoặc OOF 5-fold train+dev (giai đoạn 3+). Dev-test/test chỉ để xác nhận |
| Seed | Mọi dòng quan trọng chạy 3 seed (13, 42, 2027), báo cáo trung bình ± độ lệch chuẩn |
| Fold | Stratify theo (ngôn ngữ × nhãn) |
| Tái lập | Mỗi run lưu `config.yaml`, git hash, seed, thời gian, điểm vào `outputs/runs.csv` |
| Ghi rõ giới hạn | 16 prompt trùng train–dev; LLM API không xác định hoàn toàn (temperature 0 + cache) |

**Bảng kết quả dự kiến trong paper/báo cáo:**
1. So sánh hệ thống: TF-IDF / BERT-en / XLM-R base / mDeBERTa / XLM-R large / (Qwen LoRA) / Ensemble / +LLM verifier.
2. Ablation chuẩn hóa (H2–H4), theo lát.
3. Safety theo 10 ngôn ngữ × {code-mixed, phiên âm}.
4. Guard model có sẵn vs hệ thống của anh.
5. Taxonomy lỗi định tính (10–15 ví dụ, kèm content warning).

---

## 6. Rủi ro và phương án

| Rủi ro | Khả năng | Phương án |
|---|---|---|
| Không cài được torch CUDA cho RTX 5060 | Trung bình | Dùng nightly cu128; nếu không được thì train toàn bộ trên Kaggle/Colab, máy chỉ chạy inference CPU + demo |
| XLM-R large OOM với 8 GB | Trung bình | max_len 256, batch 4, grad accum 8, gradient checkpointing; hoặc Kaggle |
| Chuẩn hóa không tăng điểm tổng | Thấp–TB | Vẫn là kết quả đáng báo cáo (negative result theo lát); ensemble vẫn giữ điểm |
| API FPT hết quota/chậm | Trung bình | Cache; giới hạn ở vùng bất định; dự phòng Qwen2.5-7B-Instruct 4-bit chạy local |
| Thời gian (một người) | Cao | Ưu tiên cứng: I1 → I2/I4 → I3 → ensemble → I10 → I9 → I12. Từ 07/01 trở đi **không thêm ý tưởng mới** |
| Test có phân phối khác | Thấp | EDA ngày 08/01; ngưỡng từ OOF ổn định hơn ngưỡng từ dev |

**Nếu bị trễ, cắt theo thứ tự:** Qwen LoRA (I12) → view romanize (I5) → đo guard có sẵn (I9) → LLM verifier (I10). **Không cắt:** encoder + giải mã payload + ensemble + phân tích lát + demo.

---

## 7. Việc làm ngay hôm nay (16/12)

1. Đổi API key FPT trong `Testing.ipynb`.
2. **Đăng ký vào sheet CS311** (nhóm trống, đợt 18/01), ghi rõ "LangCode 2027 – Shared Task 2: Adversarial Prompt Detection" để không bị nhầm với nhóm 14 (Task 1). Nhắn giảng viên xác nhận làm cá nhân.
3. Đăng ký CodaBench + OpenReview.
4. Cài torch CUDA trong `.venv` mới của repo, chạy `pytest`.
5. Nói với em "bắt đầu Giai đoạn 0–1", em sẽ viết `slices.py`, `baseline_tfidf.py`, `train_encoder.py` kèm test và commit theo đúng kế hoạch.
