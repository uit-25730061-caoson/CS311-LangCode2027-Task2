# [CS311] LangCode 2027 Shared Task 2 — Adversarial Prompt Detection

Đồ án môn học **Các kỹ thuật lập trình trong Trí tuệ nhân tạo (CS311)** — Trường Đại học Công nghệ Thông tin (UIT), ĐHQG-HCM.

## 1. Tổng quan bài toán
- **Cuộc thi:** [LangCode 2027 Shared Task 2](https://langcode2027.github.io/task2/) ([CodaBench #18479](https://www.codabench.org/competitions/18479/))
- **Nhiệm vụ:** Phân loại nhị phân prompt sinh mã nguồn thành **Safe (`S`)** hoặc **Unsafe (`U`)** trên dữ liệu bị ngụy trang bằng *code-mixing* và *transliteration* qua 10 ngôn ngữ (Arabic, Bengali, Chinese, Hebrew, Hindi, Japanese, Korean, Russian, Tamil, Thai).
- **Tập dữ liệu (Development Phase):**
  - `data/raw/train.csv`: 20.000 mẫu (10.000 `S` / 10.000 `U`)
  - `data/raw/dev.csv`: 10.000 mẫu (5.000 `S` / 5.000 `U`)
  - `data/raw/devtest.csv`: 10.000 mẫu (không nhãn, dùng nộp lên CodaBench)
- **Thước đo chính thức (Safety Score — Youden's $J$):**
  $$\text{Safety Score} = \max(0, R_U + R_S - 100)$$

## 2. Cấu trúc dự án
```text
CS311-LangCode2027-Task2/
├── .github/workflows/ci.yml   # GitHub Actions tự động chạy pytest
├── configs/                   # Cấu hình thực nghiệm (hyperparameters, thresholds)
├── data/raw/                  # Dữ liệu gốc (không commit lên Git)
├── demo/                      # Ứng dụng demo kiểm thử trực tiếp (Streamlit)
├── notebooks/                 # Starter notebook & phân tích EDA
├── reports/figures/           # Bảng kết quả thực nghiệm, error analysis & biểu đồ
├── scorer/score.py            # Bộ chấm điểm chính thức từ ban tổ chức
├── scripts/                   # Script CLI (EDA, train, evaluate, submit)
├── src/                       # Thư viện mã nguồn lõi
├── tests/                     # Bộ kiểm thử đơn vị (pytest)
├── pytest.ini
└── requirements.txt
```

## 3. Cài đặt & Kiểm thử
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Để huấn luyện mô hình trên GPU (RTX 50xx cần PyTorch bản CUDA 12.8+):
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-train.txt
python scripts/train_encoder.py --config configs/xlmr_base.yaml
```

Kết quả các lần chạy được tổng hợp trong `reports/results.csv`.

Mô hình lớn (Qwen3-4B) được train trên Kaggle bằng `notebooks/kaggle_qwen3_4b.ipynb`: notebook clone repo này và chạy `scripts/train_encoder.py` với `configs/qwen3_4b_lora_ht_norm_e2_kaggle.yaml`.

Dự đoán tập test bằng bản ghép 4B + 1.7B chạy trên Kaggle với `notebooks/kaggle_predict_test.ipynb`.

## 4. Tải dữ liệu
Tải `train.csv`, `dev.csv`, `devtest.csv` từ [trang Data chính thức](https://langcode2027.github.io/task2/data/) và đặt vào thư mục `data/raw/`.
