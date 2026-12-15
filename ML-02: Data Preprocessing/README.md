# การจัดกลุ่มและวิเคราะห์สัญญาณคลื่นไฟฟ้าสมอง 32 ช่องสัญญาณ (32-Channel EEG Signal Clustering & Analysis)

โปรเจกต์นี้ประยุกต์ใช้การเรียนรู้ของเครื่องแบบไม่มีผู้สอน (**K-Means Clustering**) และการลดมิติข้อมูล (**PCA**) เพื่อวิเคราะห์และจัดกลุ่มสัญญาณคลื่นไฟฟ้าสมอง (EEG) แบบ 32 ช่องสัญญาณ จากชุดข้อมูล **DEAP Dataset (EEG Emotion Classification)** ขั้นตอนการทำงานครอบคลุมตั้งแต่การเตรียมข้อมูล การจัดการค่าผิดปกติ (Outliers) การประเมินประสิทธิภาพการจัดกลุ่มด้วยตัวชี้วัดหลายรูปแบบ ไปจนถึงการปรับจูนพารามิเตอร์และตัวปรับสเกลข้อมูล (Scalers) โดยผลลัพธ์เชิงตัวเลขทั้งหมดจะถูกบันทึกเป็นไฟล์ `.csv` และกราฟวิเคราะห์ `.png`

## ข้อมูลและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| หัวข้อ (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | [EEG Dataset / DEAP Emotion Classification (Kaggle - `samnikolas/eeg-dataset`)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) |
| **ไฟล์ข้อมูล (Source File)** | `features_raw.csv` (ขนาด 4.9 MB) สกัดสัญญาณ EEG จากการทดลองรับชมมิวสิกวิดีโอเพื่อประเมินอารมณ์ (Arousal, Valence, Dominance) |
| **ขนาดข้อมูล (Samples)** | **8,064 ตัวอย่าง (Time-series samples)** ความยาว 63 วินาที ที่อัตราการสุ่มสัญญาณ (Sampling rate) **128 Hz** |
| **ช่องสัญญาณ (Features)** | ขั้วไฟฟ้า EEG 32 ช่อง (ตามมาตรฐานสากล 10-20 System): `Fp1`, `AF3`, `F3`, `F7`, `FC5`, `FC1`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Oz`, `Pz`, `Fp2`, `AF4`, `Fz`, `F4`, `F8`, `FC6`, `FC2`, `Cz`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2` |
| **การเตรียมข้อมูล (Preprocessing)** | ลบคอลัมน์เกิน (`Unnamed: 32`), แปลงข้อมูลเป็นตัวเลข และเติมค่าที่หายไปด้วยค่ามัธยฐาน (Median Imputation) |
| **การปรับสเกลพื้นฐาน (Baseline Scaling)** | `StandardScaler` (ค่าเฉลี่ย $0$, ส่วนเบี่ยงเบนมาตรฐาน $1$) |
| **อัลกอริทึม (Algorithm)** | `K-Means`, `n_init=10`, `random_state=42` |
| **โมเดลที่ทดสอบ (Models)** | `k = 3` (โมเดลหลักในการจัดกลุ่ม) และ `k = 2` (โมเดลทางเลือกสำหรับเปรียบเทียบ) |
| **การเลือกจำนวนกลุ่ม $k$ (Choosing k)** | วิธี Elbow Method (Inertia) ร่วมกับค่า Silhouette, Davies-Bouldin และ Calinski-Harabasz (`k = 2–10`) |
| **การลดมิติข้อมูล (Dimensionality Reduction)** | ลดมิติด้วย PCA เหลือ 2 มิติ (`PC1` + `PC2` อธิบายความแปรปรวนรวมได้ **81.8%**) |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02: Data Preprocessing/
├── k_cluster_run.py            # Runs the whole project pipeline (Steps 1–6)
├── all_in_one.py               # Standalone single-file pipeline script
├── load_data.py                # Step 1: Load raw EEG dataset -> results/eeg_raw.csv
├── preprocess.py               # Step 2: Clean & scale features -> results/eeg_features.csv
├── k_mean.py                   # Step 3: Elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py               # Step 4: Evaluate metrics -> results/evaluation.csv
├── tune_kmeans.py              # Step 5: Fine-tune scalers & k -> results/tuning_*.csv
├── plot_result.py              # Step 6: Generate plots -> figures/*.png
├── requirements.txt            # Python packages
├── README.md                   # Project documentation
├── results/                    # All output .csv files
└── figures/                    # All output .png figures
    ├── 1_channel_boxplot.png
    ├── 2_elbow.png
    ├── 3_cluster_pca.png
    ├── 4_cluster_sizes.png
    ├── 5_cluster_heatmap_k3.png
    ├── 6_evaluation.png
    ├── 7_tuning_scaler_k.png
    ├── 8_tuning_params.png
    └── 9_tuning_stability.png
```

## ผลการวิเคราะห์และการสำรวจข้อมูล (Key Findings & Analysis)

* **การกระจายตัวของสัญญาณ (Feature Distribution):** ข้อมูลสัญญาณ EEG ในหลายช่องสัญญาณมีค่าผิดปกติ (Outliers) กระจายตัวค่อนข้างสูง โดยเฉพาะช่อง `CP5`, `AF3` และ `T7` ซึ่งส่งผลโดยตรงต่อการเลือกวิธีการปรับสเกลข้อมูล
* **จำนวนกลุ่มที่เหมาะสม (Optimal Cluster Selection):** จากการทดสอบค่า $k = 2$ ถึง $10$ พบจุดหักศอก (Elbow) ที่ $k = 3$ และมีค่า Silhouette สูงที่สุดที่ $k = 3$ (**0.553**) ก่อนที่ประสิทธิภาพจะลดลงอย่างชัดเจนเมื่อ $k \ge 4$
* **ลักษณะของกลุ่มข้อมูล ($k = 3$):**
  * **Cluster 1 (กลุ่มสภาวะพื้นฐาน):** มีขนาดใหญ่ที่สุด (~7,450 ตัวอย่าง) แทนช่วงสัญญาณที่มีค่าแอมพลิจูดใกล้เคียงค่าเฉลี่ยปกติ
  * **Cluster 0 และ Cluster 2 (กลุ่มสภาวะกระตุ้น):** มีขนาดกลุ่มละประมาณ 300 ตัวอย่าง แยกตัวออกจากกลุ่มหลักตามแนวแกน `PC1` อย่างชัดเจน และมีรูปแบบการตอบสนองของขั้วไฟฟ้าตรงข้ามกันในช่องสัญญาณ `FC2`, `CP6` และ `PO4`

## ประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

| โมเดล (Model) | การปรับสเกล (Scaling) | Silhouette ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-Harabasz ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: |
| `KMeans_k2_Standard` | `StandardScaler` | 0.535 | 0.902 | 1,972 |
| `KMeans_k3_Standard` | `StandardScaler` | **0.553** | **0.805** | **2,421** |
| `KMeans_k3_Robust` *(ปรับจูนแล้ว)* | `RobustScaler` | **0.612** | **0.706** | **3,315** |

**สรุปผล:** การจัดกลุ่มด้วย `K-Means` ที่จำนวนกลุ่ม `k = 3` ให้ประสิทธิภาพดีกว่า `k = 2` ในทุกตัวชี้วัด และเมื่อเปลี่ยนจาก `StandardScaler` มาใช้ `RobustScaler` ช่วยเพิ่มคะแนน Silhouette จาก **0.553** ขึ้นเป็น **0.612**

## การปรับจูนพารามิเตอร์ K-Means (Fine-Tuning K-Means Parameters)

| พารามิเตอร์ (Parameter) | ค่าที่ทดสอบ (Values Tested) | ผลกระทบต่อผลลัพธ์ (Effect on Result) |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | `RobustScaler` ให้คะแนน Silhouette สูงที่สุด (**0.6124**) และ Davies-Bouldin ต่ำที่สุด (**0.706**) ที่ `k = 3` |
| `n_clusters` (`k`) | `2, 3, 4, 5, 6` | `k = 3` เป็นจุดที่เหมาะสมที่สุดในทุก Scaler หาก $k \ge 4$ ประสิทธิภาพการแยกกลุ่มจะลดลงอย่างมาก |
| `random_state` | `0, 1, 7, 21, 42, 99` | มีความเสถียรสูงมากข้ามค่า Seed ต่างๆ (คะแนน Silhouette อยู่ที่ `0.61226` – `0.61240` ค่าความแปรปรวน < 0.0002) |
| `n_init` | `10` | การสุ่มจุดเริ่มต้น 10 ครั้งช่วยให้โมเดลลู่เข้าสู่คำตอบที่สม่ำเสมอในทุกรอบการรัน |

**ข้อสรุปจากการปรับจูน:** การจัดการค่าผิดปกติ (Outliers) ของสัญญาณ EEG ด้วย `RobustScaler` (ซึ่งปรับสเกลโดยอิงจากค่ามัธยฐานและช่วงควอไทล์) ช่วยให้แบ่งแยกกลุ่มสัญญาณได้ชัดเจนกว่าการใช้ Standard หรือ Min-Max Scaler อย่างมีนัยสำคัญ และยังคงความเสถียรสูงแม้เปลี่ยนค่า Random Seed

## เทคโนโลยีที่ใช้ (Tech Stack)

| เครื่องมือ / ไลบรารี (Tool / Library) | หน้าที่การใช้งานในโปรเจกต์ (Role in Project) |
| :--- | :--- |
| **Python 3.10** | ภาษาหลักที่ใช้ในการพัฒนาสคริปต์ประมวลผลทั้งหมด |
| **NumPy** | การคำนวณทางคณิตศาสตร์และจัดการข้อมูลอาร์เรย์หลายมิติ |
| **Pandas** | การโหลดข้อมูล `.csv`, ทำความสะอาดข้อมูล (Data Cleaning), เติมค่าว่าง และสรุปค่าสถิติ |
| **Scikit-Learn** | การปรับสเกล (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), โมเดล `KMeans`, ลดมิติ `PCA` และตัวชี้วัดผล (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`) |
| **Matplotlib** | การสร้างกราฟวิเคราะห์ข้อมูลและบันทึกเป็นไฟล์รูปภาพ `.png` ทั้ง 9 รูป |
| **KaggleHub** | การดาวน์โหลดชุดข้อมูล `samnikolas/eeg-dataset` โดยอัตโนมัติจาก Kaggle |

## Installation on Windows

Run the following PowerShell commands from the project root. Use **64-bit Python 3.10**.

### 1. Set Up

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download `features_raw.csv` from [Kaggle (`samnikolas/eeg-dataset`)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) and put it here (or leave empty to auto-download via `kagglehub`):

```text
EEG-dataset/features_raw.csv
```

### 4. Run

```powershell
# Run modular pipeline
.\.venv\Scripts\python.exe k_cluster_run.py

# Or run standalone script
.\.venv\Scripts\python.exe all_in_one.py
```

## สรุปผลภาพรวม (Summary)

การจัดกลุ่มด้วยอัลกอริทึม K-Means สามารถแบ่งสัญญาณคลื่นไฟฟ้าสมอง 32 ช่องสัญญาณจากชุดข้อมูล DEAP (`8,064` จุดเวลา) ออกเป็น 3 สภาวะการทำงานหลัก (`k = 3`) ได้แก่ กลุ่มสภาวะพื้นฐานขนาดใหญ่ (Cluster 1) และกลุ่มสภาวะการกระตุ้นที่มีแอมพลิจูดสูงและมีขั้วตรงข้ามกันอย่างชัดเจนในช่องสัญญาณ `FC2`, `CP6` และ `PO4` (Cluster 0 และ 2) โดยการใช้ `RobustScaler` ร่วมกับ $k = 3$ ให้ประสิทธิภาพการจัดกลุ่มดีที่สุดด้วยคะแนน Silhouette สูงถึง **0.6124** และมีความเสถียรสูงในทุกการทดสอบ
