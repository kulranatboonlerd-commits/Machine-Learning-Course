# การจัดกลุ่มและวิเคราะห์สัญญาณคลื่นไฟฟ้าสมอง 32 ช่องสัญญาณ (32-Channel EEG Signal Clustering & Analysis)

โปรเจกต์นี้ประยุกต์ใช้การเรียนรู้ของเครื่องแบบไม่มีผู้สอน (**K-Means Clustering**) และการลดมิติข้อมูล (**PCA**) เพื่อวิเคราะห์และจัดกลุ่มสัญญาณคลื่นไฟฟ้าสมอง (EEG) แบบ 32 ช่องสัญญาณ จากชุดข้อมูล **DEAP Dataset (EEG Emotion Classification)** ขั้นตอนการทำงานครอบคลุมตั้งแต่การเตรียมข้อมูล การจัดการค่าผิดปกติ (Outliers) การประเมินประสิทธิภาพการจัดกลุ่มด้วยตัวชี้วัดหลายรูปแบบ ไปจนถึงการปรับจูนพารามิเตอร์และตัวปรับสเกลข้อมูล (Scalers) โดยผลลัพธ์เชิงตัวเลขทั้งหมดจะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลเป็นกราฟรูปภาพ `.png`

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
| **การแสดงผลภาพ (Visualization)** | ลดมิติด้วย PCA เหลือ 2 มิติ (`PC1` + `PC2` อธิบายความแปรปรวนรวมได้ **81.8%**) |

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
├── EEG-dataset/                # Local dataset directory (optional, auto-downloaded via kagglehub)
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

## การสำรวจข้อมูลและการเลือกจำนวนกลุ่มที่เหมาะสม (EDA & Optimal Cluster Selection)

<table align="center">
  <tr>
    <td align="center">
      <img src="figures/1_channel_boxplot.png" alt="32-Channel EEG Feature Distribution" width="100%">
      <br>
      <b>การกระจายตัวของสัญญาณ EEG (16 ช่องสัญญาณแรก)</b><br>
      <sub>พบค่าผิดปกติ (Outliers) กระจายตัวค่อนข้างสูงในหลายช่องสัญญาณ โดยเฉพาะช่อง CP5, AF3 และ T7</sub>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center">
      <img src="figures/2_elbow.png" alt="Elbow Method and Silhouette Score" width="100%">
      <br>
      <b>การหาจำนวนกลุ่มที่เหมาะสมด้วย Elbow Method และ Silhouette Score (k = 2–10)</b><br>
      <sub>จุดหักศอก (Elbow) อยู่ที่ k = 3 และมีค่า Silhouette สูงที่สุดที่ k = 3 (0.553) ก่อนจะลดลงอย่างชัดเจนเมื่อ k ≥ 4</sub>
    </td>
  </tr>
</table>

## ประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

| โมเดล (Model) | การปรับสเกล (Scaling) | Silhouette ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-Harabasz ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: |
| `KMeans_k2_Standard` | `StandardScaler` | 0.535 | 0.902 | 1,972 |
| `KMeans_k3_Standard` | `StandardScaler` | **0.553** | **0.805** | **2,421** |
| `KMeans_k3_Robust` *(ปรับจูนแล้ว)* | `RobustScaler` | **0.612** | **0.706** | **3,315** |

**สรุปผล:** การจัดกลุ่มด้วย `K-Means` ที่จำนวนกลุ่ม `k = 3` ให้ประสิทธิภาพดีกว่า `k = 2` ในทุกตัวชี้วัด และเมื่อเปลี่ยนจาก `StandardScaler` มาใช้ `RobustScaler` ช่วยเพิ่มคะแนน Silhouette จาก **0.553** ขึ้นเป็น **0.612**

<table align="center">
  <tr>
    <td align="center" width="55%">
      <img src="figures/3_cluster_pca.png" alt="K-Means PCA Projection" width="100%">
      <br>
      <b>การแสดงผลกลุ่มข้อมูลด้วย PCA (k = 3)</b><br>
      <sub>กลุ่มข้อมูลแยกออกจากกันตามแกน PC1 อย่างชัดเจน (PC1: 59.0%, PC2: 22.8%)</sub>
    </td>
    <td align="center" width="45%">
      <img src="figures/4_cluster_sizes.png" alt="Cluster Sizes" width="100%">
      <br>
      <b>สัดส่วนจำนวนข้อมูลในแต่ละกลุ่ม (k = 3)</b><br>
      <sub>Cluster 1 เป็นสภาวะพื้นฐานขนาดใหญ่ (~7,450 จุด) ส่วน Cluster 0 และ 2 เป็นกลุ่มแอมพลิจูดสูง</sub>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center">
      <img src="figures/5_cluster_heatmap_k3.png" alt="Channel Mean Heatmap" width="100%">
      <br>
      <b>ค่าเฉลี่ยสัญญาณของทั้ง 32 ช่องแยกตามกลุ่ม (k = 3)</b><br>
      <sub>Cluster 0 และ Cluster 2 มีรูปแบบการตอบสนองของขั้วไฟฟ้าตรงข้ามกันอย่างชัดเจน โดยเฉพาะช่อง FC2, CP6 และ PO4</sub>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center">
      <img src="figures/6_evaluation.png" alt="Evaluation Comparison" width="75%">
      <br>
      <b>เปรียบเทียบคะแนน Silhouette ระหว่าง k = 3 และ k = 2</b><br>
      <sub>โมเดล k = 3 ให้ความชัดเจนในการแบ่งแยกกลุ่มสูงกว่าโมเดล k = 2</sub>
    </td>
  </tr>
</table>

## การปรับจูนพารามิเตอร์ K-Means (Fine-Tuning K-Means Parameters)

| พารามิเตอร์ (Parameter) | ค่าที่ทดสอบ (Values Tested) | ผลกระทบต่อผลลัพธ์ (Effect on Result) |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | `RobustScaler` ให้คะแนน Silhouette สูงที่สุด (**0.6124**) และ Davies-Bouldin ต่ำที่สุด (**0.706**) ที่ `k = 3` |
| `n_clusters` (`k`) | `2, 3, 4, 5, 6` | `k = 3` เป็นจุดที่เหมาะสมที่สุดในทุก Scaler หาก $k \ge 4$ ประสิทธิภาพการแยกกลุ่มจะลดลงอย่างมาก |
| `random_state` | `0, 1, 7, 21, 42, 99` | มีความเสถียรสูงมากข้ามค่า Seed ต่างๆ (คะแนน Silhouette อยู่ที่ `0.61226` – `0.61240` ค่าความแปรปรวน < 0.0002) |
| `n_init` | `10` | การสุ่มจุดเริ่มต้น 10 ครั้งช่วยให้โมเดลลู่เข้าสู่คำตอบที่สม่ำเสมอในทุกรอบการรัน |

**ข้อสรุปจากการปรับจูน:** การจัดการค่าผิดปกติ (Outliers) ของสัญญาณ EEG ด้วย `RobustScaler` (ซึ่งปรับสเกลโดยอิงจากค่ามัธยฐานและช่วงควอไทล์) ช่วยให้แบ่งแยกกลุ่มสัญญาณได้ชัดเจนกว่าการใช้ Standard หรือ Min-Max Scaler อย่างมีนัยสำคัญ และยังคงความเสถียรสูงแม้เปลี่ยนค่า Random Seed

<table align="center">
  <tr>
    <td align="center">
      <img src="figures/7_tuning_scaler_k.png" alt="Tuning Scaler and k" width="100%">
      <br>
      <b>ผลกระทบของตัวปรับสเกล (Scaler) และจำนวนกลุ่ม k ต่อตัวชี้วัดทั้ง 3 รูปแบบ</b><br>
      <sub>RobustScaler (เส้นสีเขียว) ทำผลงานได้ดีที่สุดในทุกตัวชี้วัด: Silhouette สูงสุด, Davies-Bouldin ต่ำสุด และ Calinski-Harabasz สูงสุด</sub>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="figures/8_tuning_params.png" alt="Scaler Comparison at k=3" width="100%">
      <br>
      <b>เปรียบเทียบตัวปรับสเกลที่ k = 3</b><br>
      <sub>RobustScaler (0.612) > StandardScaler (0.553) > MinMaxScaler (0.503)</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/9_tuning_stability.png" alt="Seed Stability" width="100%">
      <br>
      <b>การทดสอบความเสถียรข้าม Random Seed</b><br>
      <sub>ค่า Silhouette คงที่ที่ ~0.6124 ในเกือบทุกค่า Seed</sub>
    </td>
  </tr>
</table>

## เทคโนโลยีที่ใช้ (Tech Stack)

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![KaggleHub](https://img.shields.io/badge/KaggleHub-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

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

การจัดกลุ่มด้วยอัลกอริทึม K-Means สามารถแบ่งสัญญาณคลื่นไฟฟ้าสมอง 32 ช่องสัญญาณจากชุดข้อมูล DEAP (`8,064` จุดเวลา) ออกเป็น 3 สภาวะการทำงานหลัก (`k = 3`) ได้แก่ กลุ่มสภาวะพื้นฐานขนาดใหญ่ (Cluster 1) และกลุ่มสภาวะการกระตุ้นที่มีแอมพลิจูดสูงและมีขั้วตรงข้ามกันอย่างชัดเจนในช่องสัญญาณ `FC2`, `CP6` และ `PO4` (Cluster 0 และ Cluster 2) นอกจากนี้ การประยุกต์ใช้ `RobustScaler` เพื่อลดผลกระทบจากค่าผิดปกติของสัญญาณ EEG ช่วยยกระดับคะแนน Silhouette ขึ้นเป็น **0.612** พร้อมความเสถียรสูงในทุกการทดสอบ
