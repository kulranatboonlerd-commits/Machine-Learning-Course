# ระบบทำนายการยกเลิกบริการของลูกค้าโทรคมนาคมด้วย Decision Tree (`ML-03:Classification`)

โครงงานนี้จัดอยู่ในคลังงานแล็บเดียวกันกับ `ML-02: Clustering` (คนละชุดข้อมูลและคนละหัวข้อ) โดยนำชุดข้อมูล **Telco Customer Churn** (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) ...

---

## 1. วัตถุประสงค์ของโครงงาน
1. เพื่อศึกษาและเข้าใจหลักการทำงานของ **Decision Tree (`DecisionTreeClassifier`)** สำหรับงานจำแนกประเภทข้อมูล (Binary Classification)
2. เพื่อฝึกการจัดโครงสร้างโค้ดแบบ **โมดูลาร์** แยกไฟล์ตามหน้าที่ (`config.py`, `load_data.py`, `plot_data.py`, `train_model.py`, `run_proj.py`) ให้รันซ้ำได้ครบทั้งไปป์ไลน์ในคำสั่งเดียว
3. เพื่อจัดการปัญหาความไม่สมดุลของคลาสด้วย **`class_weight="balanced"`** และประเมินผลด้วย `Accuracy`, `Precision`, `Recall`, `F1-score` และ `Confusion Matrix`

---

## 2. ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูลต้นทาง** | `data_/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 แถว, 21 คอลัมน์) |
| **ตัวแปรเป้าหมาย (Target)** | `Churn` (`Yes` / `No` — Binary Classification) |
| **อัลกอริทึม** | `DecisionTreeClassifier` (scikit-learn) |
| **พารามิเตอร์หลัก** | `max_depth=4`, `min_samples_leaf=20`, `class_weight="balanced"` |
| **เหตุผลที่เลือกพารามิเตอร์** | จำกัดความลึก (`max_depth=4`) และขนาดใบ (`min_samples_leaf=20`) เพื่อลด Overfitting และให้อ่านกฎต้นไม้ได้ง่าย ส่วน `class_weight="balanced"` ช่วยเพิ่มความสามารถในการจับกลุ่มลูกค้าเสี่ยง Churn (`Recall`) |
| **ตัวชี้วัด** | `Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix` |

---

## 3. ผังการทำงานของระบบ

```mermaid
flowchart TD
    A["1. โหลดข้อมูล (load_data.py)<br/>WA_Fn-UseC_-Telco-Customer-Churn.csv<br/>7,043 แถว, 21 คอลัมน์"] --> B["สรุปข้อมูลเบื้องต้น<br/>result_csv/01_data_summary.csv"]
    B --> C["2. สำรวจข้อมูล EDA (plot_data.py)<br/>result_plot/01–04_*.png"]
    C --> D["3. ฝึกและประเมินโมเดล (train_model.py)<br/>DecisionTreeClassifier (balanced)"]
    D --> E["บันทึกโมเดล & กฎต้นไม้<br/>model/decision_tree_churn.joblib<br/>model/decision_tree_rules.txt"]
    D --> F["บันทึกเมตริก & กราฟประเมิน<br/>result_csv/03_*.csv, .txt<br/>result_plot/05–06_*.png"]
```

---

## 4. โครงสร้างไฟล์ในโปรเจกต์

```text
ML-03/
├── run_proj.py                                 # ตัวรันหลักครบทั้งไปป์ไลน์ตั้งแต่ต้นจนจบ
├── config.py                                   # พาธกลางและค่าพารามิเตอร์ของโมเดล
├── load_data.py                                # Step 1: โหลดข้อมูลและสร้างสรุปเบื้องต้น
├── plot_data.py                                # Step 2: วาดกราฟสำรวจข้อมูล (EDA) 4 ภาพ
├── train_model.py                              # Step 3: ฝึก Decision Tree, ประเมินผล, ส่งออกกฎและกราฟ
├── requirements.txt                            # ไลบรารี Python ที่จำเป็น
├── README.md                                   # สรุปวิธีการทดลอง ผลลัพธ์ และคู่มือใช้งาน
├── data_/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv    # ไฟล์ข้อมูลต้นทาง
├── model/
│   ├── decision_tree_churn.joblib              # โมเดลที่ฝึกเสร็จแล้ว
│   └── decision_tree_rules.txt                 # กฎการตัดสินใจ If-Else แบบข้อความ
├── result_csv/
│   ├── 01_data_summary.csv                     # สรุปข้อมูลเบื้องต้น
│   ├── 02_feature_columns.csv                  # รายชื่อฟีเจอร์ที่ใช้
│   ├── 03_classification_report.txt            # รายงานการจำแนกประเภทฉบับเต็ม
│   └── 03_dt_metrics.csv                       # สรุปค่า Accuracy / Precision / Recall / F1
└── result_plot/
    ├── 01_churn_distribution.png               # การกระจายตัวของคลาส Churn
    ├── 02_tenure_by_churn.png                  # ระยะเวลาการใช้งานเทียบกับ Churn
    ├── 03_monthly_charges_by_churn.png         # ค่าบริการรายเดือนเทียบกับ Churn
    ├── 04_contract_by_churn.png                # ประเภทสัญญาเทียบกับ Churn
    ├── 05_confusion_matrix.png                 # Confusion Matrix บนชุด Test
    └── 06_decision_tree.png                    # ภาพโครงสร้างต้นไม้ตัดสินใจ
```

| ไฟล์ / โฟลเดอร์ | คำอธิบายหน้าที่ |
| :--- | :--- |
| [`run_proj.py`](run_proj.py) | สคริปต์หลักสำหรับรันขั้นตอนทั้งหมดต่อเนื่องในคำสั่งเดียว |
| [`config.py`](config.py) | รวมค่าคงที่ พาธโฟลเดอร์ และ hyperparameter ของโมเดลไว้ที่เดียว |
| [`load_data.py`](load_data.py) | โหลดชุดข้อมูล CSV, ตรวจสอบรูปร่างข้อมูล `(7043, 21)`, และบันทึก `01_data_summary.csv` |
| [`plot_data.py`](plot_data.py) | สร้างกราฟสำรวจข้อมูล 4 ภาพลงใน `result_plot/` |
| [`train_model.py`](train_model.py) | ฝึก Decision Tree, คำนวณเมตริก, บันทึกโมเดล `.joblib`, กฎ `.txt` และกราฟประเมินผล |

---

## 5. การสำรวจข้อมูลเบื้องต้น (EDA)

| การกระจายตัวของ Churn | ระยะเวลาใช้งาน (`Tenure`) กับ Churn |
| :---: | :---: |
| <img src="result_plot/01_churn_distribution.png" width="420"> | <img src="result_plot/02_tenure_by_churn.png" width="420"> |
| **01 — Churn Distribution**<br/>แสดงสัดส่วนลูกค้าที่ยกเลิกบริการ (`Yes`) และยังคงอยู่ (`No`) เพื่อดูความไม่สมดุลของคลาสก่อนฝึกโมเดล | **02 — Tenure by Churn**<br/>เปรียบเทียบระยะเวลาการเป็นลูกค้าระหว่างกลุ่มที่ยกเลิกกับกลุ่มที่ยังอยู่ |

| ค่าบริการรายเดือน (`MonthlyCharges`) กับ Churn | ประเภทสัญญา (`Contract`) กับ Churn |
| :---: | :---: |
| <img src="result_plot/03_monthly_charges_by_churn.png" width="420"> | <img src="result_plot/04_contract_by_churn.png" width="420"> |
| **03 — Monthly Charges by Churn**<br/>เปรียบเทียบระดับค่าบริการรายเดือนของลูกค้าทั้งสองกลุ่ม | **04 — Contract Type by Churn**<br/>ดูแนวโน้มการยกเลิกบริการแยกตามประเภทสัญญา |

---

## 6. ผลการประเมินโมเดล

| โมเดล | Accuracy | Precision | Recall | F1-score | Max Depth | Min Samples Leaf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (`class_weight="balanced"`)** | **0.7346** | **0.5000** | **0.8209** | **0.6215** | 4 | 20 |

| Confusion Matrix | โครงสร้างต้นไม้ตัดสินใจ (Decision Tree) |
| :---: | :---: |
| <img src="result_plot/05_confusion_matrix.png" width="420"> | <img src="result_plot/06_decision_tree.png" width="420"> |
| **05 — Confusion Matrix**<br/>แสดงผลทำนายเทียบกับคลาสจริงบนชุด Test | **06 — Decision Tree (`max_depth=4`)**<br/>อ่านกติกาการแบ่งกิ่งแบบข้อความได้ที่ [`model/decision_tree_rules.txt`](model/decision_tree_rules.txt) |

---

## 7. อภิปรายผล ข้อจำกัด และแนวทางพัฒนาต่อ

1. **จุดเด่นของโมเดล:** การตั้ง `class_weight="balanced"` ทำให้โมเดลสามารถตรวจจับลูกค้าที่มีความเสี่ยงจะยกเลิกบริการได้สูงถึง **~82.09%** (`Recall = 0.8209`) เหมาะกับโจทย์ธุรกิจที่ต้องการไม่ให้พลาดลูกค้ากลุ่มเสี่ยง และโครงสร้างต้นไม้ความลึก 4 ชั้นช่วยให้ฝ่ายที่เกี่ยวข้องอ่านและตีความกฎได้ง่าย
2. **ข้อจำกัดที่พบ:** ค่า `Precision` อยู่ที่ **0.5000** (มี False Positive ค่อนข้างมาก) ซึ่งเป็นการแลกเปลี่ยนปกติเมื่อต้องการดัน `Recall` ให้สูงขึ้น
3. **แนวทางพัฒนาต่อ:** สามารถต่อยอดด้วยการทำ **Hyperparameter Tuning (`GridSearchCV`)**, เปรียบเทียบกับ **Random Forest / KNN / Logistic Regression**, หรือปรับค่า Threshold การทำนายเพื่อหาจุดสมดุลระหว่าง Precision และ Recall ที่ดีขึ้น

---

## 8. วิธีติดตั้งและรันใช้งาน (Windows)

```powershell
# 1. ติดตั้งไลบรารีที่จำเป็น
pip install -r requirements.txt

# 2. รันไปป์ไลน์ทั้งหมดในคำสั่งเดียว
python run_proj.py
```

---

## 9. แหล่งข้อมูลอ้างอิง
- ชุดข้อมูล **Telco Customer Churn** (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- หมายเหตุ: อยู่ในคลังงานแล็บเดียวกันกับ `ML-02: Clustering` แต่ใช้ชุดข้อมูลและบริบทคนละหัวข้อกัน
