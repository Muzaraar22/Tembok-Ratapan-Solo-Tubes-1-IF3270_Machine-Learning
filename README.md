# Tembok Ratapan Solo - Tubes 1 IF3270 Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

## Overview
Tugas Besar I pada kuliah IF3270 Pembelajaran Mesin agar peserta kuliah mendapatkan wawasan tentang bagaimana cara mengimplementasikan Feedforward Neural Network (FFNN). Pada tugas ini, peserta kuliah ditugaskan untuk mengimplementasikan FFNN from scratch.

Proyek ini berisi dua pendekatan implementasi:
1. `fast`: implementasi FFNN berbasis NumPy.
2. `micrograd`: implementasi FFNN dengan automatic differentiation berbasis `Node`.

```text
.
|-- README.md
|-- requirements.txt
|-- data/
|   `-- datasetml_2026.csv
|-- docs/
|   `-- IF3270_Tubes 1_TembokRatapanSolo.pdf
|-- hyperparameter/
|   `-- fast/
|       |-- data.py
|       |-- hyperparameter.py
|       |-- modeling.py
|       `-- training.py
|-- notebooks/
|   `-- fast/
|       |-- uji_aktivasi.ipynb
|       |-- uji_learning_rate.ipynb
|       |-- uji_model.ipynb
|       |-- uji_optimizer.ipynb
|       |-- uji_regularisasi.ipynb
|       |-- uji_save_load.ipynb
|       |-- uji_softmax.ipynb
|       |-- uji_weight_init.ipynb
|       `-- uji_width_depth.ipynb
|-- src/
|   |-- fast/
|   |   |-- activations.py
|   |   |-- layers.py
|   |   |-- losses.py
|   |   |-- models.py
|   |   `-- optimizers.py
|   `-- micrograd/
|       |-- activations.py
|       |-- functions.py
|       |-- layers.py
|       |-- losses.py
|       |-- models.py
|       |-- node.py
|       `-- optimizers.py
`-- test/
	|-- xor_fast.py
	`-- xor_micrograd.py
```

## Instalasi & Setup Environment
Pastikan Anda memiliki Python 3.10 atau lebih baru dan `pip` terinstall. Sangat disarankan untuk menggunakan **Virtual Environment (`venv`)** agar dependensi proyek ini terisolasi dengan baik.

1. **Buat Virtual Environment:**
   Buka terminal di direktori *root* proyek ini, lalu jalankan:
   ```bash
   python -m venv venv
   ```

2. **Aktivasi Virtual Environment:**
   * **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   * **Mac/Linux:**
     ```bash
     source venv/bin/activate
     ```
   *(Jika berhasil, akan muncul tulisan `(venv)` di awal baris terminal Anda).*

3. **Install Dependensi:**
   Setelah `venv` aktif, install semua *library* yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```

**Catatan Tambahan:**
Notebook eksperimen memakai `pandas` dan `matplotlib`. Jika belum tersedia di dalam `requirements.txt`, Anda dapat menginstallnya secara manual di dalam `venv`:
```bash
pip install pandas matplotlib
```

## How to Use and Run

### 1. Cara Penggunaan (API Usage)
Framework ini dirancang dengan struktur Object-Oriented yang mirip dengan Keras/TensorFlow. Berikut adalah contoh sintaks dasar untuk membangun, melakukan kompilasi, dan melatih model menggunakan implementasi `fast`:

```
import numpy as np
from src.fast.models import Sequential
from src.fast.layers import Dense
from src.fast.activations import ReLU, Sigmoid
from src.fast.losses import MeanSquaredError
from src.fast.optimizers import SGD

# 1. Inisialisasi Model
model = Sequential()

# 2. Tambahkan Layer (Architecture Builder)
model.add(Dense(input_size=2, output_size=4))
model.add(ReLU())
model.add(Dense(input_size=4, output_size=1))
model.add(Sigmoid())

# 3. Compile Model (Tentukan Loss & Optimizer)
model.compile(
    loss=MeanSquaredError(), 
    optimizer=SGD(learning_rate=0.1)
)

# 4. Training Loop
# X_train shape: (batch_size, input_features)
# y_train shape: (batch_size, output_features)
model.fit(X_train, y_train, epochs=1000)

# 5. Prediksi / Forward Pass
predictions = model.forward(X_test)
```
### 2. Menjalankan test sederhana (XOR)
Jalankan implementasi `fast`:

```bash
python test/xor_fast.py
```

Jalankan implementasi `micrograd`:

```bash
python test/xor_micrograd.py
```

### 3. Menjalankan notebook eksperimen
1. Buka folder project di VS Code.
2. Buka salah satu notebook di `notebooks/fast/`.
3. Pilih kernel Python yang sesuai.
4. Jalankan cell dari atas ke bawah.

Notebook yang tersedia antara lain:
1. `notebooks/fast/uji_aktivasi.ipynb`
2. `notebooks/fast/uji_learning_rate.ipynb`
3. `notebooks/fast/uji_optimizer.ipynb`
4. `notebooks/fast/uji_regularisasi.ipynb`
5. `notebooks/fast/uji_weight_init.ipynb`
6. `notebooks/fast/uji_width_depth.ipynb`

## Informasi Mahasiswa
1. 13523067 - Benedict Presley
2. 13523086 - Bob Kunanda
3. 13523104 - M Zahran Ramadhan

