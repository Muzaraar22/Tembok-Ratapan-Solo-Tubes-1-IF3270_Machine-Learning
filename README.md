# Tembok Ratapan Solo - Tubes 1 IF3270 Machine Learning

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

## Requirements
1. Python 3.10 atau lebih baru.
2. Pip (Python package manager).
3. Dependensi Python pada `requirements.txt`.

Install dependensi:

```bash
pip install -r requirements.txt
```

Catatan:
Notebook eksperimen memakai `pandas` dan `matplotlib`. Jika belum tersedia di environment, install manual:

```bash
pip install pandas matplotlib
```

## How to Run
### 1. Menjalankan test sederhana (XOR)
Jalankan implementasi `fast`:

```bash
python test/xor_fast.py
```

Jalankan implementasi `micrograd`:

```bash
python test/xor_micrograd.py
```

### 2. Menjalankan notebook eksperimen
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

