[README.md](https://github.com/user-attachments/files/36016292/README.md)
# Chatbot Usada Taru Pramana: Model dan API

Chatbot tanya jawab tanaman obat tradisional Bali berdasarkan lontar Usada Taru Pramana.
Model klasifikasi **IndoBERT** (266 kelas jawaban) dijalankan sebagai **API FastAPI**, dilengkapi
**rule base** untuk sapaan dan **balasan fallback** untuk pertanyaan yang tidak dapat dijawab.

Alur penggunaan:

1. Siapkan model: **unduh model yang sudah dilatih** dari Google Drive, atau latih sendiri
   di notebook `chatbot_indobert.ipynb` (Google Colab).
2. Salin model ke folder `model_indobert/`.
3. Jalankan server API.
4. Uji melalui Postman, Swagger, atau halaman chat di browser.

**Link model (Google Drive):** [isi link folder model_indobert di sini]

---

## Struktur folder

```
chatbot_usada_api/
├── app.py                     # server API (FastAPI) dan pemanggilan model
├── rules.py                   # rule base sapaan dan daftar balasan fallback
├── requirements.txt           # library yang dibutuhkan API
├── model_indobert/            # ← isi dengan hasil training (langkah 1)
├── data/
│   ├── contoh_pertanyaan.json # 266 contoh pertanyaan, ditampilkan sebagai saran saat fallback
│   └── kosakata_domain.json   # kosakata dataset untuk mendeteksi pertanyaan di luar topik
├── static/index.html          # halaman chat sederhana
├── postman/
│   ├── Chatbot_Usada.postman_collection.json           # 32 request uji fungsional
│   ├── Chatbot_Usada.postman_environment.json          # alamat server
│   ├── Chatbot_Usada_Evaluasi.postman_collection.json  # evaluasi dengan data uji
│   └── data_uji.csv                                    # 626 kasus uji
└── tools/
    ├── buat_data.py           # membuat ulang isi folder data/ bila dataset berubah
    └── buat_data_uji.py       # membuat ulang postman/data_uji.csv dari test.csv
```

---

## 1. Menyiapkan model

Ada dua cara. Pilih **cara A** jika hanya ingin menjalankan API.

### Cara A: Unduh model yang sudah dilatih (tanpa training)

Model hasil training tersedia di Google Drive:

**[https://drive.google.com/drive/folders/1Jrz38H-go7hMqYwaeGxbZGsg8M4OJG2b?usp=drive_link]**

**Lewat browser**
1. Buka link di atas.
2. Klik nama folder `model_indobert` di bagian atas → **Download**. Google Drive akan
   mengemasnya menjadi file zip (ukuran sekitar 500 MB).
3. Ekstrak file zip tersebut, lalu salin **isinya** ke folder `chatbot_usada_api/model_indobert/`.

**Lewat terminal (opsional)**

```bash
pip install gdown
cd C:\chatbot_usada_api
gdown --folder "[isi link folder model_indobert di sini]" -O model_indobert
```

Setelah itu, lanjut ke [Menjalankan API](#3-menjalankan-api).

> Untuk pemilik model: agar link dapat diunduh orang lain, buka folder di Google Drive →
> **Share** → bagian **General access** ubah menjadi **Anyone with the link** (Viewer),
> lalu klik **Copy link** dan tempel di README ini.

### Cara B: Melatih model sendiri (notebook)

Model dilatih di **Google Colab** agar bisa memakai GPU.

1. Unggah `train.csv`, `valid.csv`, dan `test.csv` ke Google Drive di folder `MyDrive/Colab Notebooks`.
2. Buka `chatbot_indobert.ipynb` di Google Colab.
3. Aktifkan GPU melalui menu **Runtime → Change runtime type → T4 GPU**.
4. Pilih **Runtime → Run all**. Saat diminta, izinkan Colab mengakses Google Drive.
5. Notebook akan:
   - memasang library (`transformers`, `accelerate`),
   - melakukan preprocessing (case folding, cleaning, normalisasi kata tidak baku),
   - melakukan fine-tuning `indobenchmark/indobert-base-p1`,
   - mengevaluasi model pada data test,
   - menyimpan model ke `MyDrive/Chatbot Usada/model_indobert`.

Setelah selesai, folder `model_indobert` di Google Drive berisi:

```
model_indobert/
├── config.json
├── model.safetensors
├── tokenizer.json, tokenizer_config.json, vocab.txt, special_tokens_map.json
├── id2jawaban.json            # nomor kelas → teks jawaban
└── config_preprocessing.json  # max_len dan kamus normalisasi
```

---

## 2. Memindahkan model hasil training ke API

Langkah ini hanya untuk **cara B**. Jika memakai cara A, langkah ini sudah selesai.

1. Di Google Drive, klik kanan folder `Chatbot Usada/model_indobert` → **Download**.
2. Ekstrak file zip hasil unduhan.
3. Salin **isi** folder tersebut ke folder `chatbot_usada_api/model_indobert/`.

Pastikan file seperti `config.json` dan `model.safetensors` berada langsung di dalam
`model_indobert/`, bukan di subfolder seperti `model_indobert/model_indobert/`.
File `TARUH_MODEL_DI_SINI.txt` boleh dihapus.

---

## 3. Menjalankan API

### Kebutuhan
- Python 3.10 atau lebih baru
- RAM sekitar 2 GB untuk memuat model
- GPU tidak wajib; API berjalan di CPU

### Instalasi (cukup sekali)
Buka Command Prompt / terminal di folder proyek:

```bash
cd C:\chatbot_usada_api
pip install -r requirements.txt
```

### Menyalakan server

```bash
uvicorn app:app --port 8000
```

Memuat model membutuhkan sekitar 10–60 detik. Server siap jika muncul:

```
[OK] Data pendukung: 266 contoh pertanyaan | 1903 kosakata
[OK] Model dimuat dari ...\model_indobert | 266 kelas | max_len 24 | device cpu
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Biarkan jendela terminal ini tetap terbuka. Untuk mematikan server, tekan **Ctrl + C**.

> Opsi `--reload` (`uvicorn app:app --reload --port 8000`) membuat server memuat ulang kode
> secara otomatis setiap kali file diubah. Gunakan saat mengedit kode, bukan saat demo.

### Mencoba API
| Cara | Alamat |
|---|---|
| Halaman chat | http://127.0.0.1:8000 |
| Swagger (uji API di browser) | http://127.0.0.1:8000/docs |
| Status server dan model | http://127.0.0.1:8000/api/health |

Jika folder model belum diisi, server tetap berjalan: rule base sapaan berfungsi, dan
pertanyaan lain dibalas fallback. `/api/health` akan menampilkan `"model_dimuat": false`.

---

## 4. Menguji dengan Postman

Gunakan **Postman Desktop**. Postman versi web memakai Cloud Agent yang tidak dapat
mengakses `127.0.0.1`.

### Request manual
1. Klik **New → HTTP Request**.
2. Pilih method **POST** dan isi URL `http://127.0.0.1:8000/api/chat`.
3. Buka tab **Body → raw → JSON**, lalu isi:
   ```json
   { "pesan": "selamat pagi, apa khasiat kayu santen?" }
   ```
4. Klik **Send**. Jawaban tampil di bagian Response.

### Koleksi siap pakai
1. Klik **Import**, lalu pilih `Chatbot_Usada.postman_collection.json` dan
   `Chatbot_Usada.postman_environment.json` dari folder `postman/`.
2. Pilih environment **Chatbot Usada - Lokal** di kanan atas.
3. Klik kanan koleksi → **Run collection** → **Run** untuk menjalankan 32 request sekaligus.

### Evaluasi dengan 626 kasus uji
1. Import `Chatbot_Usada_Evaluasi.postman_collection.json`.
2. Klik kanan koleksi → **Run collection**.
3. Pada bagian **Data**, klik **Select File** dan pilih `postman/data_uji.csv`.
4. Klik **Run**. Setiap iterasi menguji satu kasus; nama test diawali kategorinya
   (`[model]`, `[sapaan+model]`, `[rule_base]`, `[luar_topik]`).

| Kategori | Jumlah | Dianggap lulus bila |
|---|---|---|
| `model` | 532 | dijawab model dengan jawaban yang sesuai dataset |
| `sapaan+model` | 30 | sapaan dibalas rule dan pertanyaan dijawab model dengan benar |
| `rule_base` | 34 | dibalas rule base dengan intent yang benar |
| `luar_topik` | 30 | dibalas fallback |

---

## Endpoint API

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/api/health` | Status server dan model |
| POST | `/api/chat` | Mengirim satu pesan (`pesan`, opsional `session_id`, `top_k` 1–5) |
| POST | `/api/chat/batch` | Mengirim beberapa pesan sekaligus (`daftar_pesan`) |
| GET | `/api/rules` | Daftar rule base beserta pola dan balasannya |
| GET | `/api/fallback` | Daftar balasan fallback |
| GET | `/api/contoh-pertanyaan?n=5` | Contoh pertanyaan acak |
| GET | `/api/jawaban` | Seluruh kelas jawaban model |

Contoh respons `POST /api/chat`:

```json
{
  "status": "sukses",
  "data": {
    "pertanyaan": "Halo, apa khasiat kayu santen?",
    "jawaban": "Halo juga! Kayu santen berkhasiat untuk meredakan sakit maag.",
    "sumber": "rule_base+model",
    "intent": "sapaan",
    "confidence": 0.98,
    "waktu_proses_ms": 35.2
  }
}
```

| Nilai `sumber` | Arti |
|---|---|
| `rule_base` | Dijawab rule base (sapaan, identitas, kemampuan, terima kasih, pujian) |
| `model` | Dijawab model IndoBERT |
| `rule_base+model` | Sapaan dibalas rule, pertanyaannya dijawab model |
| `fallback` | Tidak dapat dijawab; disertai `alasan_fallback` dan `saran_pertanyaan` |

---

## Cara API menjawab pesan

1. **Rule base.** Pesan yang hanya berisi sapaan, pertanyaan identitas, pertanyaan kemampuan,
   ucapan terima kasih, atau pujian langsung dibalas. Balasan sapaan mengikuti kata pengguna
   ("selamat malam" → "Selamat malam juga!"). Jika sapaan diikuti pertanyaan, sisa kalimat
   diteruskan ke model.
2. **Preprocessing.** Sama seperti di notebook: case folding, cleaning (hanya huruf a–z),
   normalisasi kata tidak baku, dan tokenisasi IndoBERT.
3. **Cek di luar topik.** Jika kurang dari 50% kata penting pertanyaan terdapat dalam
   `data/kosakata_domain.json`, pesan langsung dibalas fallback.
4. **Model.** IndoBERT memilih jawaban dengan confidence tertinggi. Jawaban diberikan jika
   confidence ≥ 0,8; jika tidak, pesan dibalas fallback.
5. **Fallback.** Satu dari 22 balasan dipilih acak (tidak berulang berturut-turut untuk
   `session_id` yang sama), disertai tiga contoh pertanyaan.

Rule base dan balasan fallback dapat diubah di `rules.py`.

---

## Pengaturan opsional

| Variabel lingkungan | Default | Fungsi |
|---|---|---|
| `MODEL_DIR` | `./model_indobert` | Lokasi folder model |
| `DATA_DIR` | `./data` | Lokasi `contoh_pertanyaan.json` dan `kosakata_domain.json` |
| `BATAS_YAKIN` | `0.8` | Batas confidence minimal jawaban model |
| `RASIO_KOSAKATA` | `0.5` | Proporsi minimal kata yang dikenal; `0` untuk menonaktifkan cek di luar topik |

Contoh di Windows:

```bash
set BATAS_YAKIN=0.7
uvicorn app:app --port 8000
```

Jika dataset berubah, buat ulang data pendukung dan data uji:

```bash
python tools/buat_data.py "C:/lokasi/folder/dataset"
python tools/buat_data_uji.py "C:/lokasi/folder/dataset/test.csv"
```

---

## Mengatasi masalah

| Masalah | Penyebab dan solusi |
|---|---|
| `'uvicorn' is not recognized` | Jalankan `python -m uvicorn app:app --port 8000` |
| Lama di `Waiting for application startup` | Normal saat model dimuat (10–60 detik, bisa lebih lama pada percobaan pertama) |
| `"model_dimuat": false` | Folder `model_indobert/` kosong atau isinya berada di subfolder |
| `Jumlah kelas model ... tidak sama ...` | `id2jawaban.json` bukan pasangan dari model yang disalin; salin ulang seluruh isi folder model |
| Postman: `ECONNREFUSED` / `Could not send request` | Server belum berjalan atau terminalnya tertutup |
| Postman: `Cannot send requests to reserved address` | Masih memakai Postman web; gunakan Postman Desktop |
| Postman: `{{base_url}}` tidak dikenali | Environment **Chatbot Usada - Lokal** belum dipilih |
| Port 8000 sudah dipakai | Jalankan dengan `--port 8001` dan ubah `base_url` di environment Postman |
