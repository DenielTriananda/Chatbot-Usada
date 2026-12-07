# API Chatbot Usada Taru Pramana

Interface model chatbot berbasis **API (FastAPI)** yang diuji dengan **Postman**.
Model yang dipakai adalah **IndoBERT** (notebook terbaru: 266 kelas jawaban, akurasi test 96,62%, F1 macro 96,29%),
ditambah **rule base sapaan** dan **banyak variasi balasan fallback** bila pertanyaan tidak ditemukan.

## Struktur folder

```
chatbot_usada_api/
├── app.py                     # server API (FastAPI) + pemanggilan model IndoBERT
├── rules.py                   # rule base sapaan + 22 balasan fallback
├── requirements.txt
├── static/index.html          # halaman chat sederhana (opsional, buka http://127.0.0.1:8000)
├── postman/
│   ├── Chatbot_Usada.postman_collection.json
│   └── Chatbot_Usada.postman_environment.json
├── data/
│   ├── contoh_pertanyaan.json # 266 contoh pertanyaan (saran saat fallback)
│   └── kosakata_domain.json   # 1903 kata dari dataset (deteksi pertanyaan di luar topik)
├── tools/buat_data.py         # membuat ulang kedua file data/ bila dataset berubah
└── model_indobert/            # ← TARUH HASIL TRAINING DI SINI (langkah 1)
```

## Cara menjalankan

**1. Siapkan model.** Jalankan notebook `chatbot_indobert.ipynb` sampai cell terakhir (menyimpan model).
Model tersimpan di Google Drive: `MyDrive/Chatbot Usada/model_indobert`.
Unduh folder itu dari Google Drive (klik kanan → Download), ekstrak, lalu salin **isinya** ke folder `model_indobert/`:

```
model_indobert/
├── config.json
├── model.safetensors
├── tokenizer.json, tokenizer_config.json (dan/atau vocab.txt, special_tokens_map.json)
├── id2jawaban.json            # nomor kelas -> teks jawaban
└── config_preprocessing.json  # max_len + kamus normalisasi
```
(Format lama `labels.json` + `pengaturan.json` juga masih didukung.)

**2. Data pendukung (sudah tersedia).** Folder `data/` berisi dua file JSON yang dibuat dari kolom
**Pertanyaan** dan **Jawaban** dataset (kolom Konteks tidak dipakai). Dataset tidak dipakai untuk melatih ulang.
- `contoh_pertanyaan.json`: 1 contoh pertanyaan untuk setiap jawaban, ditampilkan sebagai saran saat fallback.
- `kosakata_domain.json`: daftar kata dari dataset; pertanyaan yang kurang dari 50% kata pentingnya dikenal
  dianggap di luar topik dan langsung dibalas fallback.

Bila dataset berubah, buat ulang kedua file itu:
```bash
python tools/buat_data.py "C:/lokasi/folder/berisi/train-valid-test"
```

**3. Install library.**
```bash
pip install -r requirements.txt
```

**4. Jalankan server.**
```bash
uvicorn app:app --port 8000
```
Jika berhasil muncul:
```
[OK] Data pendukung: 266 contoh pertanyaan | 1903 kosakata
[OK] Model dimuat dari ...\model_indobert | 266 kelas | max_len 24 | device cpu
```
Dokumentasi otomatis (Swagger) tersedia di http://127.0.0.1:8000/docs.

> Bila folder model belum ada, server tetap jalan: rule base sapaan berfungsi, pertanyaan lain dibalas fallback.

## Preprocessing (sama dengan notebook)
case folding → cleaning (hanya huruf a–z, angka & tanda baca dibuang) → normalisasi kata tidak baku
(kamus diambil dari `config_preprocessing.json`) → tokenisasi IndoBERT dengan `max_len` dari notebook.

## Batas confidence 0,8
Di data test notebook, rata-rata confidence prediksi **benar 0,996** dan prediksi **salah 0,674**.
Batas 0,8 menyaring sebagian besar prediksi salah, sementara prediksi benar hampir semuanya tetap lolos.

## Menguji dengan Postman

1. Buka Postman → **Import** → pilih kedua file di folder `postman/`.
2. Di pojok kanan atas, pilih environment **Chatbot Usada - Lokal**.
3. Coba request satu per satu, atau klik kanan koleksi → **Run collection** untuk menjalankan semua test (33 request, 110 assertion).

Contoh request manual:

```
POST http://127.0.0.1:8000/api/chat
Content-Type: application/json

{
  "pesan": "Halo, apa khasiat kayu santen?",
  "session_id": "user-01",
  "top_k": 1
}
```

Contoh respons:

```json
{
  "status": "sukses",
  "data": {
    "pertanyaan": "Halo, apa khasiat kayu santen?",
    "jawaban": "Halo juga! Kayu santen berkhasiat untuk meredakan sakit maag.",
    "sumber": "rule_base+model",
    "intent": "sapaan",
    "confidence": 0.9731,
    "waktu_proses_ms": 35.2
  }
}
```

## Endpoint

| Method | Endpoint | Fungsi |
|---|---|---|
| GET  | `/api/health` | Status server & apakah model sudah dimuat |
| POST | `/api/chat` | Kirim satu pesan (`pesan`, opsional `session_id`, `top_k` 1–5) |
| POST | `/api/chat/batch` | Kirim banyak pesan sekaligus (`daftar_pesan`) |
| GET  | `/api/rules` | Daftar rule sapaan, pola regex, dan balasannya |
| GET  | `/api/fallback` | Daftar balasan fallback |
| GET  | `/api/contoh-pertanyaan?n=5` | Contoh pertanyaan acak |
| GET  | `/api/jawaban` | Seluruh kelas jawaban yang dikenal model |

Nilai `sumber` pada respons:
- `rule_base`: dijawab rule sapaan/basa-basi
- `model`: dijawab IndoBERT
- `rule_base+model`: sapaan dibalas rule, pertanyaannya dijawab model
- `fallback`: pertanyaan tidak ditemukan (ada `alasan_fallback` dan `saran_pertanyaan`)

## Alur menjawab

```
pesan → [1] Rule base sapaan
          ├─ pesan hanya sapaan            → balasan rule
          ├─ sapaan + pertanyaan           → balas sapaan, sisa kalimat ke langkah 2
          └─ tidak cocok                   → langkah 2
        [2] Cek topik: < 50% kata penting dikenal dari dataset → fallback
        [3] IndoBERT → confidence ≥ batas_yakin (0,8) → jawaban model
                                 < batas_yakin        → fallback
        [4] Fallback: 1 dari 22 balasan acak (tidak berulang berturut-turut per session_id)
                      + 3 saran pertanyaan dari dataset
```

### Rule base

| Intent | Contoh pesan |
|---|---|
| `sapaan` | halo, hai, haiii kak, hey, permisi, p, tes |
| `salam_waktu` | selamat pagi/siang/sore/malam, pagi kak, malam min |
| `salam_om_swastiastu` | Om Swastiastu |
| `salam_assalamualaikum` | assalamualaikum, askum |
| `salam_lain` | salam sejahtera, shalom, namo buddhaya, salam kenal |
| `identitas_bot` | kamu siapa, siapa namamu |
| `kemampuan_bot` | bisa apa aja, bantuan, help |
| `terima_kasih` | makasih, terima kasih, thanks, matur suksma |
| `pujian` | mantap, keren, pintar, ok |

Balasan sapaan mengikuti kata yang diketik user (bukan jam server): "selamat pagi" → "Selamat pagi juga!", "hai" → "Hai juga!", "selamat malem" → "Selamat malam juga!". Rule dapat ditambah dengan menambahkan entri baru di daftar `RULES` pada `rules.py`.

## Pengaturan (environment variable, opsional)

| Variabel | Default | Fungsi |
|---|---|---|
| `MODEL_DIR` | `./model_indobert` | Lokasi folder model |
| `DATA_DIR` | `./data` | Lokasi folder contoh_pertanyaan.json & kosakata_domain.json |
| `BATAS_YAKIN` | `0.8` | Batas confidence minimal agar jawaban model dipakai |
| `RASIO_KOSAKATA` | `0.5` | Minimal proporsi kata penting yang harus dikenal agar dianggap satu topik; `0` untuk mematikan |
