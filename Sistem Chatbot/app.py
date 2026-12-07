"""
API Chatbot Usada Taru Pramana
==============================
Model  : IndoBERT (hasil notebook chatbot_indobert.ipynb, folder model_indobert/)
Data   : data/contoh_pertanyaan.json (saran pertanyaan saat fallback) dan
         data/kosakata_domain.json (deteksi pertanyaan di luar topik),
         dibuat dari kolom Pertanyaan & Jawaban dataset dengan tools/buat_data.py
Server : FastAPI + Uvicorn
Uji    : Postman (lihat folder postman/) atau Swagger di http://127.0.0.1:8000/docs

Alur menjawab pesan (POST /api/chat):
  1. Rule base sapaan  -> bila pesan hanya sapaan/basa-basi, langsung dibalas rule.
  2. Bila sapaan diikuti pertanyaan ("halo, apa khasiat kelor?"), sapaan dibalas rule
     dan sisa kalimat dikirim ke model.
  3. Model IndoBERT    -> memilih jawaban dengan confidence tertinggi.
  4. Fallback          -> bila confidence < batas_yakin (0.8) atau pertanyaan di luar topik,
                          dibalas salah satu dari banyak variasi balasan fallback.

Menjalankan:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000
"""

import json
import os
import random
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rules import BALASAN_FALLBACK, RULES, PemilihFallback, cek_rule

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "model_indobert"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))

# ---------------------------------------------------------------------------
# Preprocessing — SAMA dengan notebook chatbot_indobert.ipynb
# ---------------------------------------------------------------------------
KAMUS_NORMALISASI_DEFAULT = {
    "gmn": "bagaimana", "gimana": "bagaimana", "gmana": "bagaimana",
    "bikin": "membuat", "dibikin": "dibuat", "bikinnya": "membuatnya",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "tdk": "tidak",
    "aja": "saja", "yg": "yang", "dgn": "dengan", "utk": "untuk", "sama": "dan",
    "dipake": "dipakai", "pake": "pakai", "ngobatin": "mengobati", "ngambil": "mengambil",
    "ngejelasin": "menjelaskan", "disimpen": "disimpan", "dapet": "dapat",
    "kulkas": "lemari es", "mencret": "diare", "serai": "sereh",
}


def case_folding(text):
    return text.lower()


def cleaning(text):
    text = re.sub(r"[-–—/]", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)   # angka ikut dibuang, sama seperti notebook
    return re.sub(r"\s+", " ", text).strip()


# kata umum yang tidak dihitung saat mengecek apakah pertanyaan masih satu topik
KATA_UMUM = {
    "apa", "apakah", "bagaimana", "mengapa", "kenapa", "kapan", "berapa", "siapa", "mana", "dimana",
    "yang", "dan", "atau", "dengan", "untuk", "dari", "ke", "di", "pada", "dalam", "itu", "ini", "ada",
    "adalah", "saya", "aku", "kamu", "anda", "bisa", "dapat", "boleh", "harus", "tidak", "bukan", "juga",
    "saja", "lagi", "sudah", "belum", "akan", "mau", "ingin", "tolong", "jelaskan", "sebutkan", "cara",
    "tentang", "seperti", "jika", "kalau", "agar", "supaya", "lebih", "paling", "sangat", "banyak",
    "punya", "kok", "sih", "dong", "ya", "nih", "deh", "tuh", "menurut", "arti", "maksud", "contoh",
    "bagus", "baik", "hari", "sekarang", "orang", "kita", "mereka", "dia", "nya", "the", "is", "what",
}


class Chatbot:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.labels = []
        self.max_len = 48
        self.batas_yakin = float(os.getenv("BATAS_YAKIN", 0.8))  # jawaban model dipakai bila confidence >= 0.8
        self.kamus = dict(KAMUS_NORMALISASI_DEFAULT)
        self.kosakata = set()
        self.contoh_pertanyaan = []
        self.fallback = PemilihFallback(BALASAN_FALLBACK)
        self.error_model = None

    # ---------------- loading ----------------
    def muat(self):
        self._muat_data_pendukung()
        if not MODEL_DIR.exists():
            self.error_model = f"Folder model tidak ditemukan: {MODEL_DIR}"
            print("[PERINGATAN]", self.error_model, "-> API tetap jalan dengan rule base + fallback saja.")
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(self.device).eval()
            self._muat_label_dan_pengaturan()
            print(f"[OK] Model dimuat dari {MODEL_DIR} | {len(self.labels)} kelas | "
                  f"max_len {self.max_len} | device {self.device}")
        except Exception as e:  # noqa: BLE001
            self.model = None
            self.error_model = f"Gagal memuat model: {e}"
            print("[ERROR]", self.error_model)

    def _muat_label_dan_pengaturan(self):
        """
        Mendukung 2 format simpanan notebook:
          - baru : id2jawaban.json  + config_preprocessing.json
          - lama : labels.json      + pengaturan.json
        """
        if (MODEL_DIR / "id2jawaban.json").exists():
            id2jawaban = json.loads((MODEL_DIR / "id2jawaban.json").read_text(encoding="utf-8"))
            self.labels = [{"id": int(k), "jawaban": v}
                           for k, v in sorted(id2jawaban.items(), key=lambda kv: int(kv[0]))]
        elif (MODEL_DIR / "labels.json").exists():
            self.labels = sorted(json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8")),
                                 key=lambda x: x["id"])
        else:
            raise FileNotFoundError("id2jawaban.json tidak ditemukan di folder model")

        jumlah_kelas = self.model.config.num_labels
        if jumlah_kelas != len(self.labels):
            raise ValueError(f"Jumlah kelas model ({jumlah_kelas}) tidak sama dengan "
                             f"jumlah jawaban di id2jawaban.json ({len(self.labels)})")

        for nama in ("config_preprocessing.json", "pengaturan.json"):
            f = MODEL_DIR / nama
            if f.exists():
                p = json.loads(f.read_text(encoding="utf-8"))
                self.max_len = p.get("max_len", self.max_len)
                self.kamus = p.get("kamus_normalisasi", self.kamus)
                break

    def _muat_data_pendukung(self):
        """Membaca data/contoh_pertanyaan.json dan data/kosakata_domain.json (opsional)."""
        f = DATA_DIR / "contoh_pertanyaan.json"
        if f.exists():
            self.contoh_pertanyaan = json.loads(f.read_text(encoding="utf-8"))
        f = DATA_DIR / "kosakata_domain.json"
        if f.exists():
            self.kosakata = set(json.loads(f.read_text(encoding="utf-8")))
        print(f"[OK] Data pendukung: {len(self.contoh_pertanyaan)} contoh pertanyaan | {len(self.kosakata)} kosakata")
        if not self.kosakata:
            print("[PERINGATAN] data/kosakata_domain.json tidak ada -> cek di luar topik dinonaktifkan.")

    # ---------------- helper ----------------
    def preprocessing(self, text):
        text = cleaning(case_folding(text))
        return " ".join(self.kamus.get(w, w) for w in text.split())

    def di_luar_topik(self, teks_bersih: str) -> bool:
        """
        True bila pertanyaan kemungkinan besar di luar topik dataset, yaitu bila
        kurang dari RASIO_KOSAKATA (default 50%) kata penting di pertanyaan dikenal dari dataset.
        Contoh: "siapa presiden pertama indonesia" -> hanya "pertama" yang dikenal (1/3) -> di luar topik.
        """
        if not self.kosakata:
            return False
        kata = [w for w in teks_bersih.split() if w not in KATA_UMUM and len(w) > 2]
        if not kata:
            return True
        dikenal = sum(w in self.kosakata for w in kata)
        return dikenal / len(kata) < float(os.getenv("RASIO_KOSAKATA", 0.5))

    def prediksi(self, pertanyaan: str, top_k: int = 1):
        import torch

        q = self.preprocessing(pertanyaan)
        # padding="max_length" sama seperti saat training di notebook
        enc = self.tokenizer(q, truncation=True, max_length=self.max_len, padding="max_length",
                             return_tensors="pt").to(self.device)
        with torch.no_grad():
            prob = torch.softmax(self.model(**enc).logits.float(), dim=1)[0].cpu()
        nilai, idx = prob.topk(min(top_k, len(prob)))
        return q, [(int(i), float(v)) for v, i in zip(nilai, idx)]

    def saran(self, n=3):
        if not self.contoh_pertanyaan:
            return []
        return random.sample(self.contoh_pertanyaan, min(n, len(self.contoh_pertanyaan)))

    # ---------------- utama ----------------
    def jawab(self, pesan: str, session_id: str | None = None, top_k: int = 1) -> dict:
        hasil = {
            "pertanyaan": pesan,
            "jawaban": None,
            "sumber": None,        # rule_base | model | rule_base+model | fallback
            "intent": None,
            "confidence": None,
        }

        # 1) rule base
        rule = cek_rule(pesan)
        pertanyaan = pesan
        awalan = ""
        if rule:
            hasil["intent"] = rule["intent"]
            if not rule["sisa"]:
                hasil.update(jawaban=rule["balasan"], sumber="rule_base")
                return hasil
            # sapaan + pertanyaan: sapaan dibalas singkat, pertanyaan diteruskan ke model
            awalan = rule["balasan"].split("!")[0].split(".")[0].strip() + "! "
            pertanyaan = rule["sisa"]

        # 2) model
        teks_bersih = self.preprocessing(pertanyaan)
        if self.model is not None and teks_bersih and not self.di_luar_topik(teks_bersih):
            _, kandidat = self.prediksi(pertanyaan, top_k=max(1, top_k))
            kelas, conf = kandidat[0]
            hasil["confidence"] = round(conf, 4)
            if conf >= self.batas_yakin:
                lb = self.labels[kelas]
                hasil.update(
                    jawaban=awalan + lb["jawaban"],
                    sumber="rule_base+model" if awalan else "model",
                )
                if top_k > 1:
                    hasil["alternatif"] = [
                        {"jawaban": self.labels[k]["jawaban"], "confidence": round(c, 4)} for k, c in kandidat
                    ]
                return hasil
            alasan = f"confidence {conf:.2f} di bawah batas {self.batas_yakin}"
        elif self.model is None:
            alasan = "model belum dimuat"
        else:
            alasan = "pertanyaan di luar topik Usada Taru Pramana"

        # 3) fallback
        hasil.update(
            jawaban=awalan + self.fallback.pilih(session_id, self.contoh_pertanyaan),
            sumber="fallback",
            alasan_fallback=alasan,
            saran_pertanyaan=self.saran(),
        )
        return hasil


bot = Chatbot()


@asynccontextmanager
async def lifespan(_app):
    bot.muat()
    yield


app = FastAPI(
    title="API Chatbot Usada Taru Pramana",
    description="Chatbot tanaman obat tradisional Bali berbasis IndoBERT + rule base sapaan.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Skema request
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    pesan: str = Field(..., min_length=1, max_length=500, examples=["Apa khasiat kayu santen?"])
    session_id: str | None = Field(None, max_length=100, examples=["user-01"],
                                   description="Opsional. Agar balasan fallback tidak berulang berturut-turut.")
    top_k: int = Field(1, ge=1, le=5, description="Jumlah alternatif jawaban yang ditampilkan (1-5).")


class BatchRequest(BaseModel):
    daftar_pesan: list[str] = Field(..., min_length=1, max_length=50,
                                    examples=[["halo", "Apa khasiat kayu santen?", "siapa presiden pertama?"]])
    session_id: str | None = None


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def halaman_chat():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health", tags=["Info"], summary="Cek status server & model")
def health():
    return {
        "status": "ok",
        "model_dimuat": bot.model is not None,
        "folder_model": str(MODEL_DIR),
        "error_model": bot.error_model,
        "jumlah_kelas_jawaban": len(bot.labels),
        "jumlah_contoh_pertanyaan": len(bot.contoh_pertanyaan),
        "jumlah_kosakata_domain": len(bot.kosakata),
        "batas_yakin": bot.batas_yakin,
        "jumlah_rule": len(RULES),
        "jumlah_balasan_fallback": len(BALASAN_FALLBACK),
        "device": bot.device,
    }


@app.post("/api/chat", tags=["Chat"], summary="Kirim pesan ke chatbot")
def chat(req: ChatRequest):
    pesan = req.pesan.strip()
    if not pesan:
        raise HTTPException(status_code=422, detail="Pesan tidak boleh kosong.")
    mulai = time.perf_counter()
    hasil = bot.jawab(pesan, session_id=req.session_id, top_k=req.top_k)
    hasil["waktu_proses_ms"] = round((time.perf_counter() - mulai) * 1000, 2)
    return {"status": "sukses", "data": hasil}


@app.post("/api/chat/batch", tags=["Chat"], summary="Kirim banyak pesan sekaligus")
def chat_batch(req: BatchRequest):
    return {"status": "sukses", "data": [bot.jawab(p.strip() or "-", session_id=req.session_id)
                                         for p in req.daftar_pesan]}


@app.get("/api/rules", tags=["Rule base"], summary="Daftar rule sapaan beserta pola & balasannya")
def daftar_rules():
    return {"status": "sukses", "jumlah": len(RULES), "data": [
        {"intent": r["intent"], "pola_regex": r["pola"], "boleh_diikuti_pertanyaan": r["boleh_lanjut"],
         "balasan": r["balasan"]} for r in RULES]}


@app.get("/api/fallback", tags=["Rule base"], summary="Daftar balasan bila pertanyaan tidak ditemukan")
def daftar_fallback():
    return {"status": "sukses", "jumlah": len(BALASAN_FALLBACK), "data": BALASAN_FALLBACK}


@app.get("/api/contoh-pertanyaan", tags=["Info"], summary="Contoh pertanyaan acak dari dataset")
def contoh_pertanyaan(n: int = 5):
    return {"status": "sukses", "data": bot.saran(max(1, min(n, 20)))}


@app.get("/api/jawaban", tags=["Info"], summary="Daftar seluruh kelas jawaban yang dikenal model")
def daftar_jawaban():
    return {"status": "sukses", "jumlah": len(bot.labels),
            "data": [{"id": lb["id"], "jawaban": lb["jawaban"]} for lb in bot.labels]}
