"""
Rule base Chatbot Usada Taru Pramana
====================================
Berisi aturan (rule) untuk:
  1. Sapaan / salam (halo, selamat pagi, om swastiastu, assalamualaikum, ...)
  2. Identitas bot, kemampuan bot, terima kasih, dan pujian
  3. Balasan fallback (banyak variasi) jika pertanyaan tidak ditemukan / model tidak yakin

Rule dicek SEBELUM pesan dikirim ke model IndoBERT.
"""

import random
import re


# ---------------------------------------------------------------------------
# Normalisasi teks khusus rule
# ---------------------------------------------------------------------------
# kata pengisi yang boleh menempel pada sapaan, mis. "halo kak", "pagi min", "hai bot"
KATA_PENGISI = {
    "kak", "ka", "kakak", "min", "mimin", "admin", "bot", "chatbot", "bro", "sis", "gan",
    "bang", "mas", "mbak", "bli", "mbok", "gus", "jik", "dong", "ya", "yaa", "nih", "deh",
    "semua", "semuanya", "juga", "usada", "lagi", "sekali", "banget", "bgt", "nya", "aja", "saja",
}


def norm_rule(teks: str) -> str:
    teks = teks.lower()
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)          # buang tanda baca & emoji
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)           # "haloooo" -> "halo", "haiii" -> "hai"
    return re.sub(r"\s+", " ", teks).strip()


def buang_pengisi(teks: str) -> str:
    return " ".join(w for w in teks.split() if w not in KATA_PENGISI)


# ---------------------------------------------------------------------------
# Daftar rule
#   pola         : regex (dicocokkan dari AWAL pesan)
#   balasan      : beberapa variasi, dipilih acak. Balasan MENGIKUTI kata yang diketik user:
#                  {waktu}/{Waktu}   -> pagi/siang/sore/malam sesuai ketikan user ("selamat pagi" -> "Selamat pagi juga!")
#                  {sapaan}/{Sapaan} -> sapaan sesuai ketikan user ("hai" -> "Hai juga!", "halo" -> "Halo juga!")
#   boleh_lanjut : True  -> sapaan boleh diikuti pertanyaan, mis. "halo, apa khasiat kelor?"
#                           (sapaan dibalas, sisa kalimat dikirim ke model)
#                  False -> rule hanya berlaku bila pesan berisi kalimat itu saja
# Urutan penting: pola yang lebih panjang/spesifik diletakkan lebih dulu.
# ---------------------------------------------------------------------------
RULES = [
    {
        "intent": "salam_om_swastiastu",
        "pola": [r"om swasti ?astu", r"om swastyastu", r"swasti ?astu"],
        "boleh_lanjut": True,
        "balasan": [
            "Om Swastiastu! 🙏 Selamat datang di Chatbot Usada Taru Pramana.",
            "Om Swastiastu. Semoga selalu dalam keadaan baik. Ada yang ingin ditanyakan seputar tanaman obat Bali?",
            "Om Swastiastu 🙏 Saya siap membantu menjelaskan isi lontar Usada Taru Pramana.",
        ],
    },
    {
        "intent": "salam_assalamualaikum",
        "pola": [r"ass?alamu ?al[ae]ikum( warahmatullahi wabarakatuh)?", r"ass?alamualaikum", r"assalam", r"samlekom", r"askum"],
        "boleh_lanjut": True,
        "balasan": [
            "Wa'alaikumsalam! Selamat datang di Chatbot Usada Taru Pramana 😊",
            "Wa'alaikumsalam warahmatullahi wabarakatuh. Ada yang bisa saya bantu tentang tanaman obat tradisional Bali?",
        ],
    },
    {
        "intent": "salam_lain",
        "pola": [r"salam sejahtera", r"shalom", r"namo buddhaya", r"salam kenal", r"salam"],
        "boleh_lanjut": True,
        "balasan": [
            "{Sapaan} juga! Saya Chatbot Usada, siap menjawab pertanyaan seputar Usada Taru Pramana.",
            "{Sapaan} juga! 😊 Silakan bertanya tentang tanaman obat dalam lontar Usada Taru Pramana.",
        ],
    },
    {
        "intent": "salam_waktu",
        "pola": [r"(selamat|slamat|met) (pagi|siang|sore|malam|malem)"],
        "boleh_lanjut": True,
        "balasan": [
            "Selamat {waktu} juga! ☀️ Ada yang ingin ditanyakan tentang tanaman obat Bali?",
            "Selamat {waktu}! Semoga harimu menyenangkan. Silakan bertanya seputar Usada Taru Pramana.",
            "{Waktu} juga! Saya siap membantu. Mau tahu khasiat tanaman apa hari ini?",
        ],
    },
    {
        # "pagi", "malam kak" -> sapaan, tetapi "pagi ini aku sakit kepala" BUKAN sapaan
        "intent": "salam_waktu",
        "pola": [r"(pagi|siang|sore|malam|malem)"],
        "boleh_lanjut": False,
        "balasan": [
            "Selamat {waktu} juga! Ada yang bisa saya bantu seputar tanaman obat Bali?",
            "{Waktu}! 😊 Silakan bertanya tentang Usada Taru Pramana.",
        ],
    },
    {
        "intent": "sapaan",
        "pola": [r"hal+o+", r"hel+o+", r"hal+ow", r"hai+", r"hay+", r"hi+", r"hey+", r"hei+", r"halo halo",
                 r"permisi", r"misi", r"p", r"tes", r"test", r"ping", r"woi", r"oi", r"yo"],
        "boleh_lanjut": True,
        "balasan": [
            "{Sapaan} juga! 👋 Saya Chatbot Usada, siap menjawab pertanyaan tentang tanaman obat dalam lontar Usada Taru Pramana.",
            "{Sapaan}! Selamat datang 😊 Silakan tanyakan khasiat, bagian tanaman, atau cara pengolahan ramuan tradisional Bali.",
            "{Sapaan} juga! Ada yang bisa saya bantu seputar pengobatan tradisional Bali (Usada)?",
            "{Sapaan}! Mau tahu tanaman apa yang bisa dipakai untuk mengobati suatu penyakit? Tanyakan saja.",
            "{Sapaan}! Saya asisten virtual Usada Taru Pramana. Contoh pertanyaan: \"Apa khasiat kayu santen?\"",
        ],
    },
    {
        "intent": "identitas_bot",
        "pola": [r"(kamu|anda|lu|lo|km) (siapa|itu siapa|apa)", r"siapa (kamu|anda|namamu|nama kamu|nama anda|ini)",
                 r"nama (kamu|anda|mu)( siapa)?", r"namamu( siapa)?", r"(kamu|anda) (bot|robot|manusia)", r"who are you"],
        "boleh_lanjut": False,
        "balasan": [
            "Saya Chatbot Usada 🤖, asisten virtual yang menjawab pertanyaan tentang tanaman obat dalam lontar Usada Taru Pramana dari Bali.",
            "Perkenalkan, saya Chatbot Usada. Saya dilatih dengan model IndoBERT untuk menjawab pertanyaan seputar Usada Taru Pramana.",
            "Saya bot pengetahuan Usada Taru Pramana. Saya bisa menjelaskan khasiat tanaman, bagian yang dipakai, dan cara pengolahannya.",
        ],
    },
    {
        "intent": "kemampuan_bot",
        "pola": [r"(kamu|anda) bisa (apa|ngapain)( saja| aja)?", r"bisa (bantu )?apa( saja| aja)?",
                 r"apa (yang )?bisa (kamu|anda) (lakukan|bantu)", r"(fitur|menu|bantuan|help|tolong)",
                 r"cara (pakai|menggunakan|pake) (bot|chatbot|kamu)"],
        "boleh_lanjut": False,
        "balasan": [
            "Saya bisa menjawab pertanyaan tentang tanaman obat dalam lontar Usada Taru Pramana, misalnya:\n"
            "• Khasiat tanaman (\"Apa khasiat kayu santen?\")\n"
            "• Tanaman untuk penyakit tertentu (\"Tanaman apa untuk sakit mata?\")\n"
            "• Cara pengolahan ramuan (\"Bagaimana cara mengolah daun kelor untuk obat mata?\")\n"
            "• Arti istilah Bali (\"Apa arti memedak?\")",
            "Tanyakan saja seputar khasiat tanaman obat Bali, bagian tanaman yang digunakan, cara meramu, atau istilah dalam lontar Usada. Saya akan mencarikan jawabannya 🌿",
        ],
    },
    {
        "intent": "terima_kasih",
        "pola": [r"(terima ?kasih|trima ?kasih|makasih|makasi|maksih|mksh|tengkyu|thanks?( you)?|thx|tq|ty)( banyak| ya| atas (infonya|jawabannya|bantuannya))?",
                 r"(matur )?suksma", r"suksme"],
        "boleh_lanjut": False,
        "balasan": [
            "Sama-sama! 😊 Senang bisa membantu.",
            "Terima kasih kembali! Jangan ragu bertanya lagi tentang tanaman obat Bali.",
            "Suksma mewali (terima kasih kembali) 🙏 Semoga informasinya bermanfaat.",
            "Sama-sama! Ingat, untuk penyakit serius tetap konsultasikan ke tenaga kesehatan ya.",
        ],
    },
    {
        "intent": "pujian",
        "pola": [r"(kamu |bot )?(pintar|pinter|hebat|keren|mantap|mantab|mantul|bagus|good|nice|top|luar biasa|sip|oke|ok|okay|okey)( sekali| banget| juga)?"],
        "boleh_lanjut": False,
        "balasan": [
            "Terima kasih! 😄 Ada lagi yang ingin ditanyakan?",
            "Wah, terima kasih! Silakan lanjut bertanya seputar Usada Taru Pramana.",
            "Siap! Kalau masih ada pertanyaan tentang tanaman obat, saya siap membantu.",
        ],
    },
]

# kompilasi regex: cocok di awal kalimat dan berakhir di batas kata
for _r in RULES:
    _r["regex"] = re.compile(r"^(?:" + "|".join(_r["pola"]) + r")\b")


def sapaan_user(intent: str, kata: str) -> dict:
    """Mengambil sapaan & waktu dari kata yang DIKETIK user (bukan dari jam server)."""
    hasil = {"sapaan": "Halo", "waktu": ""}
    if intent == "salam_waktu":
        w = re.search(r"pagi|siang|sore|malam|malem", kata).group(0)
        hasil["waktu"] = "malam" if w == "malem" else w
    elif intent == "sapaan":
        if re.fullmatch(r"hai+|hay+|hi+", kata):
            hasil["sapaan"] = "Hai"
        elif re.fullmatch(r"hey+|hei+", kata):
            hasil["sapaan"] = "Hei"
        elif re.fullmatch(r"hel+o+", kata):
            hasil["sapaan"] = "Hello"
        else:  # halo, hallo, permisi, p, tes, ping, ...
            hasil["sapaan"] = "Halo"
    elif intent == "salam_lain":
        hasil["sapaan"] = "Namo Buddhaya" if kata.startswith("namo") else kata.capitalize()
    return hasil


def _isi_template(teks: str, isian: dict) -> str:
    for k, v in isian.items():
        teks = teks.replace("{" + k + "}", v).replace("{" + k.capitalize() + "}", v[:1].upper() + v[1:])
    return teks


def cek_rule(pesan: str):
    """
    Mengembalikan None bila tidak ada rule yang cocok, atau dict:
      intent  : nama intent
      balasan : teks balasan rule
      sisa    : sisa kalimat setelah sapaan (string kosong bila pesan hanya sapaan).
                Bila tidak kosong, sisa kalimat harus diteruskan ke model.
    """
    teks = norm_rule(pesan)
    if not teks:
        return None

    for rule in RULES:
        m = rule["regex"].match(teks)
        if not m:
            continue
        sisa = buang_pengisi(teks[m.end():].strip())
        if sisa and not rule["boleh_lanjut"]:
            continue  # mis. "terima kasih, lalu apa khasiat kelor?" -> bukan murni rule ini

        # sapaan pendek seperti "p", "oi", "tes" hanya dianggap sapaan bila berdiri sendiri
        if sisa and len(m.group(0)) <= 2:
            continue

        isian = sapaan_user(rule["intent"], m.group(0))
        balasan = _isi_template(random.choice(rule["balasan"]), isian)
        return {"intent": rule["intent"], "balasan": balasan, "sisa": sisa}
    return None


# ---------------------------------------------------------------------------
# Balasan fallback: dipakai bila pertanyaan tidak ada di pengetahuan bot
# (confidence model < batas_yakin atau kata kunci di luar topik).
# {contoh} diisi dengan contoh pertanyaan acak dari dataset.
# ---------------------------------------------------------------------------
BALASAN_FALLBACK = [
    "Maaf, saya belum memiliki informasi tentang hal itu. 🙏",
    "Hmm, pertanyaan itu belum ada di pengetahuan saya. Coba tanyakan seputar tanaman obat dalam lontar Usada Taru Pramana ya.",
    "Maaf, saya kurang paham maksud pertanyaannya. Bisa dijelaskan dengan kalimat lain?",
    "Wah, sepertinya itu di luar topik yang saya pelajari. Saya fokus pada tanaman obat tradisional Bali (Usada Taru Pramana).",
    "Saya belum bisa menjawab itu. Bagaimana kalau mencoba pertanyaan seperti: \"{contoh}\"",
    "Maaf, jawabannya tidak saya temukan. Coba sebutkan nama tanaman atau keluhan penyakitnya dengan lebih spesifik.",
    "Pertanyaan menarik, tapi saya belum dilatih untuk menjawabnya 😅 Silakan tanyakan khasiat atau cara meramu tanaman obat Bali.",
    "Mohon maaf, informasi tersebut tidak ada dalam lontar Usada Taru Pramana yang saya pelajari.",
    "Saya masih belajar, dan pertanyaan itu belum bisa saya jawab. Contoh yang bisa saya jawab: \"{contoh}\"",
    "Hmm, saya tidak yakin dengan jawabannya, jadi lebih baik saya tidak menebak. Coba ubah kalimat pertanyaannya ya.",
    "Maaf, saya hanya bisa menjawab pertanyaan seputar pengobatan tradisional Bali berdasarkan Usada Taru Pramana.",
    "Aduh, saya belum tahu soal itu 🙏 Mungkin bisa ditanyakan dengan menyebut nama tanaman, misalnya kelor, sereh, atau kayu santen.",
    "Sepertinya saya belum punya data untuk pertanyaan itu. Silakan coba: \"{contoh}\"",
    "Maaf, saya tidak menemukan jawaban yang cocok. Ketik \"bantuan\" untuk melihat apa saja yang bisa saya jawab.",
    "Pertanyaannya belum dapat saya pahami. Gunakan kata kunci seperti nama tanaman, penyakit, atau bagian tanaman (daun, akar, kulit batang).",
    "Itu di luar pengetahuan saya saat ini. Saya hanya mempelajari isi lontar Usada Taru Pramana 📜",
    "Maaf ya, saya belum bisa membantu untuk pertanyaan itu. Mau mencoba bertanya tentang khasiat suatu tanaman?",
    "Saya ragu dengan jawabannya, jadi saya tidak mau memberi informasi yang keliru. Coba tanyakan dengan kata lain.",
    "Belum ada jawaban untuk itu di database saya. Contoh pertanyaan lain: \"{contoh}\"",
    "Maaf, topik tersebut belum tercakup. Saya bisa membantu menjelaskan tanaman obat, khasiat, dan cara pengolahannya.",
    "Hmm, saya bingung 🤔 Bisa diperjelas tanaman atau penyakit apa yang dimaksud?",
    "Sayang sekali, saya belum memiliki pengetahuan itu. Untuk keluhan kesehatan serius, sebaiknya konsultasikan ke dokter.",
]


class PemilihFallback:
    """Memilih balasan fallback secara acak tanpa mengulang balasan yang sama berturut-turut per sesi."""

    def __init__(self, daftar, maks_sesi=1000):
        self.daftar = daftar
        self.terakhir = {}
        self.maks_sesi = maks_sesi

    def pilih(self, session_id: str | None, contoh_pertanyaan: list[str]) -> str:
        kandidat = list(range(len(self.daftar)))
        key = session_id or "_global"
        if self.terakhir.get(key) in kandidat and len(kandidat) > 1:
            kandidat.remove(self.terakhir[key])
        idx = random.choice(kandidat)
        if len(self.terakhir) >= self.maks_sesi:
            self.terakhir.pop(next(iter(self.terakhir)))
        self.terakhir[key] = idx
        contoh = random.choice(contoh_pertanyaan) if contoh_pertanyaan else "Apa khasiat kayu santen?"
        return self.daftar[idx].replace("{contoh}", contoh)
