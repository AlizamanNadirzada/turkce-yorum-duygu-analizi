"""Türkçe yorumlar için ön işleme: bölütleme, olumsuzluk işaretleme, yazım normalizasyonu.

Tasarım ilkeleri
- Olumsuzluk kuralları etiketlere bakmaz; yalnızca dilbilgisi kalıplarına dayanır.
- Yazım sözlüğü yalnızca eğitim metinlerinden kurulur (YazimNormallestirici.fit).
"""
import re
from collections import Counter, defaultdict

_KATLA = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_NOKTALAMA = ".,;:!?…()"
_BOLUT = re.compile(
    r"[^\W\d_]+|\d+|[\U0001F000-\U0001FAFF\u2600-\u27BF]|[.,;:!?…()]", re.UNICODE)


def kucult(metin):
    """Türkçeye uygun küçük harf dönüşümü (I->ı, İ->i)."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def katla(kelime):
    """Türkçe karakterleri ASCII karşılığına indirger (güzel -> guzel)."""
    return kelime.translate(_KATLA)


def bolutle(metin):
    """Sözcük, sayı, emoji ve noktalama birimleri. Noktalama yalnızca yan cümle
    sınırı bulmak için tutulur, modele verilmez (bkz. noktalamasiz)."""
    return _BOLUT.findall(kucult(metin))


def noktalamasiz(birimler):
    return [b for b in birimler if b not in _NOKTALAMA]


# --- Olumsuzluk ---------------------------------------------------------------
# Kalıplar ASCII'ye katlanmış biçimde aranır; böylece "begenmedim" de yakalanır.
_FIIL = re.compile(
    r"^(\w{2,}?)(?:"
    r"m[ae]d(?:i|m$|n$)\w*"             # -medi, -madığı
    r"|m[iu]yo\w*"                      # -miyor
    r"|m[ae]z\w*"                       # -mez, -mazsa
    r"|m[ae]m[iu]s\w*"                  # -memiş
    r"|m[ae]m+$"                        # önermem
    r"|m[ae]y(?:in|n)\w*"               # almayın, olmayınca
    r"|m[aei]y[ae]c\w*"                 # -meyecek
    r"|m[ae]y(?:an|en|ali|eli|abil|ebil|ip)\w*"
    r"|m[ae]sin(?:lar|ler)?$"           # kırılmasın
    r"|m[ae]s[ae](?:m|n|k|ydi|lar|ler)?(?:da|de)?$"  # olmasa
    r"|m[ae]m[ae](?:k|s|l|y|n)\w*"      # yapmamak, çalışmaması
    r")")
# Biçimce benzeyen ama olumsuz olmayan (ya da kalıplaşmış) sözcükler.
_ISTISNA = re.compile(
    r"^(?:tamam|namaz|kumas|inanilmaz|vazgecilmez|tartisilmaz|malzeme|mazeme|"
    r"muhtemel|uygulamama)")
_DEGIL = re.compile(r"^(?:degil\w*|deil\w*|diil\w*)$")
_YOK = re.compile(r"^yok(?:tu|tur|mus|ki)?$")
_PEKISTIREN = {"hic", "asla"}
# Anlamı önceki sözcüğün taşıdığı yardımcı eylemler (tavsiye etmiyorum).
_YARDIMCI = {"et", "ed", "ol", "yap", "ede", "ola", "yapa"}


def fiil_olumsuz(kelime):
    """Olumsuz çekimli eylemse katlanmış kökü, değilse None döndürür."""
    k = katla(kelime)
    if _ISTISNA.match(k):
        return None
    m = _FIIL.match(k)
    return m.group(1) if m else None


def sozcuksel_olumsuz(kelime):
    k = katla(kelime)
    return bool(_DEGIL.match(k) or _YOK.match(k))


def olumsuzluk_var(birimler):
    return any(sozcuksel_olumsuz(b) or fiil_olumsuz(b) for b in birimler)


def olumsuzluk_isaretle(birimler):
    """güzel değil -> güzel_NEG değil ; beğenmedim -> beğenmedim begen_NEG
    tavsiye etmiyorum -> tavsiye_NEG etmiyorum et_NEG"""
    cikti = []
    for b in birimler:
        kok = fiil_olumsuz(b)
        if sozcuksel_olumsuz(b) or kok in _YARDIMCI:
            if cikti and cikti[-1] not in _NOKTALAMA and not cikti[-1].endswith("_NEG"):
                cikti[-1] += "_NEG"
        cikti.append(b)
        if kok:
            cikti.append(kok + "_NEG")
    return cikti


def olumsuzluk_sil(birimler, fiiller=False):
    """Ablasyon: değil/yok/hiç/asla silinir; fiiller=True ise olumsuz eylemler de."""
    return [b for b in birimler
            if not (sozcuksel_olumsuz(b) or katla(b) in _PEKISTIREN
                    or (fiiller and fiil_olumsuz(b)))]


# --- Yazım normalizasyonu -------------------------------------------------------
_KISALTMA = {"bi": "bir", "çk": "çok", "cok": "çok", "tşk": "teşekkürler",
             "tşkler": "teşekkürler", "tsk": "teşekkürler", "bişey": "birşey",
             "bisey": "birşey", "deil": "değil", "diil": "değil", "gzl": "güzel",
             "slm": "selam"}
_UZATMA = re.compile(r"([^\W\d_])\1{2,}")


def _tek_duzenleme(a, b):
    """a ile b arasında tek harf ekleme/silme ya da komşu harf yer değişimi var mı?
    Harf DEĞİŞTİRME bilerek dışarıda: havalı/hatalı, kopuyor/kokuyor gibi geçerli
    sözcük çiftlerini birbirine karıştırıyordu."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return (a[i + 1:] == b[i:] or a[i:] == b[i + 1:]
            or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]))


def _aksan_eksik(k, hedef):
    """k, hedefin Türkçe karakterleri eksik (ya da ı/i karışmış) biçimi mi?
    urun->ürün evet; şu->su hayır."""
    return all(x == y or x == katla(y) or {x, y} == {"ı", "i"}
               for x, y in zip(k, hedef))


class YazimNormallestirici:
    """Eğitim metinlerindeki sıklıklardan öğrenen, sözlük tabanlı normalizasyon.

    1. Harf uzatmaları (çoook -> çok)  2. Yaygın kısaltmalar (bi -> bir)
    3. Türkçe karakter onarımı (urun -> ürün)
    4. Nadir sözcüğü, tek harf eksiği/fazlasıyla sık bir sözcüğe eşleme. Son üç
       harf aynı kalmalı ve olumsuzluk durumu değişmemelidir (yapmıyor -/-> yapıyor).
    """

    def __init__(self, min_sik=5, min_uzunluk=7):
        self.min_sik, self.min_uzunluk = min_sik, min_uzunluk

    def fit(self, birim_listeleri):
        self.sik_ = Counter(b for bs in birim_listeleri for b in bs if b.isalpha())
        aile = defaultdict(list)
        for k, n in self.sik_.items():
            aile[katla(k)].append((n, k))
        self.baskin_ = {f: max(v) for f, v in aile.items()}
        self.adaylar_ = defaultdict(list)
        for k, n in self.sik_.items():
            if n >= self.min_sik and len(k) >= self.min_uzunluk - 1:
                self.adaylar_[katla(k)[0]].append((n, k))
        self.bellek_ = {}
        return self

    def _kelime(self, k):
        if not k.isalpha():
            return k
        if _UZATMA.search(k):
            tek, cift = _UZATMA.sub(r"\1", k), _UZATMA.sub(r"\1\1", k)
            k = cift if self.sik_[cift] > self.sik_[tek] else tek
        k = _KISALTMA.get(k, k)
        n, baskin = self.baskin_.get(katla(k), (0, k))
        if (baskin != k and n >= 2 and n >= 3 * self.sik_[k]
                and _aksan_eksik(k, baskin)):
            return baskin
        if self.sik_[k] <= 1 and len(k) >= self.min_uzunluk:
            f = katla(k)
            uygun = [(n, a) for n, a in self.adaylar_.get(f[0], ())
                     if katla(a)[-3:] == f[-3:] and _tek_duzenleme(f, katla(a))
                     and bool(fiil_olumsuz(a)) == bool(fiil_olumsuz(k))]
            if uygun:
                return max(uygun)[1]
        return k

    def transform(self, birim_listeleri):
        cikti = []
        for bs in birim_listeleri:
            for b in bs:
                if b not in self.bellek_:
                    self.bellek_[b] = self._kelime(b)
            cikti.append([self.bellek_[b] for b in bs])
        return cikti
