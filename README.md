# Türkçe Ürün Yorumlarında Olumsuzluk ve Yazım Farklılıklarının Duygu Sınıflandırmasına Etkisi

Doğal Dil İşleme dersi doktora final projesi · Hazırlayan: Alizaman Nadirzade
Dersin sorumlusu: Dr. Öğr. Üyesi Ebru İnan Barutcu

## Tek paragrafta proje

Türkçede olumsuzluk hem ayrı sözcükle (*güzel **değil***) hem ekle (*beğen**me**dim*) kurulur; çevrim içi yorumlar ayrıca *urun*, *çoook*, *tşk* gibi yazım farkları içerir. Bu proje şunu ölçer: **olumsuzluğu işaretlemek ve yazımı normalleştirmek, bir yorumun olumlu mu olumsuz mu olduğunu bulmayı ne kadar kolaylaştırır?**

**Ana bulgu.** Çapraz doğrulamada iki işlem birlikte macro-F1'i 0,923'ten 0,931'e çıkarır, ancak fark istatistiksel olarak anlamlı değildir (Holm düzeltmeli p = 0,16); 292 yorumluk testte dört ana koşul da 0,928 alır. Yazım normalizasyonunun yararı metin bozuldukça ortaya çıkar: Türkçe karakterlerin tümü kaybolduğunda temel model 0,890'a düşerken normalizasyonlu model 0,932'de kalır.

![Çapraz doğrulama farkları](sonuclar/sekil2_cd_farklar.png)

## Akış

```mermaid
flowchart LR
    A[("Ham veri<br/>2000 yorum")] --> B["Temizleme<br/>1956 yorum"]
    B --> C["Yakın tekrar grupları<br/>+ sızıntısız bölme"]
    C --> D["Olumsuzluk işaretleme ·<br/>yazım normalizasyonu"]
    D --> E["TF-IDF +<br/>lojistik regresyon"]
    E --> F["5×10 çapraz doğrulama"]
    E --> G["Test (292 yorum)"]
    G --> H["Yazım gürültüsü ·<br/>hata analizi"]
    F & H --> I[("sonuclar/")]
```

## Veri

Turkish Online Customer Reviews Dataset: hepsiburada, n11 ve trendyol'dan 2000 yorum (1000 olumlu, 1000 olumsuz).
Kaynak: https://github.com/ozgekervan/Turkish-Online-Customer-Reviews-Dataset · Özgün yayın: Cömert ve Yücel (2024), https://doi.org/10.55195/jscai.1595798

Veri setinde açık bir lisans bulunmadığı için dosya bu depoya **eklenmemiştir**. Aşağıdaki komut onu beklenen klasöre indirir.

## Çalıştırma sırası

Python 3.9 ile denenmiştir. Komutlar depo klasöründe çalıştırılır.

```bash
git clone https://github.com/ozgekervan/Turkish-Online-Customer-Reviews-Dataset.git Turkish-Online-Customer-Reviews-Dataset-master
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest testler
.venv/bin/jupyter nbconvert --to notebook --execute --inplace duygu_analizi.ipynb
.venv/bin/python ek_analiz.py
```

Tam çalıştırma Apple M3 üzerinde yaklaşık 2–3 dakika sürer. Rastgelelik tohumu 42'dir; yinelenen çalıştırmalar aynı tabloları verir.

## Dosyalar

| Yol | İçerik |
|---|---|
| `duygu_analizi.ipynb` | Tüm akış ve çıktılar: veri yükleme → ön işleme → deney → değerlendirme |
| `kod/onisleme.py` | Bölütleme, olumsuzluk işaretleme, yazım normalizasyonu |
| `kod/veri.py` | Yükleme, temizleme, yakın tekrar grupları, eğitim/doğrulama/test bölmesi |
| `kod/deney.py` | Koşullar, model, çapraz doğrulama, istatistik, yapay gürültü, tekrar etkisi |
| `ek_analiz.py` | Makaledeki ek betimsel tablolar (olumsuz kökler, sözlük dışı oranı, uzunluk, kat yönleri) |
| `testler.py` | 14 birim testi |
| `sonuclar/` | Notebook'un ürettiği tablolar (CSV) ve şekiller (PNG) |

## Deney koşulları

| Koşul | Olumsuzluk işaretleme | Yazım normalizasyonu | ÇD macro-F1 | Test macro-F1 |
|---|---|---|---|---|
| Temel | – | – | 0,923 | 0,928 |
| K1 | ✓ | – | 0,928 | 0,928 |
| K2 | – | ✓ | 0,930 | 0,928 |
| K3 | ✓ | ✓ | 0,931 | 0,928 |

Hepsi TF-IDF (tek sözcük) + lojistik regresyon kullanır. Ek koşullar: olumsuzluğun silinmesi, 1-2 sözcük n-gramları, 2-5 karakter n-gramları.

## Sızıntı önlemleri

- Aynı yorumlar bölmeden önce teke indirilir; etiketi çelişenler atılır.
- Çok benzer yorumlar (karakter 3-gram kosinüsü ≥ 0,85) aynı kümede tutulur.
- TF-IDF ve yazım sözlüğü yalnızca eğitim verisinde kurulur; C değeri doğrulama kümesinde seçilir.

## Bilinen sınır

Olumsuzluk ve yazım kuralları tasarlanırken veri setinin tamamındaki sözcük biçimleri (etiketlere bakılmadan) gözden geçirilmiştir. Kurallar test sonuçları görüldükten sonra değiştirilmemiştir.

## Yapay zekâ kullanımı

Kod ve belgelerin hazırlanmasında Anthropic Claude kullanılmıştır.
