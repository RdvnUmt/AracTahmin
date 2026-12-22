# AracTahmin

Türkiye'deki ikinci el araç ilanlarından fiyat tahmini. Veriyi kendimiz topladık: arabam.com'dan 21 markaya ait 44.536 ilan. Üzerinde dört modeli karşılaştırdık.

En düşük hata Gradient Boosting'den geldi: **R² 0,964**, ortanca hata **%6,7**. Yani test setindeki araçların yarısında tahmin, ilan fiyatından en fazla %6,7 sapıyor.

![Dört modelin test setindeki tahminleri](docs/tahminler.png)

*Her nokta test setindeki bir araç. Çizgiye yakınlık, tahminin gerçek fiyata yakınlığını gösterir.*

## Sonuçlar

35.571 ilanla eğitildi, modelin hiç görmediği 8.893 ilanla ölçüldü.

| Model | Ortalama hata (MAE) | RMSE | R² | Ortanca hata |
|---|---:|---:|---:|---:|
| Linear Regression | 145.626 TL | 202.674 TL | 0,888 | %13,8 |
| Random Forest | 73.772 TL | 116.122 TL | 0,963 | %6,7 |
| **Gradient Boosting** | **72.870 TL** | **114.270 TL** | **0,964** | **%6,7** |
| Yapay sinir ağı (3 eğitimin ortalaması) | 73.215 TL | 116.541 TL | 0,963 | %6,8 |

- Linear Regression belirgin şekilde geride. Fiyat; yaş ve kilometreyle doğrusal düşmüyor.
- Diğer üç model birbirine çok yakın. Sinir ağının ortalama hatası eğitimden eğitime 71.904 ile 73.939 TL arasında değişiyor; bu fark, üç model arasındaki farktan büyük. Yani aralarında net bir kazanan yok.

Bütün sayılar [`train.py`](train.py) çıktısıdır: [`docs/sonuclar.json`](docs/sonuclar.json).

## Fiyatı en çok ne belirliyor?

![Özelliklerin önemi](docs/onem.png)

Bir özelliğin değerlerini test setinde rastgele karıştırıp tahminin ne kadar bozulduğuna baktık. En çok araç yaşı, ardından marka, kilometre ve motor gücü etkiliyor.

## Nasıl çalışıyor?

```text
arabam.com → scraper/ → Data/*.json → temizlik ve ön işleme → 4 model → docs/
```

1. **Veri toplama:** Selenium ile önce ilan bağlantıları, sonra her ilanın özellikleri toplanıyor.
2. **Temizlik:** "1801 - 2000 cm3" gibi aralıklar sayıya, "3 boyalı, 1 değişen" gibi metinler iki ayrı sütuna çevriliyor. Aynı özelliklere sahip tekrar ilanlar siliniyor ki test setine sızmasın.
3. **Ön işleme:** Sayısal sütunlarda eksikler ortalamayla dolduruluyor ve ölçekleniyor, kategorik sütunlara one-hot uygulanıyor. İkisi de yalnızca eğitim setinden öğreniyor.
4. **Modeller:** Random Forest ve Gradient Boosting ayarları `RandomizedSearchCV` ile seçildi. Sinir ağı, 64'er nöronlu iki gizli katmanı olan küçük bir Keras modeli.

Notebook'ta ayrıca sinir ağını 8 bit'e indirmeyi denedik: model 204 KB'tan 21 KB'a küçüldü, 100 örnekte hata yaklaşık %6 arttı.

## Çalıştırma

Python 3.12 ile denendi.

```bash
git clone https://github.com/RdvnUmt/AracTahmin.git
cd AracTahmin
pip install -r requirements.txt

python train.py            # dört model
python train.py --no-ann   # TensorFlow olmadan üç model
```

Veri repoda hazır geliyor, scraper'ı çalıştırmak gerekmiyor. Veri keşfi ve ayar aramaları [`notebooks/fiyat_tahmini.ipynb`](notebooks/fiyat_tahmini.ipynb) içinde.

```text
Data/        marka başına bir JSON dosyası
docs/        sonuçlar ve grafikler
notebooks/   veri keşfi, ayar aramaları, model küçültme
scraper/     ilan bağlantılarını ve ilanları toplayan betikler
train.py     ön işleme, eğitim ve karşılaştırma
otobul_model.py  OtoBul ilan sitesi için fiyat modeli
models/      OtoBul modelinin ölçümleri
```

## OtoBul'da kullanımı

Model, başka bir projemiz olan [OtoBul](https://github.com/RdvnUmt/OtoBul) ilan sitesinde çalışıyor. Otomobil ilanında aracın tahmini piyasa değerini ve ilan fiyatının piyasanın ne kadar altında ya da üstünde olduğunu gösteriyor. İlan verirken de fiyat öneriyor.

![OtoBul ilan sayfasında fiyat tahmini](https://raw.githubusercontent.com/RdvnUmt/OtoBul/main/docs/tahmin-ilan.jpg)

OtoBul'un ilan formunda bütün özellikler sorulmuyor (tork, boyutlar, boya-değişen yok). Bu yüzden [`otobul_model.py`](otobul_model.py), Gradient Boosting modelini yalnızca formda olan 12 alanla yeniden eğitiyor ve `models/otobul_fiyat.joblib` dosyasına kaydediyor:

```bash
python otobul_model.py
```

| | R² | MAE | Araçların yarısında hata en fazla |
|---|---:|---:|---:|
| Bütün özelliklerle (`train.py`) | 0,964 | 72.870 TL | %6,7 |
| Yalnızca OtoBul formundaki alanlarla | 0,956 | 83.316 TL | %7,8 |

Fiyatı en çok belirleyen özellikler (yaş, marka, kilometre, motor gücü, vites) formda olduğu için kayıp küçük. Modelin ölçümleri ve bildiği değerler [`models/otobul_fiyat.json`](models/otobul_fiyat.json) dosyasında.

## Sınırlar

- **Pahalı araçlar:** Fiyatlar 2,45 milyon TL'de sınırlandı; ilanların yaklaşık %5'i bu sınırda. Grafiklerin sağındaki dikey çizgi bu yüzden oluşuyor. Model bu fiyatın üstündeki araçlarda kullanılamaz.
- **Zaman:** İlanların çoğu Kasım 2025'ten. Fiyatlar değiştikçe modelin yeniden eğitilmesi gerekir.
- **İlan fiyatı:** Model satış fiyatını değil, satıcının istediği fiyatı öğreniyor.
- **Model adı kullanılmıyor:** "A3" ya da "Corolla" gibi model adları çok fazla farklı değer içerdiği için çıkarıldı. Sonucu iyileştirmek için ilk denenecek şey bunları eklemek.

## Veri hakkında

Satıcı adları, ilan başlıkları, ilan numaraları ve bağlantılar veriden çıkarıldı; konum yalnızca il düzeyinde. Veri eğitim amacıyla toplandı, arabam.com ile bir bağlantımız yok.

## Ekip

YAP 470 dersi projesi, TOBB ETÜ.

- [Rıdvan Umut Ünal](https://github.com/RdvnUmt)
- [Yusuf Mirza Çoban](https://github.com/MalumMRZ)
- [Taha Denizbek Tavlan](https://github.com/TahaTvln01)

Lisans: [MIT](LICENSE)
