========================================
 Hybrid FER (Facial Emotion Recognition)
========================================

Bu proje; FER2013, CK+ ve AffectNet veri setlerini birleştiren,
disk-cache (pickle) optimizasyonuna sahip modüler bir derin öğrenme
boru hattıdır.

----------------------------------------
1. KURULUM (Installation)
----------------------------------------

Sanal ortam olusturma ve aktifleştirme:
1. python -m venv env
2. env\Scripts\activate

Gerekli Python kütüphanelerini yükleme:
pip install -r requirements.txt

Gerekli Python kütüphanelerini silme:
pip uninstall -y -r requirements.txt

Task runner (komut yönetimi) için poethepoet paketini yükleme:
pip install poethepoet

Tüm bağımlılıkları ve alt bağımlılıkları ayrı bir klasöre (offline_pkgs) indirme:
pip download -r requirements.txt -d offline_pkgs

Sadece offline_pkgs klasöründen kurulum yapma:
pip install --no-index --find-links=offline_pkgs -r requirements.txt

----------------------------------------
2. PROJEYİ ÇALIŞTIRMA KOMUTLARI (Scripts)
----------------------------------------

Node.js'deki package.json konforunda, poethepoet kullanarak projeyi
şu komutlarla yönetebilirsiniz:

- Eğitimi Başlatmak İçin (Sadece dev ortamında çalışır!):
  poe train

- Modeli Test Etmek İçin:
  poe test

- Pickle Cache Dosyalarını Temizlemek İçin:
  poe clean

----------------------------------------
3. ALTERNATİF KOMUTLAR (CLI ve Nuitka Derleme)
----------------------------------------

Doğrudan argparse altyapısını kullanarak çalıştırma:
- python main.py --mode train
- python main.py --mode test

Nuitka derleme komutu:
- python -m nuitka --standalone --mingw64 --jobs=8 --module-parameter=torch-disable-jit=yes --enable-plugin=no-qt --include-data-file=yolov8n.pt=yolov8n.pt --include-data-file=best_model.pth=best_model.pth --output-dir=dist main.py