Hybrid FER (Facial Emotion Recognition)
========================================

This project is a modular deep learning pipeline combining the FER2013,
CK+, and AffectNet datasets with disk-cache (pickle) optimization.

----------------------------------------
1. INSTALLATION
----------------------------------------

Creating and activating a virtual environment:
1. python -m venv env
2. env\Scripts\activate

Installing required Python libraries:
python -m pip install -r requirements.txt

Uninstalling required Python libraries:
python -m pip uninstall -y -r requirements.txt

Installing the poethepoet package for task running (command management):
python -m pip install poethepoet

Downloading all dependencies and sub-dependencies into a separate folder (offline_pkgs):
python -m pip download -r requirements.txt -d offline_pkgs

Installing strictly from the offline_pkgs folder:
python -m pip install --no-index --find-links=offline_pkgs -r requirements.txt

----------------------------------------
2. RUNNING THE PROJECT (Scripts)
----------------------------------------

With the convenience of package.json in Node.js, you can manage the project
using poethepoet with the following commands:

- To Start Training (Runs in dev environment only!):
  poe train

- To Validation:
  poe valid

- To Test the Model:
  poe test

- To Search Channels:
  poe search

- To Clean Pickle Cache Files:
  poe clean

- To Run Live Model:
  poe live

- To Compile with Nuitka:
  poe nuitka

- To Dry-Run EV Code Signing:
  poe sign-dry

- To Sign Build Artifacts with EV Code Signing Certificate:
  poe sign

- To Build and Sign Release (Nuitka + EV Code Signing):
  poe release

----------------------------------------
3. ALTERNATIVE COMMANDS (CLI, EV Signing and Nuitka Compilation)
----------------------------------------

Running directly using the argparse interface:
- python main.py --mode train
- python main.py --mode valid
- python main.py --mode test
- python main.py --mode live
- python main.py --mode search
- python main.py --mode code_sign_ev --dry-run
- python main.py --mode code_sign_ev --verify --continue-on-error

Nuitka compilation command:
- python -m nuitka --standalone --msvc=latest --jobs=2 --nofollow-import-to=torch.testing --nofollow-import-to=*.tests --nofollow-import-to=*.testing --noinclude-pytest=nofollow --noinclude-IPython=nofollow --module-parameter=torch-disable-jit=yes --include-package-data=ultralytics --include-data-file=yolov8n.pt=yolov8n.pt --include-data-file=checkpoints/best_model_all.pth=best_model_all.pth --output-dir=dist --output-filename=live_emotion_detector_app.exe main.py

EV Code Signing notes:
- Signs .exe, .dll, .pyd, and .sys files recursively under:
  C:\KLEMSAN\Gazi\Deep Neural Learning\dist
- Subject: KLEMSAN ELEKTRIK ELEKTRONIK SANAYI VE TICARET ANONIM SIRKETI
- Timestamp server (RFC 3161): http://timestamp.sectigo.com
- Requires the EV token/certificate to be available in an interactive session.

----------------------------------------
4. Dataset and Nuitka .exe Drive
----------------------------------------

Path:
- https://klemsan-my.sharepoint.com/:u:/r/personal/ufukyilmaz_klemsan_com_tr/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fufukyilmaz%5Fklemsan%5Fcom%5Ftr%2FDocuments%2FDeep%20Neural%20Learning%20Dataset%2Fdataset%2Ezip&parent=%2Fpersonal%2Fufukyilmaz%5Fklemsan%5Fcom%5Ftr%2FDocuments%2FDeep%20Neural%20Learning%20Dataset&share=cQorpsXl3qnRQ41dntjA4w33EgUD2xeHDlWVsv5TfumhUqcMhg