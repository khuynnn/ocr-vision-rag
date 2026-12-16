import sys, importlib
print("python", sys.version.split()[0], sys.prefix)
mods = sys.argv[1].split(",")
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"FAIL {m}: {type(e).__name__}: {str(e)[:200]}")
if "torch" in mods:
    import torch
    print("torch cuda:", torch.cuda.is_available(), torch.version.cuda, torch.cuda.device_count())
if "pytesseract" in mods:
    import os, pytesseract, shutil
    if shutil.which("tesseract") is None:
        pytesseract.pytesseract.tesseract_cmd = os.path.join(sys.prefix, "bin", "tesseract")
    print("tesseract:", pytesseract.get_tesseract_version(), "langs:", pytesseract.get_languages()[:5])
if "paddle" in mods:
    import paddle
    print("paddle cuda:", paddle.device.is_compiled_with_cuda(), paddle.device.cuda.device_count())
    paddle.utils.run_check()
