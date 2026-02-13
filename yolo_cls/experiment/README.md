# YOLO_CLS Test Folder

Muc tieu: cung cap bo thu nghiem nhanh cho bai toan classification voi YOLO:
- Train model
- Chup anh tu USB camera va luu vao cac folder dataset da tao san
- Infer 1 anh don le
- Infer ca folder anh

## 1) Cau truc thu muc

```text
experiment/
  dataset/
    train/
      class_a/
      class_b/
    val/
      class_a/
      class_b/
  scripts/
    capture_usb.py
    train_cls.py
    infer.py
  requirements.txt
```

Ban co the doi ten class theo bai toan thuc te.

## 2) Cai dat

```powershell
cd experiment
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 3) Chuan bi dataset

Mac dinh da tao san 2 class:
- `class_a`
- `class_b`

Neu can class khac, tao them folder trong:
- `experiment/dataset/train/<ten_class>`
- `experiment/dataset/val/<ten_class>`

## 4) Chup anh tu USB camera

Lenh:

```powershell
python .\scripts\capture_usb.py --data-root .\dataset --split train --classes class_a class_b --camera-index 0
```

Phim tat trong cua so camera:
- `s`: luu frame hien tai vao class dang chon
- `n`: chuyen sang class tiep theo
- `p`: quay lai class truoc
- `t`: doi split sang `train`
- `v`: doi split sang `val`
- `q`: thoat

## 5) Train

```powershell
python .\scripts\train_cls.py --data-root .\dataset --model yolo11n-cls.pt --epochs 50 --imgsz 224
```

Model train xong se nam trong `runs/classify/...`.

## 6) Infer 1 anh don le

```powershell
python .\scripts\infer.py --model .\runs\classify\train\weights\best.pt --source .\sample.jpg
```

## 7) Infer ca folder anh

```powershell
python .\scripts\infer.py --model .\runs\classify\train\weights\best.pt --source .\images_to_infer
```

Script se in ra top-1 class va score cho tung anh.

## 8) Luu y

- Neu camera khong mo duoc, thu `--camera-index 1` hoac `2`.
- Can toi thieu du lieu cho moi class o `train` va `val` de train on dinh.
- Neu dung GPU, Ultralytics se tu dong dung CUDA khi moi truong da cai dung.
