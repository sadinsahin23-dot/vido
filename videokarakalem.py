#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 13:50:36 2026

@author: saresahin
"""

"""
Kameradan hareketleri kaydedip çizgi animasyona dönüştürür.

İki çizim modu vardır:
  iskelet : MediaPipe ile vücut duruşunu bulur, çöp adam (stick figure) çizer.
  kontur  : Görüntünün kenarlarını çıkarır, karakalem benzeri çizgi çizer.

Kurulum:
    pip install opencv-python numpy pillow mediapipe

Kullanım örnekleri:
    python cizgi_animasyon.py                       # iskelet modu, varsayılan kamera
    python cizgi_animasyon.py --mod kontur --sadece-hareket
    python cizgi_animasyon.py --iz 0.7 --gif        # hareket izi bırakır, GIF de kaydeder
    python cizgi_animasyon.py --girdi video.mp4     # hazır bir videoyu dönüştürür

Tuşlar (kamera modunda):
    BOŞLUK : kaydı başlat / durdur (durdurunca dosya kaydedilir)
    Q / ESC: çıkış
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
    _POSE = mp.solutions.pose
except Exception:  # mediapipe yok ya da bu sürümde "solutions" kaldırılmış
    _POSE = None


# ----------------------------------------------------------------------------
# Çizim sınıfları
# ----------------------------------------------------------------------------
class IskeletCizici:
    """MediaPipe Pose ile çöp adam çizer."""

    def __init__(self, renk, kalinlik):
        self.renk = renk
        self.kalinlik = kalinlik
        self.pose = _POSE.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        # Yüzdeki küçük noktaları (0-10) atla; kafayı daire olarak çizeceğiz
        self.baglantilar = [(a, b) for a, b in _POSE.POSE_CONNECTIONS if a > 10 and b > 10]

    def ciz(self, kare, tuval):
        h, w = kare.shape[:2]
        sonuc = self.pose.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        if not sonuc.pose_landmarks:
            return tuval

        lm = sonuc.pose_landmarks.landmark

        def nokta(i):
            return int(lm[i].x * w), int(lm[i].y * h)

        def gorunur(i):
            return lm[i].visibility > 0.5

        # Gövde, kollar, bacaklar
        for a, b in self.baglantilar:
            if gorunur(a) and gorunur(b):
                cv2.line(tuval, nokta(a), nokta(b), self.renk, self.kalinlik, cv2.LINE_AA)

        # Kafa ve boyun
        if gorunur(0) and gorunur(11) and gorunur(12):
            sol, sag = np.array(nokta(11)), np.array(nokta(12))
            omuz_orta = tuple(((sol + sag) // 2).tolist())
            omuz_genislik = np.linalg.norm(sol - sag)
            yaricap = max(8, int(omuz_genislik * 0.3))
            burun = np.array(nokta(0))
            cv2.circle(tuval, tuple(burun.tolist()), yaricap, self.renk, self.kalinlik, cv2.LINE_AA)

            # Boyun: kafanın alt kenarından omuz ortasına
            yon = np.array(omuz_orta) - burun
            uzunluk = np.linalg.norm(yon)
            if uzunluk > yaricap:
                boyun_bas = burun + yon / uzunluk * yaricap
                cv2.line(tuval, tuple(boyun_bas.astype(int).tolist()), omuz_orta,
                         self.renk, self.kalinlik, cv2.LINE_AA)
        return tuval

    def kapat(self):
        self.pose.close()


class KonturCizici:
    """Kenar algılama ile karakalem çizgi çizer."""

    def __init__(self, renk, kalinlik, sadece_hareket):
        self.renk = renk
        self.cekirdek = np.ones((kalinlik, kalinlik), np.uint8) if kalinlik > 1 else None
        self.arka_plan = (
            cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
            if sadece_hareket else None
        )

    def ciz(self, kare, tuval):
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        gri = cv2.bilateralFilter(gri, 7, 50, 50)  # dokuyu yumuşat, kenarları koru
        kenar = cv2.Canny(gri, 40, 120)

        if self.arka_plan is not None:
            # Yalnızca hareket eden bölgelerdeki çizgileri tut
            maske = self.arka_plan.apply(kare)
            maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            maske = cv2.dilate(maske, np.ones((15, 15), np.uint8))
            kenar = cv2.bitwise_and(kenar, maske)

        if self.cekirdek is not None:
            kenar = cv2.dilate(kenar, self.cekirdek)

        tuval[kenar > 0] = self.renk
        return tuval

    def kapat(self):
        pass


# ----------------------------------------------------------------------------
# Kaydetme
# ----------------------------------------------------------------------------
def mp4_kaydet(kareler, fps, yol):
    h, w = kareler[0].shape[:2]
    yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in kareler:
        yazici.write(k)
    yazici.release()
    print(f"[✓] Video kaydedildi: {yol}  ({len(kareler)} kare, {fps:.1f} fps)")


def gif_kaydet(kareler, fps, yol, genislik=480):
    try:
        from PIL import Image
    except ImportError:
        print("[!] GIF için Pillow gerekli: pip install pillow")
        return
    h, w = kareler[0].shape[:2]
    oran = genislik / w
    boyut = (genislik, int(h * oran))
    resimler = [Image.fromarray(cv2.cvtColor(cv2.resize(k, boyut), cv2.COLOR_BGR2RGB))
                for k in kareler]
    resimler[0].save(yol, save_all=True, append_images=resimler[1:],
                     duration=int(1000 / fps), loop=0)
    print(f"[✓] GIF kaydedildi: {yol}")


def kayitlari_yaz(kareler, fps, args):
    if not kareler:
        print("[!] Kaydedilecek kare yok.")
        return
    klasor = Path(args.cikti)
    klasor.mkdir(parents=True, exist_ok=True)
    ad = time.strftime("cizgi_%Y%m%d_%H%M%S")
    mp4_kaydet(kareler, fps, klasor / f"{ad}.mp4")
    if args.gif:
        gif_kaydet(kareler, fps, klasor / f"{ad}.gif")


# ----------------------------------------------------------------------------
# Ana döngü
# ----------------------------------------------------------------------------
def arguman_al():
    p = argparse.ArgumentParser(description="Kamera hareketlerini çizgi animasyona dönüştürür.")
    p.add_argument("--mod", choices=["iskelet", "kontur"], default="iskelet",
                   help="Çizim biçimi (varsayılan: iskelet)")
    p.add_argument("--kamera", type=int, default=0, help="Kamera numarası (varsayılan: 0)")
    p.add_argument("--girdi", help="Kamera yerine dönüştürülecek video dosyası")
    p.add_argument("--cikti", default="cizgi_kayitlar", help="Çıktı klasörü")
    p.add_argument("--kalinlik", type=int, default=None, help="Çizgi kalınlığı")
    p.add_argument("--koyu", action="store_true", help="Siyah zemin üzerine beyaz çizgi")
    p.add_argument("--iz", type=float, default=0.0,
                   help="Hareket izi (0 = yok, 0.5-0.85 arası güzel durur)")
    p.add_argument("--sadece-hareket", action="store_true",
                   help="Kontur modunda yalnızca hareket eden yerleri çiz")
    p.add_argument("--gif", action="store_true", help="MP4'e ek olarak GIF de kaydet")
    p.add_argument("--genislik", type=int, default=960, help="İşleme genişliği (piksel)")
    return p.parse_args()


def main():
    args = arguman_al()

    if args.mod == "iskelet" and _POSE is None:
        print("[!] MediaPipe Pose bulunamadı. Kurmak için:  pip install mediapipe\n"
              "    Kuruluysa ama hata veriyorsa eski API'yi içeren bir sürüm deneyin:\n"
              "    pip install \"mediapipe==0.10.21\"\n"
              "    Şimdilik 'kontur' moduna geçiliyor.")
        args.mod = "kontur"

    zemin = (0, 0, 0) if args.koyu else (255, 255, 255)
    renk = (255, 255, 255) if args.koyu else (20, 20, 20)
    kalinlik = args.kalinlik or (6 if args.mod == "iskelet" else 2)

    cizici = (IskeletCizici(renk, kalinlik) if args.mod == "iskelet"
              else KonturCizici(renk, kalinlik, args.sadece_hareket))

    dosyadan = args.girdi is not None
    kaynak = cv2.VideoCapture(args.girdi if dosyadan else args.kamera)
    if not kaynak.isOpened():
        sys.exit("[X] Kamera / video açılamadı. Başka bir --kamera numarası deneyin.")

    kaynak_fps = kaynak.get(cv2.CAP_PROP_FPS) or 30
    kayit_var = dosyadan          # dosya modunda baştan sona kaydeder
    kareler, kayit_baslangic = [], time.time()
    onceki_tuval = None

    print(f"Mod: {args.mod}.  BOŞLUK = kayıt başlat/durdur,  Q = çıkış")

    try:
        while True:
            ok, kare = kaynak.read()
            if not ok:
                break
            if not dosyadan:
                kare = cv2.flip(kare, 1)  # ayna görüntüsü, daha doğal hissettirir

            h, w = kare.shape[:2]
            if w != args.genislik:
                kare = cv2.resize(kare, (args.genislik, int(h * args.genislik / w)))

            # Boş tuval (iz açıksa bir önceki kareyi soluklaştırarak başla)
            bos = np.full_like(kare, zemin)
            if args.iz > 0 and onceki_tuval is not None:
                tuval = cv2.addWeighted(onceki_tuval, args.iz, bos, 1 - args.iz, 0)
            else:
                tuval = bos
            tuval = cizici.ciz(kare, tuval)
            onceki_tuval = tuval

            if kayit_var:
                kareler.append(tuval.copy())

            # Önizleme: solda kamera, sağda çizgi animasyon
            onizleme = cv2.hconcat([kare, tuval])
            if kayit_var:
                cv2.circle(onizleme, (25, 25), 10, (0, 0, 255), -1)
                cv2.putText(onizleme, f"KAYIT {len(kareler)}", (42, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("Cizgi Animasyon  (BOSLUK: kayit, Q: cikis)", onizleme)

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord(" ") and not dosyadan:
                if not kayit_var:
                    kareler, kayit_baslangic, kayit_var = [], time.time(), True
                    print("[●] Kayıt başladı")
                else:
                    kayit_var = False
                    sure = max(time.time() - kayit_baslangic, 1e-3)
                    kayitlari_yaz(kareler, len(kareler) / sure, args)
                    kareler = []
    finally:
        # Açık kalan kaydı kaybetme
        if kareler:
            if dosyadan:
                fps = kaynak_fps
            else:
                fps = len(kareler) / max(time.time() - kayit_baslangic, 1e-3)
            kayitlari_yaz(kareler, fps, args)
        kaynak.release()
        cizici.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
