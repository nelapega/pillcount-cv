import os
import cv2
import numpy as np


def hitung_pil(image_path, output_dir="output", dist_ratio=0.35):
    os.makedirs(output_dir, exist_ok=True)
    nama_file = os.path.splitext(os.path.basename(image_path))[0]

    # 1. Akuisisi & standardisasi ukuran citra
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    target_width = 800
    ratio = target_width / img.shape[1]
    dim = (target_width, int(img.shape[0] * ratio))
    resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
    hasil = resized.copy()

    # 2. Pra-pemrosesan (Grayscale, Gaussian Blur, Otsu Thresholding)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Operasi morfologi untuk merapikan tepi & garis belahan tengah pil
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    clean_mask = cv2.morphologyEx(
        opening, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    # Area latar belakang pasti (sure background)
    sure_bg = cv2.dilate(clean_mask, kernel, iterations=3)

    # 3. Distance Transform + Deteksi Puncak Lokal (Local Maxima)
    dist_transform = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)

    # Cari puncak lokal agar pil yang sedikit beririsan tetap terpisah
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    local_max = dist_transform == cv2.dilate(dist_transform, peak_kernel)
    sure_fg = (
        np.uint8(local_max & (dist_transform > dist_ratio * dist_transform.max()))
        * 255
    )
    # Gabungkan piksel kembar yang berdempetan tepat di titik pusat
    sure_fg = cv2.dilate(sure_fg, np.ones((5, 5), np.uint8), iterations=1)

    # Visualisasi heatmap Distance Transform (untuk bahan laporan/demo)
    dist_vis = cv2.normalize(
        dist_transform, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    dist_heatmap = cv2.applyColorMap(dist_vis, cv2.COLORMAP_VIRIDIS)

    # 4. Watershed Segmentation untuk memisahkan pil yang menempel
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(resized, markers)

    # Gambar garis batas watershed (warna hijau tipis)
    hasil[markers == -1] = [0, 220, 130]

    # 5. Penghitungan & Pelabelan nomor urut
    jumlah_pil = 0
    unique_labels = [lbl for lbl in np.unique(markers) if lbl > 1]

    for lbl in unique_labels:
        mask_objek = np.zeros(gray.shape, dtype=np.uint8)
        mask_objek[markers == lbl] = 255

        # Filter noise kecil jika ada
        area = cv2.countNonZero(mask_objek)
        if area < 300:
            continue

        jumlah_pil += 1

        # Hitung titik tengah (centroid) tiap pil
        M = cv2.moments(mask_objek)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            continue

        # Tandai titik pusat & nomor urut
        cv2.circle(hasil, (cX, cY - 12), 4, (0, 180, 100), -1)
        teks = str(jumlah_pil)
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(
            hasil,
            teks,
            (cX - tw // 2, cY + th // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 40, 80),
            2,
            cv2.LINE_AA,
        )

    # Kotak info total hitungan di pojok kiri atas
    cv2.rectangle(hasil, (15, 15), (250, 60), (15, 30, 45), -1)
    cv2.putText(
        hasil,
        f"TOTAL PIL: {jumlah_pil}",
        (28, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 230, 160),
        2,
        cv2.LINE_AA,
    )

    # Simpan semua tahapan ke folder output/
    cv2.imwrite(os.path.join(output_dir, f"{nama_file}_1_thresh.jpg"), clean_mask)
    cv2.imwrite(
        os.path.join(output_dir, f"{nama_file}_2_distance.jpg"), dist_heatmap
    )
    cv2.imwrite(os.path.join(output_dir, f"{nama_file}_3_hasil.jpg"), hasil)

    print(f"[{nama_file}] Terdeteksi: {jumlah_pil} pil -> tersimpan di '{output_dir}/'")
    return jumlah_pil


if __name__ == "__main__":
    folder_dataset = "dataset"
    ekstensi_valid = (".jpg", ".jpeg", ".png", ".webp")

    daftar_foto = [
        os.path.join(folder_dataset, f)
        for f in os.listdir(folder_dataset)
        if f.lower().endswith(ekstensi_valid)
    ]

    if not daftar_foto:
        print("Folder 'dataset/' masih kosong! Masukkan minimal 1 foto pil terlebih dahulu.")
    else:
        for path in sorted(daftar_foto):
            hitung_pil(path)