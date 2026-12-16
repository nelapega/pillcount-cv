import os
import cv2
import numpy as np


def gabungkan_puncak_lonjong(sure_fg, dist_transform, ridge_ratio=0.85):
    """
    Menggabungkan dua titik puncak yang berada pada satu punggungan (medial axis)
    pil lonjong/kaplet agar tidak terdeteksi ganda, sambil tetap mempertahankan
    pemisahan pada pil yang benar-benar bersinggungan.
    """
    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(sure_fg)
    if num_labels <= 2:
        return sure_fg

    peaks = []
    for i in range(1, num_labels):
        cx, cy = int(round(centroids[i][0])), int(round(centroids[i][1]))
        cx = int(np.clip(cx, 0, dist_transform.shape[1] - 1))
        cy = int(np.clip(cy, 0, dist_transform.shape[0] - 1))
        val = float(dist_transform[cy, cx])
        peaks.append((cx, cy, val))

    merged_fg = sure_fg.copy()

    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            x1, y1, v1 = peaks[i]
            x2, y2, v2 = peaks[j]

            jarak = np.hypot(x2 - x1, y2 - y1)
            max_r = max(v1, v2)
            min_r = min(v1, v2)

            if jarak == 0 or jarak > 2.5 * max_r:
                continue

            # Ambil sampel titik di sepanjang garis penghubung dua puncak
            num_samples = max(int(jarak), 10)
            xs = np.linspace(x1, x2, num_samples).astype(int)
            ys = np.linspace(y1, y2, num_samples).astype(int)
            profil_jarak = dist_transform[ys, xs]

            # Hanya gabungkan jika punggungan benar-benar datar (satu kaplet utuh)
            if np.min(profil_jarak) >= ridge_ratio * min_r:
                cv2.line(merged_fg, (x1, y1), (x2, y2), 255, thickness=3)

    return merged_fg


def hitung_pil(image_path, output_dir="output", dist_ratio=0.25, min_area=180):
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

    # 2. Pra-pemrosesan (Grayscale, Gaussian Blur ringan, Otsu Thresholding)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morfologi terukur: bersihkan garis belahan pil tanpa menutup celah antar-pil
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open, iterations=2)
    clean_mask = cv2.morphologyEx(
        opening, cv2.MORPH_CLOSE, kernel_close, iterations=1
    )

    # Area latar belakang pasti (sure background)
    sure_bg = cv2.dilate(clean_mask, kernel_open, iterations=2)

    # 3. Distance Transform + Deteksi Puncak Lokal + Penggabungan Pil Lonjong
    dist_transform = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)

    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    local_max = dist_transform == cv2.dilate(dist_transform, peak_kernel)
    sure_fg = (
        np.uint8(local_max & (dist_transform > dist_ratio * dist_transform.max()))
        * 255
    )
    sure_fg = cv2.dilate(sure_fg, np.ones((5, 5), np.uint8), iterations=1)
    sure_fg = gabungkan_puncak_lonjong(sure_fg, dist_transform, ridge_ratio=0.85)

    # Visualisasi heatmap Distance Transform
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
        if area < min_area:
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