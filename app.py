import os
import cv2
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="PillCount • Sistem Penghitung Pil Obat Otomatis",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS Tema Medis-Teknologi Minimalis & Responsif
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #071324 0%, #0F2942 55%, #0B3B49 100%);
        border: 1px solid rgba(0, 229, 255, 0.28);
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
    }
    .hero-pill {
        display: inline-block;
        background: rgba(0, 229, 255, 0.12);
        color: #00E5FF;
        border: 1px solid rgba(0, 229, 255, 0.35);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .hero-title span {
        color: #00E5FF;
    }
    .hero-desc {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .stat-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 18px 16px;
        text-align: center;
        height: 100%;
    }
    .stat-card.emerald {
        border-top: 4px solid #10B981;
    }
    .stat-card.amber {
        border-top: 4px solid #F59E0B;
    }
    .stat-card.cyan {
        border-top: 4px solid #00E5FF;
    }
    .stat-card.indigo {
        border-top: 4px solid #6366F1;
    }
    .stat-label {
        font-size: 0.78rem;
        color: #94A3B8;
        font-weight: 700;
        letter-spacing: 0.9px;
        text-transform: uppercase;
    }
    .stat-num-emerald {
        font-size: 2.6rem;
        font-weight: 800;
        color: #10B981;
        margin-top: 4px;
    }
    .stat-num-amber {
        font-size: 2.6rem;
        font-weight: 800;
        color: #F59E0B;
        margin-top: 4px;
    }
    .stat-num-cyan {
        font-size: 2.3rem;
        font-weight: 800;
        color: #00E5FF;
        margin-top: 6px;
    }
    .stat-num-indigo {
        font-size: 2.3rem;
        font-weight: 800;
        color: #818CF8;
        margin-top: 6px;
    }
    .step-badge {
        background: #0F172A;
        border-left: 3px solid #00E5FF;
        padding: 7px 12px;
        border-radius: 6px;
        font-size: 0.9rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def gabungkan_puncak_lonjong(sure_fg, dist_transform, ridge_ratio=0.85):
    """Menggabungkan puncak kembar pada sumbu tengah pil lonjong/kaplet."""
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

            num_samples = max(int(jarak), 10)
            xs = np.linspace(x1, x2, num_samples).astype(int)
            ys = np.linspace(y1, y2, num_samples).astype(int)
            profil_jarak = dist_transform[ys, xs]

            if np.min(profil_jarak) >= ridge_ratio * min_r:
                cv2.line(merged_fg, (x1, y1), (x2, y2), 255, thickness=3)

    return merged_fg


def evaluasi_kualitas_citra(gray, clean_mask, is_light_bg, solidities):
    """Mendeteksi potensi gangguan 3D shading, pantulan cahaya, tumpukan, atau latar terang."""
    alasan = []

    border_pixels = np.concatenate([
        gray[0:12, :].ravel(),
        gray[-12:, :].ravel(),
        gray[:, 0:12].ravel(),
        gray[:, -12:].ravel(),
    ])
    bg_median = float(np.median(border_pixels))
    fg_pixels = gray[clean_mask == 255]

    if fg_pixels.size == 0:
        return False, ["Objek pil tidak terdeteksi pada citra."]

    fg_median = float(np.median(fg_pixels))
    fg_std = float(np.std(fg_pixels))
    kontras = abs(fg_median - bg_median)

    if is_light_bg or kontras < 65:
        alasan.append(
            "latar belakang berwarna terang atau kontrasnya kurang tajam dengan warna pil"
        )

    if fg_std > 44.0:
        alasan.append(
            "terdeteksi bayangan 3D gelap atau pantulan cahaya pada permukaan pil mengilap"
        )

    if solidities:
        low_solidity_count = sum(1 for s in solidities if s < 0.86)
        mean_solidity = float(np.mean(solidities))
        if low_solidity_count >= 2 or mean_solidity < 0.90:
            alasan.append(
                "terdeteksi indikasi pil bertumpuk (3D) atau bentuk pil terpotong bayangan"
            )

    return len(alasan) == 0, alasan


def proses_citra_pil(img_bgr):
    """Pipeline otomatis penuh Distance Transform + Watershed."""
    dist_ratio = 0.25
    ridge_ratio = 0.85
    min_area = 180

    # 1. Standardisasi ukuran citra
    target_width = 800
    ratio = target_width / img_bgr.shape[1]
    dim = (target_width, int(img_bgr.shape[0] * ratio))
    resized = cv2.resize(img_bgr, dim, interpolation=cv2.INTER_AREA)
    hasil = resized.copy()

    # 2. Pra-pemrosesan & Auto-Deteksi Polaritas Latar
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    border_pixels = np.concatenate([
        blurred[0:12, :].ravel(),
        blurred[-12:, :].ravel(),
        blurred[:, 0:12].ravel(),
        blurred[:, -12:].ravel(),
    ])
    is_light_bg = np.median(border_pixels) > 127
    thresh_flag = cv2.THRESH_BINARY_INV if is_light_bg else cv2.THRESH_BINARY

    _, thresh = cv2.threshold(blurred, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_morph, iterations=2)
    clean_mask = cv2.morphologyEx(
        opening, cv2.MORPH_CLOSE, kernel_morph, iterations=1
    )
    sure_bg = cv2.dilate(clean_mask, kernel_morph, iterations=2)

    # 3. Distance Transform + Local Maxima + Ridge Merging
    dist_transform = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    local_max = dist_transform == cv2.dilate(dist_transform, peak_kernel)
    sure_fg = (
        np.uint8(local_max & (dist_transform > dist_ratio * dist_transform.max()))
        * 255
    )
    sure_fg = cv2.dilate(sure_fg, np.ones((5, 5), np.uint8), iterations=1)
    sure_fg = gabungkan_puncak_lonjong(
        sure_fg, dist_transform, ridge_ratio=ridge_ratio
    )

    dist_vis = cv2.normalize(
        dist_transform, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    dist_heatmap = cv2.applyColorMap(dist_vis, cv2.COLORMAP_VIRIDIS)

    # 4. Watershed Segmentation
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(resized, markers)

    hasil[markers == -1] = [0, 220, 130]

    # 5. Penghitungan, Analisis Bentuk & Pelabelan nomor urut
    jumlah_pil = 0
    solidities = []
    unique_labels = [lbl for lbl in np.unique(markers) if lbl > 1]

    for lbl in unique_labels:
        mask_objek = np.zeros(gray.shape, dtype=np.uint8)
        mask_objek[markers == lbl] = 255

        area = cv2.countNonZero(mask_objek)
        if area < min_area:
            continue

        contours, _ = cv2.findContours(
            mask_objek, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area > 0:
                solidities.append(area / hull_area)

        jumlah_pil += 1
        M = cv2.moments(mask_objek)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            continue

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

    is_valid, alasan = evaluasi_kualitas_citra(
        gray, clean_mask, is_light_bg, solidities
    )
    return jumlah_pil, resized, clean_mask, dist_heatmap, hasil, is_valid, alasan


# Header Utama
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-pill">DISTANCE TRANSFORM • WATERSHED SEGMENTATION</div>
        <h1 class="hero-title">💊 <span>PILLCOUNT</span> — Sistem Penghitung Pil Obat Otomatis</h1>
        <p class="hero-desc">
            Deteksi dan penghitungan jumlah objek pil obat yang saling bersinggungan secara otomatis berbasis pengolahan citra digital.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

INFO_SAMPEL = {
    "sample_1": ("Sampel 1 — 15 Pil Putih (Bersinggungan Ringan)", "Bulat Seragam", 15),
    "sample_2": ("Sampel 2 — 21 Pil Putih & Biru (Beririsan Tengah)", "Bulat Beririsan", 21),
    "sample_3": ("Sampel 3 — 28 Pil Putih (Berkelompok Padat)", "Bulat Padat", 28),
    "sample_4": ("Sampel 4 — 16 Kaplet Lonjong (Variasi Bentuk)", "Kaplet Lonjong", 16),
    "sample_5": ("Sampel 5 — 31 Pil Warna Pastel (Variasi Pigmen)", "Bulat Multi-Warna", 31),
    "sample_6": ("Sampel 6 — 27 Pil Campuran Ukuran & Belahan", "Campuran Ukuran", 27),
    "sample_7": ("Sampel 7 — 40 Pil Multi-Bentuk & Ukuran", "Multi-Bentuk & Mini", 40),
    "sample_8": ("Sampel 8 — 37 Pil Beragam Bentuk & Warna", "Kombinasi Kompleks", 37),
}

tab_demo, tab_rekap = st.tabs([
    "🔬 Deteksi & Pipeline Citra",
    "📊 Rekap Evaluasi Dataset",
])

with tab_demo:
    mode_input = st.radio(
        "Pilih Sumber Citra:",
        ("Pilih dari Dataset", "Ambil Foto dari Kamera", "Unggah Foto Baru"),
        horizontal=True,
    )

    img_bgr = None
    nama_aktif = "custom_image"

    if mode_input == "Pilih dari Dataset":
        folder_dataset = "dataset"
        daftar_file = (
            sorted(
                [
                    f
                    for f in os.listdir(folder_dataset)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                ]
            )
            if os.path.exists(folder_dataset)
            else []
        )
        if daftar_file:
            pilihan = st.selectbox(
                "Pilih sampel pengujian:",
                daftar_file,
                format_func=lambda f: INFO_SAMPEL.get(
                    os.path.splitext(f)[0], (f, "-", None)
                )[0],
            )
            nama_aktif = os.path.splitext(pilihan)[0]
            img_bgr = cv2.imread(os.path.join(folder_dataset, pilihan))
        else:
            st.warning("Folder 'dataset/' belum berisi file gambar.")

    elif mode_input == "Ambil Foto dari Kamera":
        st.caption(
            "Tips: Susun pil satu lapis di atas alas gelap polos, lalu arahkan kamera tegak lurus dari atas."
        )
        camera_photo = st.camera_input("Ambil gambar pil obat")
        if camera_photo is not None:
            nama_aktif = "kamera_capture"
            file_bytes = np.asarray(
                bytearray(camera_photo.read()), dtype=np.uint8
            )
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    else:
        uploaded = st.file_uploader(
            "Unggah foto pil obat (JPG/PNG):",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            nama_aktif = os.path.splitext(uploaded.name)[0]
            file_bytes = np.asarray(
                bytearray(uploaded.read()), dtype=np.uint8
            )
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is not None:
        (
            jumlah_pil,
            resized,
            clean_mask,
            dist_heatmap,
            hasil,
            is_valid,
            alasan,
        ) = proses_citra_pil(img_bgr)

        st.markdown("---")

        if not is_valid:
            daftar_alasan = "; ".join(alasan)
            st.warning(
                f"⚠️ **Deteksi Parsial / Kondisi Citra Kurang Ideal:** Sistem hanya dapat menghitung sekitar **{jumlah_pil} pil** karena {daftar_alasan}. "
                f"Untuk hasil menyeluruh dan akurat, gunakan susunan pil tablet permukaan *matte* satu lapis di atas latar belakang gelap dengan pencahayaan merata."
            )

        col_hasil, col_aksi = st.columns([1.2, 1.8])

        with col_hasil:
            card_style = "emerald" if is_valid else "amber"
            num_style = "stat-num-emerald" if is_valid else "stat-num-amber"
            label_card = (
                "Total Pil Terdeteksi"
                if is_valid
                else "Estimasi Pil Terdeteksi"
            )
            st.markdown(
                f"""
                <div class="stat-card {card_style}">
                    <div class="stat-label">{label_card}</div>
                    <div class="{num_style}">{jumlah_pil} Pil</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_aksi:
            if is_valid:
                st.success(
                    f"Sistem berhasil memisahkan dan menghitung **{jumlah_pil} butir pil** "
                    f"(Resolusi proses: {resized.shape[1]} × {resized.shape[0]} px)."
                )
            else:
                st.info(
                    f"Terdeteksi **{jumlah_pil} objek** yang terbaca jelas pada citra ini "
                    f"(Resolusi proses: {resized.shape[1]} × {resized.shape[0]} px)."
                )

            _, buffer_img = cv2.imencode(".jpg", hasil)
            st.download_button(
                label="⬇️ Unduh Citra Hasil Penomoran (.jpg)",
                data=buffer_img.tobytes(),
                file_name=f"{nama_aktif}_hasil.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("#### Visualisasi 4 Tahapan Pengolahan Citra Digital")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(
                '<div class="step-badge">01 • Citra Input</div>',
                unsafe_allow_html=True,
            )
            st.image(
                cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), use_container_width=True
            )
            st.caption("Standardisasi dimensi citra asli.")

        with c2:
            st.markdown(
                '<div class="step-badge">02 • Otsu & Morfologi</div>',
                unsafe_allow_html=True,
            )
            st.image(clean_mask, use_container_width=True, channels="GRAY")
            st.caption("Binerisasi otomatis & pembersihan noise.")

        with c3:
            st.markdown(
                '<div class="step-badge">03 • Distance Transform</div>',
                unsafe_allow_html=True,
            )
            st.image(
                cv2.cvtColor(dist_heatmap, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )
            st.caption("Peta jarak Euclidean ke pusat tiap pil.")

        with c4:
            st.markdown(
                '<div class="step-badge">04 • Watershed & Label</div>',
                unsafe_allow_html=True,
            )
            st.image(
                cv2.cvtColor(hasil, cv2.COLOR_BGR2RGB), use_container_width=True
            )
            st.caption("Pemisahan batas & penomoran centroid.")

with tab_rekap:
    st.markdown("#### Rekap Pengujian & Akurasi Dataset Terkalibrasi")
    folder_dataset = "dataset"
    if os.path.exists(folder_dataset):
        files = sorted(
            [
                f
                for f in os.listdir(folder_dataset)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            ]
        )
        rows = []
        total_pil_manual = 0
        total_pil_sistem = 0
        daftar_akurasi = []

        for f in files:
            img_test = cv2.imread(os.path.join(folder_dataset, f))
            if img_test is None:
                continue
            terhitung, _, _, _, _, _, _ = proses_citra_pil(img_test)
            key = os.path.splitext(f)[0]
            desc, kategori, gt = INFO_SAMPEL.get(key, (f, "Uji Kustom", None))

            if gt is not None:
                acc = max(0.0, (1.0 - abs(terhitung - gt) / gt) * 100)
                total_pil_manual += gt
                total_pil_sistem += terhitung
                daftar_akurasi.append(acc)
                acc_str = f"{acc:.2f}%"
                gt_str = f"{gt} pil"
            else:
                acc_str = "-"
                gt_str = "Uji Kustom"

            rows.append(
                {
                    "File": str(f),
                    "Kategori Uji": str(kategori),
                    "Deskripsi Sampel": str(desc),
                    "Hitung Manual": gt_str,
                    "Hitung Sistem": f"{terhitung} pil",
                    "Akurasi": acc_str,
                }
            )

        if daftar_akurasi:
            rata_akurasi = sum(daftar_akurasi) / len(daftar_akurasi)
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(
                    f"""
                    <div class="stat-card indigo">
                        <div class="stat-label">Total Sampel Teruji</div>
                        <div class="stat-num-indigo">{len(daftar_akurasi)} Citra</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown(
                    f"""
                    <div class="stat-card cyan">
                        <div class="stat-label">Total Butir Pil Terhitung</div>
                        <div class="stat-num-cyan">{total_pil_sistem} / {total_pil_manual}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r3:
                st.markdown(
                    f"""
                    <div class="stat-card emerald">
                        <div class="stat-label">Rata-rata Akurasi</div>
                        <div class="stat-num-emerald">{rata_akurasi:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("<br>", unsafe_allow_html=True)

        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)