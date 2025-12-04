# convolution_tools.py
# Professional + cute Image Processing suite for Streamlit (no OpenCV)
# Features: convolution filters, advanced filters, background removal (HSV/color/rembg optional),
# cartoon/sketch, brightness/contrast, histogram, pixel inspector, custom kernel, blend, rotate/resize/flip.
# Safe for Streamlit Cloud (no cv2) and no deprecated st.set_option calls.

import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import io
import math

# Optional rembg for better background removal (if installed)
try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except Exception:
    REMBG_AVAILABLE = False

# ---------- Utilities ----------
def pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))

def np_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype('uint8'), 'RGB')

def download_image_bytes(pil_img: Image.Image, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()

def ensure_small(pil_img: Image.Image, max_dim=1200):
    """Resize large images to keep UI responsive. Returns (img, was_resized)."""
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        return pil_img.resize(new_size, Image.LANCZOS), True
    return pil_img, False

# ---------- Convolution core (per-channel) ----------
def manual_convolution(img_np: np.ndarray, kernel: np.ndarray):
    if kernel.ndim != 2:
        raise ValueError("Kernel must be 2D")
    h, w, c = img_np.shape
    k = kernel.shape[0]
    pad = k // 2
    # pad edges
    padded = np.pad(img_np, ((pad, pad), (pad, pad), (0, 0)), mode='edge').astype(np.float32)
    out = np.zeros_like(img_np, dtype=np.float32)

    # naive per-pixel per-channel convolution (clear and portable)
    for ch in range(c):
        for i in range(h):
            for j in range(w):
                region = padded[i:i + k, j:j + k, ch]
                out[i, j, ch] = np.sum(region * kernel)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

# ---------- Kernels & helpers ----------
def gaussian_kernel(k):
    if k % 2 == 0:
        k += 1
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
    gauss = np.exp(-(ax**2) / (2 * sigma * sigma))
    gauss /= gauss.sum()
    kern = np.outer(gauss, gauss)
    return kern.astype(np.float32)

def motion_blur_kernel(k, angle_deg=0):
    if k % 2 == 0:
        k += 1
    kern = np.zeros((k, k), dtype=np.float32)
    kern[k // 2, :] = 1.0 / k
    # rotate using PIL to avoid cv2
    pil_k = Image.fromarray((kern * 255).astype('uint8'))
    pil_k = pil_k.rotate(angle_deg, resample=Image.BILINEAR)
    kern = np.array(pil_k).astype(np.float32) / 255.0
    s = kern.sum()
    if s > 0:
        kern /= s
    return kern

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

# ---------- Color & transform helpers ----------
def to_gray(npimg):
    return (0.299 * npimg[:, :, 0] + 0.587 * npimg[:, :, 1] + 0.114 * npimg[:, :, 2]).astype(np.uint8)

def invert(npimg):
    return (255 - npimg).astype(np.uint8)

def sepia(npimg):
    mat = np.array([[0.393, 0.769, 0.189],
                    [0.349, 0.686, 0.168],
                    [0.272, 0.534, 0.131]])
    out = npimg.astype(np.float32) @ mat.T
    return np.clip(out, 0, 255).astype(np.uint8)

def pink_tone(npimg):
    r = np.clip(npimg[:, :, 0] * 1.15 + 20, 0, 255)
    g = np.clip(npimg[:, :, 1] * 1.05 + 5, 0, 255)
    b = np.clip(npimg[:, :, 2] * 0.9 - 10, 0, 255)
    return np.stack([r, g, b], axis=2).astype(np.uint8)

def adjust_brightness_contrast(npimg, brightness=0, contrast=1.0):
    img = npimg.astype(np.float32)
    img = (img - 127.5) * contrast + 127.5 + brightness
    return np.clip(img, 0, 255).astype(np.uint8)

# ---------- Sketch & Cartoon ----------
def pencil_sketch(npimg, blur_radius=15):
    gray = to_gray(npimg)
    inv = 255 - gray
    pil = Image.fromarray(inv).filter(ImageFilter.GaussianBlur(radius=blur_radius))
    blurred = np.array(pil)
    denom = 255 - blurred
    denom[denom == 0] = 1
    sketch = np.clip((gray.astype(np.float32) * 256.0) / denom, 0, 255).astype(np.uint8)
    return np.stack([sketch, sketch, sketch], axis=2)

def cartoonize(npimg, smooth_passes=2, edge_thresh=80):
    pil = Image.fromarray(npimg)
    for _ in range(max(1, smooth_passes)):
        pil = pil.filter(ImageFilter.BoxBlur(1))
    smooth = np.array(pil)
    gx = manual_convolution(npimg, SOBEL_X)
    gy = manual_convolution(npimg, SOBEL_Y)
    mag = np.hypot(gx[:, :, 0].astype(np.float32), gy[:, :, 0].astype(np.float32))
    mag = (mag / (mag.max() + 1e-8) * 255).astype(np.uint8)
    edges = mag > edge_thresh
    out = smooth.copy()
    out[edges] = (out[edges] * 0.2).astype(np.uint8)
    return out

# ---------- Background removal ----------
def remove_bg_rembg(pil_img):
    return rembg_remove(pil_img)  # returns PIL (possibly RGBA)

def remove_bg_hsv(npimg, h_low=0, h_high=180, s_low=0, s_high=60, v_low=200, v_high=255):
    pil_hsv = Image.fromarray(npimg).convert("HSV")
    hsv = np.array(pil_hsv)
    H = (hsv[:, :, 0].astype(int) * 180 // 255)  # approximate 0..180
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    mask = (H >= h_low) & (H <= h_high) & (S >= s_low) & (S <= s_high) & (V >= v_low) & (V <= v_high)
    alpha = np.where(mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([npimg, alpha])
    return Image.fromarray(rgba)

def remove_bg_color_pick(npimg, pick_rgb, tol=30):
    diff = np.linalg.norm(npimg.astype(int) - np.array(pick_rgb).astype(int), axis=2)
    mask = diff < tol
    alpha = np.where(mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([npimg, alpha])
    return Image.fromarray(rgba)

# ---------- Kernel parser ----------
def parse_kernel(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() != ""]
    rows = []
    for ln in lines:
        parts = [float(x) for x in ln.replace(",", " ").split()]
        rows.append(parts)
    arr = np.array(rows, dtype=np.float32)
    return arr

# ---------- Histogram ----------
def show_histogram(npimg):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, col in enumerate(['r', 'g', 'b']):
        ax.hist(npimg[:, :, i].ravel(), bins=64, alpha=0.5, label=col)
    ax.legend()
    st.pyplot(fig)

# ---------- Main Run ----------
def run():
    # Cute but professional header
    st.markdown("<h1 style='color:#d63384'>🩷 Image Processing — Pro & Cute</h1>", unsafe_allow_html=True)
    st.write("All features run without OpenCV so app is deployable to Streamlit Cloud. ✨")

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if not uploaded:
        st.info("Upload an image to start — try a clear photo for best background removal results 😊")
        return

    pil = Image.open(uploaded).convert("RGB")
    pil_small, resized = ensure_small(pil, max_dim=1200)
    if resized:
        st.warning("Image auto-resized to max 1200px to keep UI snappy.")
    img_np = pil_to_np(pil_small)
    st.image(pil_small, caption="Original Image", use_container_width=True)

    # Layout: left controls, right preview
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.header("Tools")
        tab = st.radio("Category", [
            "Quick Transform", "Filters", "Convolution", "Background Removal", "Advanced"
        ])

        # Quick transforms
        if tab == "Quick Transform":
            st.subheader("Rotate / Flip / Resize")
            angle = st.slider("Rotate (deg)", -180, 180, 0)
            if st.button("Rotate"):
                out = pil_small.rotate(-angle, expand=True)
                st.image(out, caption=f"Rotated {angle}°", use_container_width=True)
                st.download_button("Download Rotated", data=download_image_bytes(out), file_name="rotated.png")

            if st.button("Flip Horizontal"):
                out = pil_small.transpose(Image.FLIP_LEFT_RIGHT)
                st.image(out, caption="Flipped Horizontal", use_container_width=True)
                st.download_button("Download", data=download_image_bytes(out), file_name="flipped_h.png")
            if st.button("Flip Vertical"):
                out = pil_small.transpose(Image.FLIP_TOP_BOTTOM)
                st.image(out, caption="Flipped Vertical", use_container_width=True)
                st.download_button("Download", data=download_image_bytes(out), file_name="flipped_v.png")

            st.write("---")
            w, h = pil_small.size
            new_w = st.number_input("Resize width", value=w, min_value=1)
            new_h = st.number_input("Resize height", value=h, min_value=1)
            if st.button("Resize"):
                out = pil_small.resize((int(new_w), int(new_h)), Image.LANCZOS)
                st.image(out, caption="Resized Image", use_container_width=True)
                st.download_button("Download", data=download_image_bytes(out), file_name="resized.png")

            st.write("---")
            st.subheader("Brightness & Contrast")
            bright = st.slider("Brightness (-100..100)", -100, 100, 0)
            contrast = st.slider("Contrast (0.25..3.0)", 0.25, 3.0, 1.0, 0.01)
            if st.button("Apply B/C"):
                out = adjust_brightness_contrast(img_np, brightness=bright, contrast=contrast)
                st.image(np_to_pil(out), caption="Adjusted", use_container_width=True)
                st.download_button("Download Adjusted", data=download_image_bytes(np_to_pil(out)), file_name="bc.png")

        # Filters
        elif tab == "Filters":
            st.subheader("Color & Artistic Filters")
            choice = st.selectbox("Filter", ["None", "Grayscale", "Invert", "Sepia", "Pink Tone", "Pencil Sketch", "Cartoon"])
            if choice != "None":
                if choice == "Grayscale":
                    out = np.stack([to_gray(img_np)] * 3, axis=2)
                elif choice == "Invert":
                    out = invert(img_np)
                elif choice == "Sepia":
                    out = sepia(img_np)
                elif choice == "Pink Tone":
                    out = pink_tone(img_np)
                elif choice == "Pencil Sketch":
                    radius = st.slider("Sketch blur radius", 1, 51, 15, 2)
                    out = pencil_sketch(img_np, blur_radius=radius)
                elif choice == "Cartoon":
                    sp = st.slider("Smooth passes", 1, 5, 2)
                    eth = st.slider("Edge threshold", 10, 200, 80)
                    out = cartoonize(img_np, smooth_passes=sp, edge_thresh=eth)
                st.image(np_to_pil(out), caption=f"{choice} Result", use_container_width=True)
                st.download_button("Download Filter", data=download_image_bytes(np_to_pil(out)), file_name=f"{choice}.png")

            st.write("---")
            st.subheader("Channel Operations")
            r = st.checkbox("Red", True)
            g = st.checkbox("Green", True)
            b = st.checkbox("Blue", True)
            ch = img_np.copy()
            if not r: ch[:, :, 0] = 0
            if not g: ch[:, :, 1] = 0
            if not b: ch[:, :, 2] = 0
            st.image(np_to_pil(ch), caption="Channel Toggle", use_container_width=True)
            st.download_button("Download Channel", data=download_image_bytes(np_to_pil(ch)), file_name="channel.png")

        # Convolution
        elif tab == "Convolution":
            st.subheader("Preset Convolutions")
            preset = st.selectbox("Preset", ["None", "Box Blur 3x3", "Box Blur 5x5", "Gaussian Blur", "Motion Blur", "Sharpen", "Emboss", "Sobel", "Prewitt", "Laplacian", "Unsharp Mask"])
            out = None
            if preset != "None":
                if preset == "Box Blur 3x3":
                    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
                    out = manual_convolution(img_np, kernel)
                elif preset == "Box Blur 5x5":
                    kernel = np.ones((5, 5), dtype=np.float32) / 25.0
                    out = manual_convolution(img_np, kernel)
                elif preset == "Gaussian Blur":
                    k = st.slider("Kernel size (odd)", 3, 25, 7, 2)
                    kernel = gaussian_kernel(k)
                    out = manual_convolution(img_np, kernel)
                elif preset == "Motion Blur":
                    k = st.slider("Length (odd)", 3, 31, 9, 2)
                    ang = st.slider("Angle (deg)", 0, 360, 0)
                    kernel = motion_blur_kernel(k, ang)
                    out = manual_convolution(img_np, kernel)
                elif preset == "Sharpen":
                    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
                    out = manual_convolution(img_np, kernel)
                elif preset == "Emboss":
                    kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
                    out = manual_convolution(img_np, kernel)
                elif preset == "Sobel":
                    gx = manual_convolution(img_np, SOBEL_X)
                    gy = manual_convolution(img_np, SOBEL_Y)
                    mag = np.hypot(gx[:, :, 0].astype(np.float32), gy[:, :, 0].astype(np.float32))
                    mag = (mag / (mag.max() + 1e-8) * 255).astype(np.uint8)
                    out = np.stack([mag, mag, mag], axis=2)
                elif preset == "Prewitt":
                    gx = manual_convolution(img_np, PREWITT_X)
                    gy = manual_convolution(img_np, PREWITT_Y)
                    mag = np.hypot(gx[:, :, 0].astype(np.float32), gy[:, :, 0].astype(np.float32))
                    mag = (mag / (mag.max() + 1e-8) * 255).astype(np.uint8)
                    out = np.stack([mag, mag, mag], axis=2)
                elif preset == "Laplacian":
                    lap = manual_convolution(img_np, LAPLACIAN)
                    mag = np.abs(lap).max(axis=2)
                    mag = (mag / (mag.max() + 1e-8) * 255).astype(np.uint8)
                    out = np.stack([mag, mag, mag], axis=2)
                elif preset == "Unsharp Mask":
                    k = st.slider("Blur kernel size (odd)", 3, 21, 5, 2)
                    amount = st.slider("Amount", 0.1, 3.0, 1.0, 0.1)
                    kernel = gaussian_kernel(k)
                    blurred = manual_convolution(img_np, kernel)
                    out = np.clip(img_np.astype(np.float32) + (img_np.astype(np.float32) - blurred.astype(np.float32)) * amount, 0, 255).astype(np.uint8)
                st.image(np_to_pil(out), caption=f"{preset} result", use_container_width=True)
                st.download_button("Download Convolution", data=download_image_bytes(np_to_pil(out)), file_name="conv_result.png")

            st.write("---")
            st.subheader("Custom Kernel Editor")
            txt = st.text_area("Enter kernel rows (space or comma separated). Example:\n1 0 -1\n1 0 -1\n1 0 -1", height=120)
            if st.button("Apply Custom Kernel"):
                try:
                    kernel = parse_kernel(txt)
                    if kernel.size == 0:
                        st.error("Empty kernel")
                    else:
                        out = manual_convolution(img_np, kernel)
                        st.image(np_to_pil(out), caption="Custom Kernel Result", use_container_width=True)
                        st.download_button("Download Custom Conv", data=download_image_bytes(np_to_pil(out)), file_name="custom_conv.png")
                except Exception as e:
                    st.error("Kernel parse error: " + str(e))

        # Background removal
        elif tab == "Background Removal":
            st.subheader("Remove Background (choose method) 🧼")
            method = st.selectbox("Method", ["HSV threshold (fast)", "Pick color", "rembg (optional)"])
            if method == "HSV threshold (fast)":
                st.write("This simple method masks bright pixels (e.g., white background).")
                v_thr = st.slider("Value threshold (0..255) — higher removes brighter pixels", 0, 255, 200)
                if st.button("Remove BG (HSV)"):
                    out_pil = remove_bg_hsv(img_np, v_low=v_thr)
                    st.image(out_pil, caption="Background removed (HSV)", use_container_width=True)
                    st.download_button("Download PNG (alpha)", data=download_image_bytes(out_pil, fmt="PNG"), file_name="bg_hsv.png")
            elif method == "Pick color":
                pick = st.color_picker("Pick background color (approx)", "#ffffff")
                tol = st.slider("Tolerance", 0, 200, 40)
                if st.button("Remove BG (color)"):
                    rgb = tuple(int(pick[i:i+2], 16) for i in (1, 3, 5))
                    out_pil = remove_bg_color_pick(img_np, rgb, tol=tol)
                    st.image(out_pil, caption="Background removed (color)", use_container_width=True)
                    st.download_button("Download PNG (alpha)", data=download_image_bytes(out_pil, fmt="PNG"), file_name="bg_color.png")
            else:
                if not REMBG_AVAILABLE:
                    st.warning("rembg is not installed in this environment. Add 'rembg' to requirements to enable this best-method.")
                if REMBG_AVAILABLE:
                    if st.button("Remove BG (rembg)"):
                        try:
                            out = remove_bg_rembg(pil_small if 'pil_small' in locals() else pil)
                            st.image(out, caption="Background removed (rembg)", use_container_width=True)
                            buf = io.BytesIO(); out.save(buf, format="PNG")
                            st.download_button("Download PNG (rembg)", data=buf.getvalue(), file_name="bg_rembg.png")
                        except Exception as e:
                            st.error("rembg failed: " + str(e))

        # Advanced
        elif tab == "Advanced":
            st.subheader("Extras & Analysis")
            if st.button("Show Histogram"):
                show_histogram(img_np)
            st.write("---")
            st.subheader("Pixel Inspector 🔍")
            h, w = img_np.shape[:2]
            px = st.slider("Row (Y)", 0, h - 1, h // 2)
            py = st.slider("Col (X)", 0, w - 1, w // 2)
            st.write(f"Pixel at ({px}, {py}) = {tuple(int(x) for x in img_np[px, py])}")

            st.write("---")
            st.subheader("Blend Original vs Upload Result (optional)")
            up2 = st.file_uploader("Upload an image to blend with original (optional)", type=["png", "jpg", "jpeg"], key="blend")
            if up2:
                r = Image.open(up2).convert("RGBA")
                base = pil_small.convert("RGBA")
                if r.size != base.size:
                    r = r.resize(base.size, Image.LANCZOS)
                alpha = st.slider("Blend alpha (0=orig,1=uploaded)", 0.0, 1.0, 0.5)
                arrb = np.array(base).astype(np.float32)
                arrr = np.array(r).astype(np.float32)
                blend = np.clip((1 - alpha) * arrb + alpha * arrr, 0, 255).astype(np.uint8)
                st.image(Image.fromarray(blend), caption="Blend result", use_container_width=True)
                st.download_button("Download Blend", data=download_image_bytes(Image.fromarray(blend)), file_name="blend.png")

    # Right column: small preview + cute notes
    with col_right:
        st.markdown("<div style='padding:8px;border-radius:8px;background:#fff0f6;'>"
                    "<h3 style='color:#d63384;'>Preview & Notes 💡</h3>"
                    "<p>Use the left panel to pick tools. This app stays <b>fast</b> by avoiding heavy native dependencies.</p>"
                    "<p style='font-size:0.9em'>Tip: For best background removal, use high-contrast foreground/background photos.</p>"
                    "</div>", unsafe_allow_html=True)
        st.write("")
        st.markdown("**Original image info:**")
        st.write(f"- Width × Height: {pil_small.size[0]} × {pil_small.size[1]}")
        st.write(f"- Mode: {pil_small.mode}")

# End of file




