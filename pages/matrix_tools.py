import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# -------------------------------------------------------
# Helper Functions
# -------------------------------------------------------
def pil_to_np(img: Image.Image):
    return np.array(img.convert("RGB"))

def np_to_pil(arr):
    return Image.fromarray(arr.astype(np.uint8))

def apply_transform_points(points, M):
    pts = np.hstack([points, np.ones((points.shape[0], 1))])
    out = pts @ M.T
    out = out / out[:, 2:3]
    return out[:, :2]

def apply_transform_image(img_np, M):
    h, w = img_np.shape[:2]
    out = np.zeros_like(img_np)
    M_inv = np.linalg.inv(M)

    for i in range(h):
        for j in range(w):
            tgt = np.array([j, i, 1])
            src = M_inv @ tgt
            if src[2] != 0:
                src = src / src[2]
            x, y = int(src[0]), int(src[1])
            if 0 <= x < w and 0 <= y < h:
                out[i, j] = img_np[y, x]

    return out

def make_grid(n=10):
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            pts.append([j, i])
    return np.array(pts)

# -------------------------------------------------------
# MAIN PAGE
# -------------------------------------------------------
def run():
    st.markdown("<h1 style='color:#d63384'>💗 Matrix Transformation Tools</h1>",
                unsafe_allow_html=True)
    st.write("Aplikasi ini bisa jalan **dengan gambar atau tanpa gambar**, mendukung grid, vector, dan transformasi matriks.")

    # -------------------------------------------------------
    # DEFINE MATRIX
    # -------------------------------------------------------
    st.header("📌 Define 3×3 Matrix")

    col1 = st.columns(3)
    m00 = col1[0].number_input("m00", value=1.0)
    m01 = col1[1].number_input("m01", value=0.0)
    m02 = col1[2].number_input("m02", value=0.0)

    col2 = st.columns(3)
    m10 = col2[0].number_input("m10", value=0.0)
    m11 = col2[1].number_input("m11", value=1.0)
    m12 = col2[2].number_input("m12", value=0.0)

    col3 = st.columns(3)
    m20 = col3[0].number_input("m20", value=0.0)
    m21 = col3[1].number_input("m21", value=0.0)
    m22 = col3[2].number_input("m22", value=1.0)

    M = np.array([
        [m00, m01, m02],
        [m10, m11, m12],
        [m20, m21, m22]
    ], dtype=float)

    # Show matrix in LaTeX
    st.latex(rf"""
    M = \begin{{bmatrix}}
    {m00} & {m01} & {m02} \\
    {m10} & {m11} & {m12} \\
    {m20} & {m21} & {m22}
    \end{{bmatrix}}
    """)

    # -------------------------------------------------------
    # PRESETS
    # -------------------------------------------------------
    st.header("✨ Quick Presets")
    preset = st.selectbox("Choose preset", ["None", "Translate", "Scale", "Rotate", "Shear X", "Shear Y"])

    if preset == "Translate":
        tx = st.number_input("tx", 0.0)
        ty = st.number_input("ty", 0.0)
        M = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])

    elif preset == "Scale":
        sx = st.number_input("Scale X", 1.0)
        sy = st.number_input("Scale Y", 1.0)
        M = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])

    elif preset == "Rotate":
        ang = st.slider("Angle (°)", -180, 180, 0)
        rad = np.radians(ang)
        M = np.array([[np.cos(rad), -np.sin(rad), 0],
                      [np.sin(rad), np.cos(rad), 0],
                      [0, 0, 1]])

    elif preset == "Shear X":
        sh = st.number_input("Shear factor", 0.0)
        M = np.array([[1, sh, 0], [0, 1, 0], [0, 0, 1]])

    elif preset == "Shear Y":
        sh = st.number_input("Shear factor", 0.0)
        M = np.array([[1, 0, 0], [sh, 1, 0], [0, 0, 1]])

    # -------------------------------------------------------
    # GRID TRANSFORM
    # -------------------------------------------------------
    st.header("📐 Transform Grid Points")

    pts = make_grid(10)
    transformed = apply_transform_points(pts, M)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pts[:, 0], pts[:, 1], s=10, label="Original", alpha=0.5)
    ax.scatter(transformed[:, 0], transformed[:, 1], s=10, label="Transformed", alpha=0.9)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.legend()
    ax.set_aspect("equal", "box")
    st.pyplot(fig)

    # -------------------------------------------------------
    # VECTOR TRANSFORM
    # -------------------------------------------------------
    st.header("➡ Vector Transformation")

    vx = st.number_input("Vector X", value=1.0)
    vy = st.number_input("Vector Y", value=0.0)

    v = np.array([vx, vy, 1])
    res = M @ v
    res = res / res[2]

    st.success(f"Transformed Vector: **({res[0]:.3f}, {res[1]:.3f})**")

    # -------------------------------------------------------
    # IMAGE TRANSFORM (Optional)
    # -------------------------------------------------------
    st.header("🖼 Transform Image (Optional)")

    uploaded = st.file_uploader("Upload Image (Optional)", type=["png", "jpg", "jpeg"])

    if uploaded:
        img = Image.open(uploaded)
        np_img = pil_to_np(img)

        st.image(img, caption="Original Image", use_container_width=True)

        if st.button("Apply Transform to Image"):
            st.info("Processing...")
            out = apply_transform_image(np_img, M)
            st.image(out, caption="Transformed Image", use_container_width=True)

