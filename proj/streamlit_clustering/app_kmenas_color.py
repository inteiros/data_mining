import streamlit as st
from sklearn.cluster import KMeans
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap

def aplicar_kmeans(imagem_array, k):
    """Aplica o algoritmo KMeans em um array de imagem."""
    original_shape = imagem_array.shape
    num_channels = original_shape[-1] if len(original_shape) == 3 else 1

    if len(original_shape) == 3 and (num_channels == 3 or num_channels == 4):
        pixels = imagem_array.reshape(-1, num_channels)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(pixels)
        clustered_pixels = kmeans.labels_.reshape(original_shape[:2])
        return clustered_pixels, kmeans.cluster_centers_
    elif len(original_shape) == 2:
        st.error("A imagem precisa ter pelo menos 3 canais para agrupamento de cores.")
        return None, None
    elif len(original_shape) == 3 and num_channels != 3 and num_channels != 4:
        st.error(f"A imagem possui {num_channels} canais. Espera-se 3 (RGB) ou 4 (RGBA).")
        return None, None
    else:
        st.error("Formato de imagem não reconhecido.")
        return None, None

def colorir_clusters_colormap(clustered_pixels, k, colormap_name):
    """Coloriza a imagem usando um mapa de cores."""
    height, width = clustered_pixels.shape
    cmap = get_cmap(colormap_name, k)
    colored_array = cmap(clustered_pixels / (k - 1) if k > 1 else clustered_pixels)
    colored_array_rgb = (colored_array[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(colored_array_rgb)

def converter_para_bytes(img):
    """Converte uma imagem PIL para bytes."""
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()
    return img_byte_arr

st.title("Agrupamento de Pixels em Imagens com KMeans")

uploaded_file = st.file_uploader("Carregue uma imagem (formato PNG, JPG, TIFF com 3 ou 4 canais):", type=["png", "jpg", "tif", "tiff"])

colormap_options = ['viridis', 'plasma', 'inferno', 'magma', 'cividis']
selected_colormap = st.selectbox(
    "Mapa de Cores para Visualização dos Clusters:",
    colormap_options
)

if uploaded_file is not None:
    try:
        original_image = Image.open(uploaded_file)
        img_array = np.array(original_image)
        st.subheader("Imagem Original")
        st.image(original_image, use_column_width=True)

        k = st.slider("Número de Clusters (k):", min_value=2, max_value=20, value=5, step=1)

        if st.button("Aplicar KMeans"):
            with st.spinner(f"Aplicando KMeans com k={k}..."):
                clustered_pixels, _ = aplicar_kmeans(img_array, k)

            if clustered_pixels is not None:
                with st.spinner(f"Colorindo a imagem com o mapa de cores '{selected_colormap}'..."):
                    clustered_image = colorir_clusters_colormap(clustered_pixels, k, selected_colormap)

                if clustered_image:
                    st.subheader(f"Imagem Agrupada (k={k}, Mapa de Cores: {selected_colormap})")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(original_image, caption="Original", use_column_width=True)
                    with col2:
                        st.image(clustered_image, caption=f"Agrupada (k={k})", use_column_width=True)

                    download_bytes = converter_para_bytes(clustered_image)
                    st.download_button(
                        label="Baixar Imagem Agrupada",
                        data=download_bytes,
                        file_name=f"imagem_agrupada_k{k}_{selected_colormap}.png",
                        mime="image/png"
                    )

    except Exception as e:
        st.error(f"Ocorreu um erro ao processar a imagem: {e}")