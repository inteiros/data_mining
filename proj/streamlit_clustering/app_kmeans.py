import streamlit as st
from sklearn.cluster import KMeans
import numpy as np
from PIL import Image
import io

def aplicar_kmeans(imagem, k):
    """Aplica o algoritmo KMeans em uma imagem com suporte a 3 ou 4 canais."""
    img_array = np.array(imagem)
    original_shape = img_array.shape
    num_channels = original_shape[-1] if len(original_shape) == 3 else 1

    if len(original_shape) == 3 and (num_channels == 3 or num_channels == 4):
        # Redimensionar para um array 2D de pixels e suas características de cor
        pixels = img_array.reshape(-1, num_channels)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(pixels)
        clustered_pixels = kmeans.labels_.reshape(original_shape[:2])
        # Criar uma nova imagem com as cores dos clusters
        clustered_image_array = np.zeros_like(img_array[:, :, :3]) # Trata saída como RGB
        cluster_centers_rgb = kmeans.cluster_centers_[:, :3].astype(int) # Considera apenas os 3 primeiros canais para cor

        for i in range(k):
            mask = (clustered_pixels == i)
            clustered_image_array[mask] = cluster_centers_rgb[i]

        clustered_image = Image.fromarray(clustered_image_array.astype(np.uint8))
        return clustered_image
    elif len(original_shape) == 2:
        st.error("A imagem precisa ter pelo menos 3 canais para agrupamento de cores.")
        return None
    elif len(original_shape) == 3 and num_channels != 3 and num_channels != 4:
        st.error(f"A imagem possui {num_channels} canais. Espera-se 3 (RGB) ou 4 (RGBA).")
        return None
    else:
        st.error("Formato de imagem não reconhecido.")
        return None

def converter_para_bytes(img):
    """Converte uma imagem PIL para bytes."""
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()
    return img_byte_arr

st.title("Agrupamento de Pixels em Imagens de Satélite com KMeans")

uploaded_file = st.file_uploader("Carregue uma imagem de satélite (formato PNG, JPG):", type=["png", "jpg"])

if uploaded_file is not None:
    try:
        original_image = Image.open(uploaded_file)
        st.subheader("Imagem Original")
        st.image(original_image, use_column_width=True)

        k = st.slider("Número de Clusters (k):", min_value=2, max_value=20, value=5, step=1)

        if st.button("Aplicar KMeans"):
            with st.spinner(f"Aplicando KMeans com k={k}..."):
                clustered_image = aplicar_kmeans(original_image, k)

            if clustered_image:
                st.subheader(f"Imagem Agrupada (k={k})")
                col1, col2 = st.columns(2)
                with col1:
                    st.image(original_image, caption="Original", use_column_width=True)
                with col2:
                    st.image(clustered_image, caption=f"Agrupada (k={k})", use_column_width=True)

                download_bytes = converter_para_bytes(clustered_image)
                st.download_button(
                    label="Baixar Imagem Agrupada",
                    data=download_bytes,
                    file_name=f"imagem_agrupada_k{k}.png",
                    mime="image/png"
                )

    except Exception as e:
        st.error(f"Ocorreu um erro ao processar a imagem: {e}")