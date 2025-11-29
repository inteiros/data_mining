import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Configuração da página
st.set_page_config(
    page_title="Classificador de Vinhos com Explicabilidade",
    page_icon="🍷",
    layout="wide"
)

# Título e descrição
st.title("🍷 Classificador de Vinhos com Explicabilidade")
st.markdown("""
Esta aplicação permite classificar amostras de vinho usando um modelo de Machine Learning pré-treinado.
Além disso, fornece explicações sobre as predições usando SHAP e LIME.
""")

# Sidebar para upload do modelo e configurações
st.sidebar.header("Configurações")

# Upload do modelo
uploaded_model = st.sidebar.file_uploader("Carregar modelo treinado (.pkl)", type=['pkl'])

# Função para carregar o dataset Wine (para referência e explicabilidade)
@st.cache_data
def load_wine_data():
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    X = df.drop('target', axis=1)
    y = df['target']
    return X, y, wine.feature_names, wine.target_names

# Carregar dados do Wine
X, y, feature_names, target_names = load_wine_data()

# Função para criar um modelo de exemplo caso o usuário não faça upload
@st.cache_resource
def create_example_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# Carregar modelo
model = None
if uploaded_model is not None:
    try:
        model = pickle.load(uploaded_model)
        st.sidebar.success("✅ Modelo carregado com sucesso!")
    except Exception as e:
        st.sidebar.error(f"❌ Erro ao carregar o modelo: {e}")
else:
    st.sidebar.warning("⚠️ Nenhum modelo carregado. Usando modelo de exemplo.")
    model = create_example_model()

# Função para obter os valores mínimos e máximos de cada feature
@st.cache_data
def get_feature_ranges(X):
    return {feature: (X[feature].min(), X[feature].max()) for feature in X.columns}

feature_ranges = get_feature_ranges(X)

# Interface para entrada de dados via sliders
st.header("Insira os valores para classificação")

# Criar layout com 3 colunas para os sliders
col1, col2, col3 = st.columns(3)

# Distribuir os sliders entre as colunas
user_input = {}
columns = [col1, col2, col3]
for i, feature in enumerate(feature_names):
    col_idx = i % 3
    with columns[col_idx]:
        min_val, max_val = feature_ranges[feature]
        # Ajustar o step para ser proporcional ao range
        step = (max_val - min_val) / 100
        user_input[feature] = st.slider(
            f"{feature}",
            min_value=float(min_val),
            max_value=float(max_val),
            value=float(X[feature].mean()),
            step=float(step),
            format="%.2f"
        )

# Botão para realizar a classificação
predict_button = st.button("Classificar Amostra", type="primary")

# Criar DataFrame com os valores de entrada
input_df = pd.DataFrame([user_input])

# Seção para exibir resultados e explicabilidade
if predict_button and model is not None:
    st.header("Resultados da Classificação")
    
    # Fazer a predição
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    
    # Exibir resultado da classificação
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Classificação")
        st.info(f"**Classe Predita:** {target_names[prediction]} (Classe {prediction})")
        
        # Mostrar probabilidades para cada classe
        st.subheader("Probabilidades por Classe")
        prob_df = pd.DataFrame({
            'Classe': target_names,
            'Probabilidade': probabilities
        })
        st.dataframe(prob_df)
        
        # Gráfico de barras para probabilidades
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(target_names, probabilities, color=['#FF9999', '#66B2FF', '#99FF99'])
        ax.set_xlabel('Classe de Vinho')
        ax.set_ylabel('Probabilidade')
        ax.set_title('Probabilidades por Classe')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Valores Inseridos")
        st.dataframe(input_df)
    
    # Seção de Explicabilidade
    st.header("Explicabilidade do Modelo")
    
    # Tabs para SHAP e LIME
    tab1, tab2 = st.tabs(["Explicações SHAP", "Explicações LIME"])
    
    # Substitua o seu bloco if por este código final
    with tab1:
        st.subheader("SHAP (SHapley Additive exPlanations)")

        if hasattr(model, 'estimators_'):  # Para modelos baseados em árvores
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_df)

            # Explicação local (para a predição atual)
            st.write("### Explicação Local (Force Plot)")
            st.write("Este gráfico mostra como cada característica contribui para empurrar o valor base para a predição final.")

            # Fatiando o array 3D da maneira correta
            shap_values_for_plot = shap_values[0, :, prediction]
            
            # O base_value também precisa ser selecionado corretamente
            base_value_for_plot = explainer.expected_value[prediction]

            fig_force, ax = plt.subplots()
            shap.force_plot(
                base_value=base_value_for_plot,
                shap_values=shap_values_for_plot,
                features=input_df.iloc[0],
                feature_names=feature_names,
                matplotlib=True,
                show=False
            )
            st.pyplot(plt.gcf()) # Pegamos a figura atual criada pelo SHAP e mostramos no Streamlit
            plt.close()          # Fechamos a figura para limpar o estado do Matplotlib


            # Explicação global (para o modelo como um todo)
            st.write("### Explicação Global (Summary Plot)")
            st.write("Este gráfico mostra a importância média de cada característica no modelo.")
            
            X_sample = X.sample(min(100, len(X)), random_state=42)
            shap_values_sample = explainer.shap_values(X_sample)

            fig_summary, ax_summary = plt.subplots()
            # Para o summary plot, precisamos dos SHAP values de uma classe específica
            # para todas as amostras
            shap.summary_plot(
                shap_values_sample[:, :, prediction], 
                X_sample,
                feature_names=feature_names,
                show=False
            )
            st.pyplot(fig_summary)
            
        
            
        else:
            # Para modelos não baseados em árvores
            explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X, 10))
            shap_values = explainer.shap_values(input_df)
            
            # Explicação local
            st.write("### Explicação Local (Force Plot)")
            fig_force = plt.figure(figsize=(12, 4))
            shap.force_plot(
                explainer.expected_value[prediction], 
                shap_values[prediction][0], 
                input_df, 
                feature_names=feature_names,
                matplotlib=True,
                show=False
            )
            st.pyplot(fig_force)
            
            # Explicação global
            st.write("### Explicação Global (Summary Plot)")
            X_sample = X.sample(min(100, len(X)))
            shap_values_sample = explainer.shap_values(X_sample)
            
            fig_summary = plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values_sample[prediction], 
                X_sample, 
                feature_names=feature_names,
                show=False
            )
            st.pyplot(fig_summary)
    
    with tab2:
        st.subheader("LIME (Local Interpretable Model-agnostic Explanations)")
        
        # Criar o explainer LIME
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            X.values,
            feature_names=feature_names,
            class_names=target_names,
            mode='classification'
        )
        
        # Gerar explicação
        lime_exp = lime_explainer.explain_instance(
            input_df.values[0], 
            model.predict_proba, 
            num_features=len(feature_names)
        )
        
        # Mostrar explicação como figura
        st.write("### Explicação Local LIME")
        st.write("Este gráfico mostra as características que mais influenciaram a predição para esta amostra específica.")
        
        # Converter a explicação LIME para uma figura
        fig_lime = lime_exp.as_pyplot_figure()
        st.pyplot(fig_lime)
        
        # Mostrar os pesos das features
        st.write("### Pesos das Características")
        lime_weights = lime_exp.as_list()
        lime_df = pd.DataFrame(lime_weights, columns=['Característica', 'Peso'])
        st.dataframe(lime_df)

# Instruções de uso
with st.expander("Como usar esta aplicação"):
    st.markdown("""
    ### Instruções de Uso:
    
    1. **Carregar Modelo**: Faça upload do seu modelo treinado (.pkl) na barra lateral.
    2. **Inserir Valores**: Ajuste os sliders para definir os valores das características do vinho.
    3. **Classificar**: Clique no botão "Classificar Amostra" para obter a predição.
    4. **Interpretar Resultados**: Analise a classe predita e as probabilidades.
    5. **Explorar Explicabilidade**: Veja as explicações SHAP e LIME para entender como o modelo chegou à decisão.
    
    ### Sobre o Dataset Wine:
    
    O dataset Wine contém resultados de análises químicas de vinhos cultivados na mesma região da Itália, 
    mas derivados de três cultivares diferentes. A análise determinou as quantidades de 13 constituintes 
    encontrados em cada um dos três tipos de vinhos.
    
    ### Sobre as Ferramentas de Explicabilidade:
    
    - **SHAP**: Atribui a cada característica um valor de importância para uma predição específica.
    - **LIME**: Cria um modelo interpretável localmente que aproxima o comportamento do modelo original.
    """)

# Rodapé
st.markdown("---")
st.markdown("Desenvolvido para a disciplina de Mineração de Dados | Mestrado em Computação")
