# ----------------------------------------------------------------
# Import Libraries
# ----------------------------------------------------------------
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ----------------------------------------------------------------
# Load trained pipeline
# ----------------------------------------------------------------
pipeline = joblib.load("models/house_price_model.pkl")  # Pipeline complet avec scaler et encodage

# ----------------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Ames House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------
# Load External CSS
# ----------------------------------------------------------------
def load_css():
    with open("styles/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ----------------------------------------------------------------
# Header Section
# ----------------------------------------------------------------
st.markdown(
    """
    <div class="title-container animated">
        <h1 class="main-title">🏡 Ames House Price Prediction Dashboard</h1>
        <p class="subtitle">An interactive dashboard to explore the data and predict house prices in Ames</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ----------------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------------
@st.cache_data
def load_data(path: str):
    return pd.read_csv(path)

df = load_data("data/train.csv")

# ----------------------------------------------------------------
# Create Tabs
# ----------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["Exploration", "House Detail", "Prediction"])

# ===============================
# Tab 1: Exploration
# ===============================
with tab1:
    st.subheader("Exploration")
    
    # Numeric Variable Selection and Violin Plot
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if "Id" in num_cols: 
        num_cols.remove("Id")
    col_num = st.selectbox("Choose a Numeric Variable:", num_cols)
    
    fig_num = px.violin(df, y=col_num, points="all", box=True, color_discrete_sequence=["#3a3f9e"],
                        title=f"Distribution of {col_num}")
    fig_num.update_layout(
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        title=dict(x=0.5, font=dict(size=20)),  # Centrer le titre
        yaxis=dict(title=col_num)
    )
    st.plotly_chart(fig_num, use_container_width=True)

    # Scatterplot
    melted_df = df.melt(id_vars="SalePrice", value_vars=num_cols)
    fig_scatter = px.scatter(
        melted_df, x="value", y="SalePrice", color="variable",
        title="Relationship between Numerical Variables and Sale Price",
        labels={"value": "Value", "SalePrice": "Sale Price", "variable": "Variable"},
        color_discrete_sequence=px.colors.qualitative.Vivid
    )
    fig_scatter.update_layout(
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        title=dict(x=0.5, font=dict(size=20)),  # Centrer le titre
        xaxis=dict(title="Value"),
        yaxis=dict(title="SalePrice")
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Categorical analysis
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    col_cat = st.selectbox("Choose a Categorical Variable:", cat_cols)
    
    df_count = df[col_cat].value_counts().reset_index()
    df_count.columns = [col_cat, "Count"]
    
    fig_bar = px.bar(df_count, x=col_cat, y="Count", color_discrete_sequence=["#6f74d9"],
                     title=f"Barplot of {col_cat}")
    fig_bar.update_layout(
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        title=dict(x=0.5, font=dict(size=20)),  # Centrer le titre
        xaxis=dict(tickangle=-45)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    fig_box_cat = px.box(df, x=col_cat, y="SalePrice", points="all", color_discrete_sequence=["#3a3f9e"])
    fig_box_cat.update_traces(boxmean="sd", jitter=0.4, marker=dict(size=5, opacity=0.6, color="#6f74d9"))
    fig_box_cat.update_layout(
        title=dict(text=f"SalePrice by {col_cat}", x=0.5, font=dict(size=20, color="white")),  # Centrer le titre
        xaxis_title=col_cat,
        yaxis_title="SalePrice",
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(family="Segoe UI", size=14, color="white"),
        margin=dict(l=40, r=40, t=60, b=40),
        xaxis=dict(tickangle=-45)
    )
    st.plotly_chart(fig_box_cat, use_container_width=True)

    # Correlation Heatmap
    corr = df.corr(numeric_only=True)
    fig_heat = px.imshow(corr, text_auto=True, color_continuous_scale="Viridis",
                         origin='upper', title="Correlation Heatmap", width=800, height=900)
    fig_heat.update_layout(
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        title=dict(x=0.5, font=dict(size=20))  # Centrer le titre
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ===============================
# Tab 2: House Detail
# ===============================
with tab2:
    st.subheader("House Detail")
    house_id = st.selectbox("Select House ID:", df["Id"].unique())
    house_data = df[df["Id"] == house_id].iloc[0]

    st.markdown("### 🔑 Key Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Lot Area (sqft)", f"{house_data['LotArea']:,}")
    col2.metric("Year Built", int(house_data["YearBuilt"]))
    col3.metric("Overall Quality", int(house_data["OverallQual"]))

    col4, col5, col6 = st.columns(3)
    col4.metric("Living Area (sqft)", f"{house_data['GrLivArea']:,}")
    col5.metric("Garage Capacity", int(house_data["GarageCars"]))
    col6.metric("Full Bathrooms", int(house_data["FullBath"]))

    st.markdown("### 🛋️ Room Distribution")
    pie_data = {"Bedrooms": house_data["BedroomAbvGr"], "FullBath": house_data["FullBath"],
                "HalfBath": house_data["HalfBath"], "Kitchens": house_data["KitchenAbvGr"]}
    fig_pie = px.pie(values=list(pie_data.values()), names=list(pie_data.keys()), title="Room Distribution")
    st.plotly_chart(fig_pie, use_container_width=True)
    st.info("👉 Shows number of bedrooms, bathrooms, kitchens.")
    # -------------------------
    # Horizontal bar chart: surfaces
    # -------------------------
    st.markdown("### 📐 Surface Comparison")

    surface_data = {
        "1st Floor": house_data["1stFlrSF"],
        "2nd Floor": house_data["2ndFlrSF"],
        "Basement": house_data["TotalBsmtSF"],
        "Living Area": house_data["GrLivArea"]
    }

    fig_bar = px.bar(
        x=list(surface_data.values()),
        y=list(surface_data.keys()),
        orientation="h",
        title="Main Surfaces (in sqft)",
        text_auto=True
    )

    st.plotly_chart(fig_bar, use_container_width=True)
    st.info("👉 This graph compares the areas of the different levels of the house.")
     
# ===============================
# Tab 3: Prediction
# ===============================
with tab3:
    st.subheader("🏠 House Price Prediction")
    st.markdown(
        "Fill in the details of the house to predict its sale price. "
        "Make sure to enter realistic values for accurate predictions."
    )

    # 🔹 Encadrer le formulaire dans un container
    with st.container():
        st.markdown("### 📝 Enter House Features", unsafe_allow_html=True)

        with st.form("prediction_form"):
            # Organiser les inputs en colonnes pour plus de lisibilité
            col1, col2, col3 = st.columns(3)
            
            with col1:
                id_input = st.number_input("🏷️ House ID", min_value=1, step=1)
                ms_subclass = st.selectbox("🏠 MSSubClass", df["MSSubClass"].unique())
                lot_area = st.number_input("📏 Lot Area (sqft)", min_value=1300, max_value=215245, value=8000, step=100)
                overall_qual = st.slider("⭐ Overall Quality", 1, 10, 5)
            
            with col2:
                overall_cond = st.slider("🛠️ Overall Condition", 1, 10, 5)
                year_built = st.number_input("🏗️ Year Built", min_value=1872, max_value=2010, value=1970, step=1)
                gr_liv_area = st.number_input("🏢 Living Area (GrLivArea)", min_value=334, max_value=5642, value=1500, step=50)
                garage_cars = st.number_input("🚗 Garage Cars", min_value=0, max_value=4, value=2, step=1)
            
            with col3:
                garage_area = st.number_input("🚘 Garage Area", min_value=0, max_value=1418, value=500, step=10)
                total_bsmt_sf = st.number_input("🏠 Total Basement SF", min_value=0, max_value=6110, value=800, step=10)
                full_bath = st.number_input("🛁 Full Bathrooms", min_value=0, max_value=3, value=2, step=1)
                kitchen_abv_gr = st.number_input("🍽️ Kitchen Above Grade", min_value=0, max_value=3, value=1, step=1)
            
            # En bas du formulaire
            kitchen_qual = st.selectbox("🍴 Kitchen Quality", ["Po","Fa","TA","Gd","Ex"], index=2)
            submit_button = st.form_submit_button(label="Predict Price 💰")

        if submit_button:
            # Créer DataFrame pour la prédiction
            new_data = pd.DataFrame({
                "Id": [id_input],
                "MSSubClass": [ms_subclass],
                "LotArea": [lot_area],
                "OverallQual": [overall_qual],
                "OverallCond": [overall_cond],
                "YearBuilt": [year_built],
                "GrLivArea": [gr_liv_area],
                "GarageCars": [garage_cars],
                "GarageArea": [garage_area],
                "TotalBsmtSF": [total_bsmt_sf],
                "FullBath": [full_bath],
                "KitchenAbvGr": [kitchen_abv_gr],
                "KitchenQual": [kitchen_qual],
            })

            # 🔹 Encoder ordinal
            ordinal_mapping = {"Po":0,"Fa":1,"TA":2,"Gd":3,"Ex":4}
            new_data["KitchenQual"] = new_data["KitchenQual"].map(ordinal_mapping)

            # 🔹 One-hot encode
            new_data = pd.get_dummies(new_data)
            
            # 🔹 Aligner colonnes
            model_columns = pipeline.feature_names_in_
            missing_cols = set(model_columns) - set(new_data.columns)
            for c in missing_cols:
                new_data[c] = 0
            new_data = new_data[model_columns]

            # 🔹 Prediction
            predicted_price = pipeline.predict(new_data)[0]
            st.success(f"💰 Predicted Sale Price: ${predicted_price:,.2f}")

