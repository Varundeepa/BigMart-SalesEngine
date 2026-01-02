import streamlit as st          # Streamlit framework to build interactive web apps using Python (no frontend/UI needed)
import pandas as pd             # Pandas for data handling (DataFrame creation)
import joblib                   # Joblib to load the saved ML model

model = joblib.load("bigmart_model.pkl")   # Load trained BigMart sales prediction model

# Configure Streamlit app settings (title, icon, layout)
st.set_page_config(
    page_title="BigMart Sales Prediction",
    page_icon="🛒",
    layout='centered'
)

# Main title of the application
st.title("🛒 Bigmart Sales Prediction APP")

# Description shown below the title
st.markdown("""
This app is going to predict ***Item Outlet Sales*** based on the 
input values I provide, Once done click ***Predict Sales*** button
""")

# Create a form so all inputs are submitted together
with st.form("input_form"):
    st.header("Enter Product & Outlet Details")

    # Split screen into two columns
    col1, col2 = st.columns(2)

    # First column inputs (numerical + one categorical)
    with col1:
        item_weight = st.number_input(
            "Item Weight", min_value=0.0, step=0.1
        )  # Weight of the product

        item_visibility = st.number_input(
            "Item Visibility", min_value=0.0, step=0.001
        )  # Visibility percentage of item in store

        item_mrp = st.number_input(
            "Item MRP", min_value=0.0, step=0.5
        )  # Maximum Retail Price

        outlet_age = st.number_input(
            "Outlet Age", min_value=0, step=1
        )  # Age of outlet in years

        outlet_location_score = st.selectbox(
            "Outlet Location Score", [1, 2, 3]
        )  # Location score (1=low, 3=high)

    # Second column inputs (categorical features)
    with col2:
        item_type = st.text_input(
            "Item Type (e.g 'Dairy', 'Meat')"
        )  # Type of product

        item_category = st.selectbox(
            "Item Category", ["FD", "DR", "NC"]
        )  # Food, Drinks, Non-Consumable

        outlet_size = st.selectbox(
            "Outlet Size", ['Small', "Medium", "High"]
        )  # Physical size of outlet

        outlet_location_type = st.selectbox(
            "Outlet Location Type", ['Tier 1', 'Tier 2', 'Tier 3']
        )  # City tier classification

        outlet_type = st.selectbox(
            "Outlet Type",
            [
                'Supermarket Type1',
                'Grocery Store',
                'Supermarket Type2',
                "Supermarket Type3	"
            ]
        )  # Type of outlet

        Outlet_Identifier = st.selectbox(
            "Outlet Identifier",
            [
                'OUT027', 'OUT013', 'OUT035', 'OUT049', 'OUT046',
                'OUT045', 'OUT018', 'OUT017', 'OUT010', 'OUT019'
            ]
        )  # Unique outlet ID

    # Submit button for form
    submitted = st.form_submit_button("Predict Sales")

# If user clicks Predict Sales
if submitted:
    # Convert user inputs into DataFrame (same structure as training data)
    input_df = pd.DataFrame({
        "Item_Weight": [item_weight],
        "Item_Visibility": [item_visibility],
        "Item_MRP": [item_mrp],
        "Outlet_age": [outlet_age],
        "Outlet_Location_Score": [outlet_location_score],
        "Item_Type": [item_type],
        "Item_Category": [item_category],
        "Outlet_Size": [outlet_size],
        "Outlet_Location_Type": [outlet_location_type],
        "Outlet_Type": [outlet_type],
        "Outlet_Identifier": [Outlet_Identifier]
    })

    # Make prediction using trained model
    pred = model.predict(input_df)[0]

    # Display prediction result
    st.success(f" Predicted Sales: Rs. {pred:.2f}")

    # Celebration animation 🎉
    st.balloons()
