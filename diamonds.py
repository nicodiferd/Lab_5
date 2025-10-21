import pandas as pd
import numpy as np
import streamlit as st
import pickle
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Diamond Price Predictor",
    layout="wide"
)
# Title and description
st.title("Diamond Prices Indicator")
st.write("This is a machine learning application built to predict the price of a diamond based on provided parameters")
st.write("The model will learn from physical attributes such as carat weight, color, clarity, and dimensions, and generate accurate price predictions.")

# Load the trained model and encoders
@st.cache_resource
def load_model():
    """Load the trained Random Forest model and label encoders"""
    try:
        with open('diamond_price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        return model, encoders
    except FileNotFoundError:
        st.error("Model files not found! Please run the Jupyter notebook first to train the model.")
        st.stop()

model, encoders = load_model()

# Feature names
features = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]

# Helper function to encode categorical features
def encode_features(df, encoders):
    """Encode categorical features using label encoders"""
    df_encoded = df.copy()
    df_encoded['cut'] = encoders['cut'].transform(df['cut'])
    df_encoded['color'] = encoders['color'].transform(df['color'])
    df_encoded['clarity'] = encoders['clarity'].transform(df['clarity'])
    return df_encoded

# Helper function to calculate MAPE
def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# Helper function to calculate prediction intervals
def calculate_prediction_intervals(predictions, alpha=0.05):
    """Calculate prediction intervals based on MAPE

    Args:
        predictions: Array of predicted prices
        alpha: Significance level (default 0.05 for 95% confidence)

    Returns:
        lower_bound, upper_bound
    """
    # Use a conservative MAPE estimate for interval calculation
    # In practice, this would be calculated from validation data
    mape = 5.0  # Assuming 5% MAPE (can be adjusted based on model performance)

    # Calculate margin of error
    margin = (mape / 100) * predictions

    # Adjust for confidence level (z-score)
    z_score = 1.96 if alpha == 0.05 else (2.576 if alpha == 0.01 else 1.645)

    lower_bound = predictions - (z_score * margin)
    upper_bound = predictions + (z_score * margin)

    return lower_bound, upper_bound

# Sidebar for alpha adjustment
st.sidebar.header("Prediction Interval Settings")
alpha = st.sidebar.slider(
    "Alpha Significance Level",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.01,
    help="Adjust the significance level for prediction intervals. Lower values = wider intervals (more confidence)"
)

# Create tabs for different input methods
tab1, tab2 = st.tabs(["Manual Input", "CSV Upload"])

# TAB 1: Manual Input
with tab1:
    with st.expander("Enter Diamond Attributes", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            carat = st.number_input(
                "Carat Weight",
                min_value=0.0,
                max_value=10.0,
                value=0.30,
                step=0.01,
                help="Weight of the diamond in carats (e.g., 0.70)"
            )
            cut = st.selectbox(
                "Cut",
                ["Fair", "Good", "Very Good", "Premium", "Ideal"],
                index=4,
                help="Quality of the cut (Fair, Good, Very Good, Premium, Ideal)"
            )
            color = st.selectbox(
                "Color",
                ["D", "E", "F", "G", "H", "I", "J"],
                index=1,
                help="Diamond color from D (best) to J (worst)"
            )

        with col2:
            clarity = st.selectbox(
                "Clarity",
                ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
                index=4,
                help="A measurement of how clear the diamond is (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF (best))"
            )
            depth = st.number_input(
                "Depth",
                min_value=0.0,
                max_value=100.0,
                value=61.5,
                step=0.1,
                help="Total depth percentage = z / mean(x, y)"
            )
            table = st.number_input(
                "Table",
                min_value=0.0,
                max_value=100.0,
                value=55.0,
                step=0.1,
                help="Width of top of diamond relative to widest point"
            )

        with col3:
            x = st.number_input(
                "X (Length in mm)",
                min_value=0.0,
                max_value=10.0,
                value=4.30,
                step=0.01,
                help="Length in mm"
            )
            y = st.number_input(
                "Y (Width in mm)",
                min_value=0.0,
                max_value=10.0,
                value=4.35,
                step=0.01,
                help="Width in mm"
            )
            z = st.number_input(
                "Z (Depth in mm)",
                min_value=0.0,
                max_value=10.0,
                value=2.65,
                step=0.01,
                help="Depth in mm"
            )

    # Predict button
    if st.button("Predict Price", type="primary"):
        # Create DataFrame from manual input
        input_data = pd.DataFrame([{
            'carat': carat,
            'cut': cut,
            'color': color,
            'clarity': clarity,
            'depth': depth,
            'table': table,
            'x': x,
            'y': y,
            'z': z
        }])

        # Encode features
        input_encoded = encode_features(input_data, encoders)

        # Make prediction
        prediction = model.predict(input_encoded[features])[0]

        # Calculate prediction intervals
        lower, upper = calculate_prediction_intervals(np.array([prediction]), alpha)

        # Display results
        st.success("Prediction Complete!")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted Price", f"${prediction:,.2f}")
        with col2:
            st.metric("Lower Limit", f"${lower[0]:,.2f}")
        with col3:
            st.metric("Upper Limit", f"${upper[0]:,.2f}")

        st.info(f"With {confidence_level:.0f}% confidence, the diamond price is between **${lower[0]:,.2f}** and **${upper[0]:,.2f}**")

# TAB 2: CSV Upload
with tab2:
    with st.expander("Sample DataFrame Format", expanded=False):
        st.write("Your CSV file should have the following columns:")
        sample_df = pd.DataFrame({
            'carat': [0.23, 0.31, 0.29],
            'cut': ['Ideal', 'Good', 'Premium'],
            'color': ['E', 'J', 'I'],
            'clarity': ['SI2', 'SI2', 'VS2'],
            'depth': [61.5, 63.3, 62.4],
            'table': [55.0, 58.0, 58.0],
            'x': [3.95, 4.34, 4.20],
            'y': [3.98, 4.35, 4.23],
            'z': [2.43, 2.75, 2.63]
        })
        st.dataframe(sample_df, use_container_width=True)

    with st.expander("Upload Your CSV File", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload a CSV file containing diamond data with the columns shown above"
        )

        if uploaded_file is not None:
            try:
                # Read CSV
                df = pd.read_csv(uploaded_file)
                st.write("**Uploaded Data:**")
                st.dataframe(df.head(10), use_container_width=True)

                # Validate columns
                required_cols = ['carat', 'cut', 'color', 'clarity', 'depth', 'table', 'x', 'y', 'z']
                if not all(col in df.columns for col in required_cols):
                    st.error(f"Missing required columns! Your CSV must contain: {', '.join(required_cols)}")
                else:
                    # Encode features
                    df_encoded = encode_features(df, encoders)

                    # Make predictions
                    predictions = model.predict(df_encoded[features])

                    # Calculate prediction intervals
                    lower, upper = calculate_prediction_intervals(predictions, alpha)

                    # Add predictions to original dataframe
                    df['Predicted Price'] = predictions
                    df['Lower Prediction Limit'] = lower
                    df['Upper Prediction Limit'] = upper

                    st.success(f"Predicted prices for {len(df)} diamonds!")

                    # Display results
                    st.write("**Results with Prediction Intervals:**")
                    st.dataframe(df, use_container_width=True)

                    # Summary statistics
                    st.write("**Summary Statistics:**")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Diamonds", len(df))
                    with col2:
                        st.metric("Avg Predicted Price", f"${predictions.mean():,.2f}")
                    with col3:
                        st.metric("Min Price", f"${predictions.min():,.2f}")
                    with col4:
                        st.metric("Max Price", f"${predictions.max():,.2f}")

                    # Download results
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="diamond_predictions.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"Error processing file: {str(e)}")

# Visualizations Section
st.divider()
st.header("Model Performance Visualizations")

viz_tab1, viz_tab2, viz_tab3 = st.tabs([
    "Feature Importance",
    "Residual Analysis",
    "Prediction Accuracy"
    
])

with viz_tab1:
    st.subheader("Feature Importance")
    st.write("Shows which attributes have the most influence on diamond price predictions.")

    # Get feature importances
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values('Importance', ascending=True)

    # Create horizontal bar chart
    fig = px.bar(
        feature_importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Feature Importance - Random Forest Model',
        color='Importance',
        color_continuous_scale='Blues'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

with viz_tab2:
    st.subheader("Residual Histogram")
    st.write("Distribution of prediction errors. Ideally should be centered around 0.")
    st.image('images/residual_histogram.png')
    

with viz_tab3:
    st.subheader("Predicted vs Actual Scatter Plot")
    st.write("Visualizes how well predictions match actual values.")
    st.image('images/predicted_vs_actual.png')
    


# Unique Feature: Diamond Comparison Tool
st.divider()
st.header("Diamond Comparison Tool (Unique Feature)")
st.write("**Compare up to 3 diamonds side-by-side to find the best value.**")

with st.expander("Compare Diamonds", expanded=False):
    num_diamonds = st.radio("How many diamonds do you want to compare?", [2, 3], horizontal=True)

    # Create columns for each diamond
    cols = st.columns(num_diamonds)

    diamonds_data = []

    for i, col in enumerate(cols):
        with col:
            st.subheader(f"Diamond {i+1}")

            d_carat = st.number_input(f"Carat", 0.0, 10.0, 0.5 + i*0.2, 0.01, key=f"comp_carat_{i}")
            d_cut = st.selectbox(f"Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"],
                                index=min(i+2, 4), key=f"comp_cut_{i}")
            d_color = st.selectbox(f"Color", ["D", "E", "F", "G", "H", "I", "J"],
                                  index=min(i+1, 6), key=f"comp_color_{i}")
            d_clarity = st.selectbox(f"Clarity", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
                                    index=min(i+3, 7), key=f"comp_clarity_{i}")
            d_depth = st.number_input(f"Depth", 0.0, 100.0, 61.0 + i, 0.1, key=f"comp_depth_{i}")
            d_table = st.number_input(f"Table", 0.0, 100.0, 55.0 + i, 0.1, key=f"comp_table_{i}")
            d_x = st.number_input(f"X (mm)", 0.0, 10.0, 4.0 + i*0.5, 0.01, key=f"comp_x_{i}")
            d_y = st.number_input(f"Y (mm)", 0.0, 10.0, 4.0 + i*0.5, 0.01, key=f"comp_y_{i}")
            d_z = st.number_input(f"Z (mm)", 0.0, 10.0, 2.5 + i*0.3, 0.01, key=f"comp_z_{i}")

            diamonds_data.append({
                'name': f'Diamond {i+1}',
                'carat': d_carat,
                'cut': d_cut,
                'color': d_color,
                'clarity': d_clarity,
                'depth': d_depth,
                'table': d_table,
                'x': d_x,
                'y': d_y,
                'z': d_z
            })

    if st.button("Compare Diamonds", type="primary"):
        # Create comparison dataframe
        comparison_df = pd.DataFrame(diamonds_data)

        # Make predictions for all diamonds
        comparison_encoded = encode_features(comparison_df, encoders)
        predictions = model.predict(comparison_encoded[features])

        # Add predictions
        comparison_df['Predicted Price'] = predictions

        # Calculate value metrics
        comparison_df['Price per Carat'] = comparison_df['Predicted Price'] / comparison_df['carat']
        comparison_df['Quality Score'] = comparison_df.apply(
            lambda row: (
                ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'].index(row['cut']) * 2 +
                ['J', 'I', 'H', 'G', 'F', 'E', 'D'].index(row['color']) * 1.5 +
                ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF'].index(row['clarity']) * 1.5
            ) / 10, axis=1
        )
        comparison_df['Value Score'] = comparison_df['Quality Score'] / (comparison_df['Predicted Price'] / 1000)

        # Display results
        st.success("Comparison Complete!")

        # Metrics row
        metric_cols = st.columns(num_diamonds)
        for i, col in enumerate(metric_cols):
            with col:
                st.metric(
                    f"Diamond {i+1} Price",
                    f"${predictions[i]:,.2f}",
                    delta=f"{((predictions[i] - predictions.mean()) / predictions.mean() * 100):.1f}% vs avg"
                )

        # Detailed comparison table
        st.subheader("Detailed Comparison")

        # Transpose for better readability
        display_df = comparison_df[['name', 'Predicted Price', 'Price per Carat', 'Quality Score', 'Value Score']].copy()
        display_df['Predicted Price'] = display_df['Predicted Price'].apply(lambda x: f"${x:,.2f}")
        display_df['Price per Carat'] = display_df['Price per Carat'].apply(lambda x: f"${x:,.2f}")
        display_df['Quality Score'] = display_df['Quality Score'].apply(lambda x: f"{x:.2f}")
        display_df['Value Score'] = display_df['Value Score'].apply(lambda x: f"{x:.4f}")

        st.dataframe(display_df.set_index('name').T, use_container_width=True)

        # Best value recommendation
        best_value_idx = comparison_df['Value Score'].idxmax()
        best_price_idx = comparison_df['Predicted Price'].idxmin()
        best_quality_idx = comparison_df['Quality Score'].idxmax()

        st.subheader("Recommendations")
        rec_cols = st.columns(3)

        with rec_cols[0]:
            st.success(f"**Best Overall Value**\n\n{comparison_df.loc[best_value_idx, 'name']}")
        with rec_cols[1]:
            st.info(f"**Lowest Price**\n\n{comparison_df.loc[best_price_idx, 'name']}")
        with rec_cols[2]:
            st.warning(f"**Highest Quality**\n\n{comparison_df.loc[best_quality_idx, 'name']}")

        # Comparison chart
        fig = go.Figure()

        for i in range(len(comparison_df)):
            fig.add_trace(go.Bar(
                name=comparison_df.loc[i, 'name'],
                x=['Price', 'Price/Carat', 'Quality Score×1000', 'Value Score×10000'],
                y=[
                    comparison_df.loc[i, 'Predicted Price'],
                    comparison_df.loc[i, 'Price per Carat'],
                    comparison_df.loc[i, 'Quality Score'] * 1000,
                    comparison_df.loc[i, 'Value Score'] * 10000
                ]
            ))

        fig.update_layout(
            title="Diamond Comparison Metrics",
            barmode='group',
            height=500,
            yaxis_title="Value (normalized)"
        )

        st.plotly_chart(fig, use_container_width=True)
