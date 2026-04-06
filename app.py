import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="AI-Powered Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS with modern design
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    .stApp {
        background: transparent;
    }
    
    .hero-section {
        background: white;
        border-radius: 20px;
        padding: 3rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .hero-title {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .hero-subtitle {
        font-size: 1.3rem;
        color: #64748b;
        font-weight: 400;
    }
    
    .card {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin-bottom: 1.5rem;
        transition: transform 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 1.5rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #1e293b;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    .status-safe {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.4);
    }
    
    .status-threat {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 8px 20px rgba(239, 68, 68, 0.4);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.8rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    .sidebar .sidebar-content {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
    }
    
    .stNumberInput>div>div>input, .stSelectbox>div>div>select, .stTextInput>div>div>input {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        padding: 0.6rem;
        transition: border-color 0.3s ease;
    }
    
    .stNumberInput>div>div>input:focus, .stSelectbox>div>div>select:focus, .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }
    
    div[data-testid="stExpander"] {
        background: white;
        border-radius: 10px;
        border: 2px solid #e2e8f0;
    }
    
    .info-badge {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and preprocessors
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("artifacts/model.joblib")
        scaler = joblib.load("artifacts/scaler.joblib")
        label_encoder = joblib.load("artifacts/label_encoders.joblib")
        feature_names = joblib.load("artifacts/feature_names.joblib")
        return model, scaler, label_encoder, feature_names
    except Exception as e:
        st.error(f"⚠️ Error loading model artifacts: {str(e)}")
        st.info("📁 Please ensure all files are in the 'artifacts' folder:\n- model.joblib\n- scaler.joblib\n- label_encoders.joblib\n- feature_names.joblib")
        return None, None, None, None

def main():
    # Hero Section
    st.markdown("""
        <div class="hero-section">
            <div class="hero-title">🛡️Network Intrusion Detection System</div>
            <div class="hero-subtitle">Real-time Intrusion Detection powered by Machine Learning</div>
        </div>
    """, unsafe_allow_html=True)
    
    # Load artifacts
    model, scaler, label_encoder, feature_names = load_artifacts()
    
    if model is None:
        return
    
    # Get expected columns
    expected_columns = feature_names.columns.tolist()
    service_features = [col.replace('service_', '') for col in expected_columns if col.startswith('service_')]
    traffic_features = [col.replace('traffic_direction_', '') for col in expected_columns if col.startswith('traffic_direction_')]
    
    # Sidebar with modern design
    with st.sidebar:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image("https://img.icons8.com/fluency/96/000000/security-checked.png", width=80)
        st.markdown("### 🤖 Model Intelligence")
        
        st.markdown(f"""
            <div style='background: #f1f5f9; padding: 1rem; border-radius: 10px; margin: 1rem 0;'>
                <div style='color: #475569; font-size: 0.9rem; margin-bottom: 0.5rem;'>MODEL TYPE</div>
                <div style='font-size: 1.2rem; font-weight: 600; color: #1e293b;'>Random Forest</div>
            </div>
            <div style='background: #f1f5f9; padding: 1rem; border-radius: 10px; margin: 1rem 0;'>
                <div style='color: #475569; font-size: 0.9rem; margin-bottom: 0.5rem;'>ATTACK CLASSES</div>
                <div style='font-size: 1.2rem; font-weight: 600; color: #1e293b;'>{len(label_encoder.classes_)}</div>
            </div>
            <div style='background: #f1f5f9; padding: 1rem; border-radius: 10px; margin: 1rem 0;'>
                <div style='color: #475569; font-size: 0.9rem; margin-bottom: 0.5rem;'>FEATURES</div>
                <div style='font-size: 1.2rem; font-weight: 600; color: #1e293b;'>{len(expected_columns)}</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 🎯 Detected Threats")
        
        # Display attack types in a scrollable container
        st.markdown('<div style="max-height: 300px; overflow-y: auto;">', unsafe_allow_html=True)
        for i, attack in enumerate(label_encoder.classes_, 1):
            st.markdown(f"<span class='info-badge'>{attack}</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main content area - Tab selection
    tab1, tab2 = st.tabs(["🔍 Single Record Analysis", "📁 Batch CSV Analysis"])
    
    # TAB 1: Single Record Analysis
    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-header">🔍 Network Traffic Analysis</div>', unsafe_allow_html=True)
        st.write("Configure network parameters to analyze potential security threats")
    
        
        # Initialize input dictionary
        input_dict = {}
        
        # Connection Metrics Section
        st.markdown('<div style="margin-top: 2rem;"><div class="feature-icon">📊</div><h3>Connection Metrics</h3></div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            input_dict['id.orig_p'] = st.number_input("🔌 Source Port", 
                                                       min_value=0, max_value=65535, value=49152, 
                                                       help="Port number of the originator")
            input_dict['duration'] = st.number_input("⏱️ Duration (sec)", 
                                                      min_value=0.0, value=0.5, step=0.1,
                                                      help="Connection duration in seconds")
            input_dict['orig_pkts'] = st.number_input("📤 Originator Packets", 
                                                       min_value=0, value=10,
                                                       help="Number of packets sent by originator")
        
        with col2:
            input_dict['id.resp_p'] = st.number_input("🎯 Destination Port", 
                                                       min_value=0, max_value=65535, value=80,
                                                       help="Port number of the responder")
            input_dict['orig_bytes'] = st.number_input("📦 Originator Bytes", 
                                                        min_value=0, value=1000,
                                                        help="Number of bytes sent by originator")
            input_dict['resp_pkts'] = st.number_input("📥 Responder Packets", 
                                                       min_value=0, value=15,
                                                       help="Number of packets sent by responder")
        
        with col3:
            input_dict['resp_bytes'] = st.number_input("📦 Responder Bytes", 
                                                        min_value=0, value=2000,
                                                        help="Number of bytes sent by responder")
            input_dict['orig_ip_bytes'] = st.number_input("🌐 Orig IP Bytes", 
                                                           min_value=0, value=1500,
                                                           help="IP level bytes from originator")
            input_dict['resp_ip_bytes'] = st.number_input("🌐 Resp IP Bytes", 
                                                           min_value=0, value=2500,
                                                           help="IP level bytes from responder")
        
        # Protocol & Service Section
        st.markdown('<div style="margin-top: 2rem;"><div class="feature-icon">🔧</div><h3>Protocol & Service Configuration</h3></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if service_features:
                selected_service = st.selectbox("🌐 Service", [''] + service_features, 
                                               help="Application protocol")
            else:
                selected_service = st.text_input("🌐 Service", value="http")
            
            input_dict['conn_state'] = st.selectbox("🔗 Connection State", 
                                                    ['SF', 'S0', 'REJ', 'RSTO', 'RSTR', 'S1', 'S2', 'S3', 'SH', 'SHR'],
                                                    help="Connection state flag")
        
        with col2:
            if traffic_features:
                selected_traffic = st.selectbox("🔄 Traffic Direction", [''] + traffic_features,
                                               help="Direction of traffic flow")
            else:
                selected_traffic = st.text_input("🔄 Traffic Direction", value="L2R")
            
            input_dict['proto'] = st.selectbox("📡 Protocol", ['tcp', 'udp', 'icmp'],
                                              help="Transport layer protocol")
        
        # Additional Metrics
        st.markdown('<div style="margin-top: 2rem;"><div class="feature-icon">📈</div><h3>Additional Parameters</h3></div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            input_dict['missed_bytes'] = st.number_input("❌ Missed Bytes", min_value=0, value=0)
        
        with col2:
            input_dict['history'] = st.text_input("📜 History", value="Dd")
        
        with col3:
            input_dict['local_orig'] = st.selectbox("🏠 Local Originator", [True, False])
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Analyze Button
        st.markdown('<div style="text-align: center; margin: 2rem 0;">', unsafe_allow_html=True)
        analyze_btn = st.button("🔍 ANALYZE TRAFFIC", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        if analyze_btn:
            with st.spinner('🔄 Analyzing network traffic...'):
                try:
                    # Create DataFrame
                    df = pd.DataFrame([input_dict])
                    df['service'] = selected_service if selected_service else 'Unknown'
                    df['traffic_direction'] = selected_traffic if selected_traffic else 'L2R'
                    
                    # One-hot encode
                    categorical_cols = ['service', 'traffic_direction']
                    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
                    
                    # Align with expected columns
                    for col in expected_columns:
                        if col not in df_encoded.columns:
                            df_encoded[col] = 0
                    
                    df_encoded = df_encoded[expected_columns]
                    
                    # Identify column types
                    numerical_cols = [col for col in expected_columns 
                                    if not col.startswith('service_') 
                                    and not col.startswith('traffic_direction_')]
                    
                    categorical_cols_encoded = [col for col in expected_columns 
                                              if col.startswith('service_') 
                                              or col.startswith('traffic_direction_')]
                    
                    # Scale numerical columns
                    df_scaled_numerical = scaler.transform(df_encoded[numerical_cols].values)
                    
                    # Combine scaled numerical with categorical
                    df_scaled = np.concatenate([
                        df_scaled_numerical,
                        df_encoded[categorical_cols_encoded].values
                    ], axis=1)
                    
                    all_cols_ordered = numerical_cols + categorical_cols_encoded
                    df_final = pd.DataFrame(df_scaled, columns=all_cols_ordered)
                    df_final = df_final[expected_columns].values
                    
                    # Make prediction
                    prediction = model.predict(df_final)[0]
                    probabilities = model.predict_proba(df_final)[0]
                    
                    predicted_attack = label_encoder.inverse_transform([prediction])[0]
                    confidence = probabilities[prediction] * 100
                    
                    # Results Section
                    st.markdown('<div class="card" style="margin-top: 2rem;">', unsafe_allow_html=True)
                    st.markdown('<div class="section-header">🎯 Detection Results</div>', unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        if predicted_attack.lower() in ['benign', 'normal']:
                            st.markdown('<div class="status-safe">✅ SAFE CONNECTION</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="status-threat">⚠️ THREAT DETECTED</div>', unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Attack Type</div>
                                <div class="metric-value">{predicted_attack}</div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Confidence</div>
                                <div class="metric-value">{confidence:.1f}%</div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    # Probability Distribution
                    st.markdown('<div style="margin-top: 2rem;"><div class="section-header">📊 Threat Probability Analysis</div></div>', unsafe_allow_html=True)
                    
                    prob_df = pd.DataFrame({
                        'Attack Type': label_encoder.inverse_transform(range(len(probabilities))),
                        'Probability': probabilities * 100
                    }).sort_values('Probability', ascending=False)
                    
                    top_10 = prob_df.head(10)
                    
                    fig = go.Figure(go.Bar(
                        x=top_10['Probability'],
                        y=top_10['Attack Type'],
                        orientation='h',
                        marker=dict(
                            color=top_10['Probability'],
                            colorscale='RdYlGn_r',
                            showscale=True,
                            colorbar=dict(title="Probability %")
                        ),
                        text=top_10['Probability'].apply(lambda x: f'{x:.2f}%'),
                        textposition='auto',
                    ))
                    
                    fig.update_layout(
                        title="Top 10 Attack Type Probabilities",
                        xaxis_title="Probability (%)",
                        yaxis_title="Attack Type",
                        height=500,
                        template="plotly_white",
                        font=dict(family="Inter, sans-serif")
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Expandable sections
                    with st.expander("📋 View Input Summary"):
                        summary_df = pd.DataFrame({
                            'Feature': list(input_dict.keys()) + ['service', 'traffic_direction'],
                            'Value': list(input_dict.values()) + [selected_service, selected_traffic]
                        })
                        st.dataframe(summary_df, use_container_width=True)
                    
                    with st.expander("📈 View All Attack Probabilities"):
                        st.dataframe(prob_df.style.background_gradient(cmap='RdYlGn_r', subset=['Probability']), 
                                   use_container_width=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                        
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
                    with st.expander("🔍 View Error Details"):
                        import traceback
                        st.code(traceback.format_exc())
    
    # TAB 2: Batch CSV Analysis
    with tab2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-header">📁 Batch CSV File Analysis</div>', unsafe_allow_html=True)
        st.write("Upload a CSV file containing network traffic data for batch intrusion detection")
        
        # File uploader
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'], help="Upload CSV file with network traffic data")
        
        if uploaded_file is not None:
            try:
                # Read CSV
                df_csv = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File uploaded successfully! Found {len(df_csv)} records")
                
                # Show preview
                with st.expander("👀 Preview Data (First 10 rows)"):
                    st.dataframe(df_csv.head(10), use_container_width=True)
                
                # Process button
                if st.button("🚀 SCAN ALL RECORDS", type="primary", use_container_width=True):
                    with st.spinner(f'🔄 Scanning {len(df_csv)} records...'):
                        try:
                            # Make a copy for processing
                            df_process = df_csv.copy()
                            
                            # Drop columns that shouldn't be used for prediction
                            columns_to_drop = ['uid', 'ts', 'attack', 'attack_type', 'id.orig_h', 'id.resp_h']
                            for col in columns_to_drop:
                                if col in df_process.columns:
                                    df_process = df_process.drop(col, axis=1)
                            
                            # Handle missing values
                            if 'service' in df_process.columns:
                                df_process['service'].fillna('Unknown', inplace=True)
                            if 'traffic_direction' in df_process.columns:
                                mode_val = df_process['traffic_direction'].mode()[0] if len(df_process['traffic_direction'].mode()) > 0 else 'L2R'
                                df_process['traffic_direction'].fillna(mode_val, inplace=True)
                            
                            # One-hot encode categorical variables
                            categorical_cols = ['service', 'traffic_direction']
                            categorical_cols = [col for col in categorical_cols if col in df_process.columns]
                            
                            if categorical_cols:
                                df_encoded = pd.get_dummies(df_process, columns=categorical_cols, drop_first=True)
                            else:
                                df_encoded = df_process
                            
                            # Align with expected columns
                            for col in expected_columns:
                                if col not in df_encoded.columns:
                                    df_encoded[col] = 0
                            
                            # Keep only expected columns
                            df_encoded = df_encoded[expected_columns]
                            
                            # Identify column types
                            numerical_cols = [col for col in expected_columns 
                                            if not col.startswith('service_') 
                                            and not col.startswith('traffic_direction_')]
                            
                            categorical_cols_encoded = [col for col in expected_columns 
                                                      if col.startswith('service_') 
                                                      or col.startswith('traffic_direction_')]
                            
                            # Scale numerical columns
                            df_scaled_numerical = scaler.transform(df_encoded[numerical_cols].values)
                            
                            # Combine scaled numerical with categorical
                            df_scaled = np.concatenate([
                                df_scaled_numerical,
                                df_encoded[categorical_cols_encoded].values
                            ], axis=1)
                            
                            all_cols_ordered = numerical_cols + categorical_cols_encoded
                            df_final = pd.DataFrame(df_scaled, columns=all_cols_ordered)
                            df_final = df_final[expected_columns].values
                            
                            # Make predictions
                            predictions = model.predict(df_final)
                            probabilities = model.predict_proba(df_final)
                            
                            # Get attack types and confidence
                            predicted_attacks = label_encoder.inverse_transform(predictions)
                            confidence_scores = np.max(probabilities, axis=1) * 100
                            
                            # Add predictions to original dataframe
                            df_csv['Predicted_Attack'] = predicted_attacks
                            df_csv['Confidence'] = confidence_scores
                            df_csv['Status'] = df_csv['Predicted_Attack'].apply(
                                lambda x: 'Safe' if x.lower() in ['benign', 'normal'] else 'Threat'
                            )
                            
                            # Display results
                            st.markdown('<div class="card" style="margin-top: 2rem;">', unsafe_allow_html=True)
                            st.markdown('<div class="section-header">📊 Scan Results Summary</div>', unsafe_allow_html=True)
                            
                            # Summary metrics
                            total_records = len(df_csv)
                            threat_count = len(df_csv[df_csv['Status'] == 'Threat'])
                            safe_count = len(df_csv[df_csv['Status'] == 'Safe'])
                            threat_percentage = (threat_count / total_records) * 100
                            
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.markdown(f"""
                                    <div class="metric-card" style="background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);">
                                        <div class="metric-label">Total Records</div>
                                        <div class="metric-value">{total_records}</div>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown(f"""
                                    <div class="metric-card" style="background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);">
                                        <div class="metric-label">Threats Detected</div>
                                        <div class="metric-value">{threat_count}</div>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            with col3:
                                st.markdown(f"""
                                    <div class="metric-card" style="background: linear-gradient(135deg, #10b981 0%, #059669 100%);">
                                        <div class="metric-label">Safe Connections</div>
                                        <div class="metric-value">{safe_count}</div>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            with col4:
                                st.markdown(f"""
                                    <div class="metric-card" style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);">
                                        <div class="metric-label">Threat Rate</div>
                                        <div class="metric-value">{threat_percentage:.1f}%</div>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            # Attack distribution
                            st.markdown('<div style="margin-top: 2rem;"><div class="section-header">🎯 Attack Type Distribution</div></div>', unsafe_allow_html=True)
                            
                            attack_counts = df_csv['Predicted_Attack'].value_counts()
                            
                            fig_pie = go.Figure(data=[go.Pie(
                                labels=attack_counts.index,
                                values=attack_counts.values,
                                hole=.4,
                                marker=dict(colors=px.colors.qualitative.Set3)
                            )])
                            
                            fig_pie.update_layout(
                                title="Distribution of Detected Attack Types",
                                height=500,
                                template="plotly_white",
                                font=dict(family="Inter, sans-serif")
                            )
                            
                            st.plotly_chart(fig_pie, use_container_width=True)
                            
                            # Detailed results table
                            st.markdown('<div style="margin-top: 2rem;"><div class="section-header">📋 Detailed Results</div></div>', unsafe_allow_html=True)
                            
                            # Color code by status
                            def color_status(val):
                                if val == 'Threat':
                                    return 'background-color: #fee2e2; color: #991b1b'
                                else:
                                    return 'background-color: #d1fae5; color: #065f46'
                            
                            styled_df = df_csv.style.applymap(color_status, subset=['Status'])
                            st.dataframe(styled_df, use_container_width=True, height=400)
                            
                            # Download results
                            csv_download = df_csv.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Results as CSV",
                                data=csv_download,
                                file_name=f"intrusion_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                            
                            # Show threats only
                            if threat_count > 0:
                                with st.expander(f"⚠️ View All Threats ({threat_count} records)"):
                                    threats_df = df_csv[df_csv['Status'] == 'Threat']
                                    st.dataframe(threats_df, use_container_width=True)
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                        except Exception as e:
                            st.error(f"❌ Error during batch processing: {str(e)}")
                            with st.expander("🔍 View Error Details"):
                                import traceback
                                st.code(traceback.format_exc())
                
            except Exception as e:
                st.error(f"❌ Error reading CSV file: {str(e)}")
                st.info("Please ensure your CSV file has the correct format with required columns")
        
        else:
            # Show expected format
            st.info("📝 **Expected CSV Format:**")
            st.write("Your CSV should contain columns such as:")
            st.code("""
id.orig_p, id.resp_p, proto, service, duration, orig_bytes, resp_bytes, 
conn_state, orig_pkts, resp_pkts, orig_ip_bytes, resp_ip_bytes, 
traffic_direction, missed_bytes, history, local_orig
            """)
            st.write("Optional columns that will be dropped: uid, ts, id.orig_h, id.resp_h, attack, attack_type")
        
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()