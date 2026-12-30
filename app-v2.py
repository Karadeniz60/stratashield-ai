import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from PIL import Image
import json
import re

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

st.set_page_config(
    page_title="StrataShield AI — Structural & Urban Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "buildings" not in st.session_state:
    st.session_state.buildings = [
        {
            "Building": "Mission Terrace Apt.",
            "City / Region": "San Francisco, CA",
            "lat": 37.7599,
            "lon": -122.4148,
            "Score": 84,
            "Status": "Urgent Retrofit / Replacement",
            "Year": 1962,
            "Exterior": 79,
            "Interior": 89,
            "Structural": 82,
        },
        {
            "Building": "Echo Park Manor",
            "City / Region": "Los Angeles, CA",
            "lat": 34.0782,
            "lon": -118.2606,
            "Score": 63,
            "Status": "Retrofit Recommended",
            "Year": 1978,
            "Exterior": 58,
            "Interior": 67,
            "Structural": 64,
        },
        {
            "Building": "Pioneer Square Lofts",
            "City / Region": "Seattle, WA",
            "lat": 47.6015,
            "lon": -122.3343,
            "Score": 77,
            "Status": "Urgent Retrofit / Replacement",
            "Year": 1955,
            "Exterior": 72,
            "Interior": 84,
            "Structural": 74,
        },
        {
            "Building": "Pearl District Residences",
            "City / Region": "Portland, OR",
            "lat": 45.5267,
            "lon": -122.6815,
            "Score": 26,
            "Status": "Low Risk / Safe",
            "Year": 2021,
            "Exterior": 22,
            "Interior": 24,
            "Structural": 32,
        },
        {
            "Building": "Sugar House Plaza",
            "City / Region": "Salt Lake City, UT",
            "lat": 40.7229,
            "lon": -111.8555,
            "Score": 51,
            "Status": "Retrofit Recommended",
            "Year": 1989,
            "Exterior": 46,
            "Interior": 55,
            "Structural": 51,
        },
    ]

if "last_result" not in st.session_state:
    st.session_state.last_result = None


def calculate_structural_score(year, stories, soil_class, basement, soft_story_or_cut, retrofit):
    """Calculates a 0-100 structural & environmental risk score (higher = riskier)."""
    score = 0
    if year < 1975:
        score += 40
    elif year < 1995:
        score += 30
    elif year < 2010:
        score += 18
    else:
        score += 6

    if stories >= 8:
        score += 18
    elif stories >= 5:
        score += 12
    else:
        score += 6


    soil_map = {
        "Site Class A (Hard Rock)": 2,
        "Site Class B (Rock)": 6,
        "Site Class C (Very Dense Soil/Soft Rock)": 12,
        "Site Class D (Stiff Soil)": 20,
        "Site Class E (Soft Clay/Alluvial Soil)": 28,
    }
    score += soil_map.get(soil_class, 12)

    if not basement:
        score += 5
    if soft_story_or_cut:
        score += 25
    if not retrofit:
        score += 4

    return min(100, max(0, score))


def gemini_vision_analysis(api_key, image, img_type="exterior facade"):
    """Analyzes uploaded images using Gemini Vision API."""
    if not HAS_GENAI:
        return None, "google-genai is not installed. (`pip install google-genai`)"

    try:
        client = genai.Client(api_key=api_key)
        prompt = f"""
        You are a senior structural and seismic engineer. Inspect this **{img_type}** image for StrataShield AI.
        Focus on cracks, concrete spalling, rebar corrosion, water intrusion/dampness, soft-story risk, or structural deformation.
        Return your response strictly in the following JSON format (no extra text):
        {{
            "risk_score": <integer between 0 and 100, where 100 is highest risk>,
            "findings": ["finding 1", "finding 2", "finding 3"],
            "summary": "Brief engineering assessment (max 2 sentences)."
        }}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, image],
        )
        text = response.text.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            return data, None
        return None, f"Model did not return valid JSON: {text[:150]}"
    except Exception as e:
        return None, str(e)


def simulated_vision_analysis(img_type="exterior", year=1985):
    """Generates simulated AI findings for demo mode when no API key is provided."""
    base = 74 if year < 1985 else (49 if year < 2010 else 21)
    if img_type == "exterior":
        findings = [
            "Hairline and surface-level cracks detected along the exterior stucco/concrete envelope.",
            "Ground-floor opening ratio suggests potential soft-story vulnerability.",
            "Weathering, moisture staining, and minor coating degradation consistent with building age."
        ] if base >= 49 else [
            "Exterior load-bearing lines appear aligned with no visible structural deformation.",
            "Facade cladding and sealant remain in good condition."
        ]
        summary = "Exterior scan indicates age-related wear. Combined with interior structural imaging for a complete risk profile."
    else:
        findings = [
            "Localized dampness and suspected rebar corrosion near column-beam joints.",
            "Diagonal (~45°) shear crack candidate observed on an interior partition wall.",
            "Ceiling edge water intrusion and early signs of concrete carbonation."
        ] if base >= 49 else [
            "No significant shear or flexural cracks detected on visible interior columns/beams.",
            "Moisture and corrosion indicators remain low."
        ]
        summary = "Interior imaging captures hidden structural risks missed by exterior-only or satellite-based platforms (e.g., ZestyAI)."

    return {
        "risk_score": min(100, max(5, base + np.random.randint(-7, 11))),
        "findings": findings,
        "summary": summary,
    }


with st.sidebar:
    st.title("🛡️ StrataShield AI")
    st.caption("Exterior + Interior & Structural Risk Intelligence")

    st.divider()
    api_key = st.text_input(
        "Gemini API Key (Optional)",
        type="password",
        help="Enter your Gemini API key for live photo analysis. Leave blank to run in Demo/Simulation mode."
    )
    if api_key:
        st.success("Live Gemini Vision AI mode active")
    else:
        st.info("Demo mode active (Simulated AI)")

    st.subheader("🏢 Property Details")
    building_name = st.text_input("Building Name", value="Harbor View Apartments")
    city = st.selectbox(
        "City / Region (US)",
        [
            "San Francisco, CA",
            "Los Angeles, CA",
            "Seattle, WA",
            "Portland, OR",
            "Salt Lake City, UT",
            "San Diego, CA",
            "Other"
        ]
    )
    col_lat, col_lon = st.columns(2)
    with col_lat:
        lat = st.number_input("Latitude", value=37.7749, format="%.4f")
    with col_lon:
        lon = st.number_input("Longitude", value=-122.4194, format="%.4f")

    st.subheader("🧱 Structural & Site Criteria")
    year_built = st.slider("Year Built", 1920, 2026, 1974)
    stories = st.number_input("Number of Stories", min_value=1, max_value=50, value=5)
    soil_class = st.selectbox(
        "Soil / Site Class (ASCE 7)",
        [
            "Site Class A (Hard Rock)",
            "Site Class B (Rock)",
            "Site Class C (Very Dense Soil/Soft Rock)",
            "Site Class D (Stiff Soil)",
            "Site Class E (Soft Clay/Alluvial Soil)",
        ],
        index=3
    )
    has_basement = st.checkbox("Has basement / sub-grade level", value=True)
    has_retrofit = st.checkbox("Seismic retrofit / major renovation (last 10 yrs)", value=False)
    soft_story_flag = st.checkbox("⚠️ Soft-story / compromised column suspected", value=False)


st.title("🛡️ StrataShield AI — Urban Resilience & Structural Risk Platform")
st.markdown(
    "Where exterior-only satellite tools fall short, **StrataShield AI** combines **interior structural imagery**, "
    "**exterior envelope analysis**, and **ASCE 7 site criteria** to deliver building-level risk scores and "
    "**city-wide resilience maps** for authorities and homebuyers."
)

tab1, tab2, tab3 = st.tabs(["📸 1. Building Analysis", "🗺️ 2. Regional Risk Map", "📊 3. Data Export"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Exterior Facade Photo")
        ext_file = st.file_uploader("Upload exterior or street-view image", type=["jpg", "jpeg", "png"], key="ext")
        if ext_file:
            st.image(Image.open(ext_file), caption="Uploaded Exterior View", use_container_width=True)
        else:
            st.info("If no photo is uploaded, demo imaging data will be used.")

    with c2:
        st.subheader("Interior Structural Photo (Core Edge)")
        int_file = st.file_uploader("Upload column, beam, wall, or basement image", type=["jpg", "jpeg", "png"], key="int")
        if int_file:
            st.image(Image.open(int_file), caption="Uploaded Interior View", use_container_width=True)
        else:
            st.info("If no photo is uploaded, demo imaging data will be used.")

    st.divider()
    analyze_btn = st.button("🚀 Run StrataShield AI Analysis & Add to Map", type="primary", use_container_width=True)

    if analyze_btn:
        with st.spinner("Analyzing exterior, interior, and structural parameters..."):
            structural_score = calculate_structural_score(
                year_built, stories, soil_class, has_basement, soft_story_flag, has_retrofit
            )

            ext_err = None
            if api_key and ext_file:
                ext_res, ext_err = gemini_vision_analysis(api_key, Image.open(ext_file), "exterior facade")
                if not ext_res:
                    ext_res = simulated_vision_analysis("exterior", year_built)
            else:
                ext_res = simulated_vision_analysis("exterior", year_built)

            int_err = None
            if api_key and int_file:
                int_res, int_err = gemini_vision_analysis(api_key, Image.open(int_file), "interior structural (columns/beams/walls)")
                if not int_res:
                    int_res = simulated_vision_analysis("interior", year_built)
            else:
                int_res = simulated_vision_analysis("interior", year_built)

            total_score = int(round(ext_res["risk_score"] * 0.30 + int_res["risk_score"] * 0.40 + structural_score * 0.30))

            if total_score >= 70:
                status = "Urgent Retrofit / Replacement"
            elif total_score >= 40:
                status = "Retrofit Recommended"
            else:
                status = "Low Risk / Safe"

            st.session_state.buildings.append({
                "Building": building_name,
                "City / Region": city,
                "lat": lat,
                "lon": lon,
                "Score": total_score,
                "Status": status,
                "Year": year_built,
                "Exterior": ext_res["risk_score"],
                "Interior": int_res["risk_score"],
                "Structural": structural_score,
            })

            st.session_state.last_result = {
                "building_name": building_name,
                "total_score": total_score,
                "status": status,
                "ext_res": ext_res,
                "int_res": int_res,
                "structural_score": structural_score,
                "ext_err": ext_err,
                "int_err": int_err,
            }

    if st.session_state.last_result:
        res = st.session_state.last_result
        if res["ext_err"]:
            st.warning(f"Exterior API fallback to simulation: {res['ext_err']}")
        if res["int_err"]:
            st.warning(f"Interior API fallback to simulation: {res['int_err']}")

        st.success(f"✅ **{res['building_name']}** has been analyzed and added to the regional risk map!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Risk Score", f"{res['total_score']} / 100", res["status"])
        m2.metric("Exterior Risk (30%)", f"{res['ext_res']['risk_score']} / 100")
        m3.metric("Interior Risk (40%)", f"{res['int_res']['risk_score']} / 100")
        m4.metric("Structural Risk (30%)", f"{res['structural_score']} / 100")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("#### 🔍 Exterior Findings")
            st.write(res["ext_res"]["summary"])
            for f in res["ext_res"]["findings"]:
                st.markdown(f"- {f}")
        with r2:
            st.markdown("#### 🏠 Interior Findings")
            st.write(res["int_res"]["summary"])
            for f in res["int_res"]["findings"]:
                st.markdown(f"- {f}")


with tab2:
    st.subheader("🗺️ Regional Urban Resilience & Risk Map")
    st.caption("Red: Urgent Retrofit / Replacement (70–100) • Orange: Retrofit Recommended (40–69) • Green: Low Risk / Safe (0–39)")

    df = pd.DataFrame(st.session_state.buildings)
    center_lat = df["lat"].mean()
    center_lon = df["lon"].mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles="CartoDB dark_matter")

    for _, row in df.iterrows():
        if row["Score"] >= 70:
            color = "red"
        elif row["Score"] >= 40:
            color = "orange"
        else:
            color = "green"

        popup_html = f"""
        <b>{row['Building']}</b> ({row['City / Region']})<br>
        Year Built: {row['Year']}<br>
        <b>Risk Score: {row['Score']}/100</b><br>
        Status: {row['Status']}<br>
        <hr style='margin:4px 0'>
        Exterior: {row['Exterior']} | Interior: {row['Interior']} | Structural: {row['Structural']}
        """
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=10 + (row["Score"] / 15),
            popup=folium.Popup(popup_html, max_width=250),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
        ).add_to(m)

    st_folium(m, width=1100, height=520)


with tab3:
    st.subheader("📊 Evaluated Properties & Risk Dataset")
    df_view = pd.DataFrame(st.session_state.buildings)
    st.dataframe(df_view, use_container_width=True)
    csv_data = df_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Risk Dataset (CSV)",
        data=csv_data,
        file_name="aegiscore_ai_us_risk_dataset.csv",
        mime="text/csv",
    )
