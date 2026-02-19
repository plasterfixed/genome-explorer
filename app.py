import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px

st.set_page_config(page_title="Genome Unknown Explorer", layout="wide")

# ---------------- Pipeline ----------------
def run_pipeline(chrom_count, chrom_length, window, step, seed):
    np.random.seed(seed)
    chromosomes = [f"chr{i+1}" for i in range(chrom_count)]
    windows = []

    for chrom in chromosomes:
        seq = ''.join(np.random.choice(list("ACGT"), chrom_length))
        for start in range(0, chrom_length - window + 1, step):
            win_seq = seq[start:start+window]
            windows.append({
                "chrom": chrom,
                "start": start,
                "end": start+window,
                "sequence": win_seq
            })

    df = pd.DataFrame(windows)

    # Simulated biological signals
    df["tf_hits"] = np.random.randint(0,10,len(df))
    df["conservation"] = np.random.random(len(df))
    df["hi_c_contacts"] = np.random.randint(0,20,len(df))
    df["gc"] = df["sequence"].apply(lambda s: 100*(s.count("G")+s.count("C"))/len(s))

    # Scale features
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["gc","tf_hits","conservation","hi_c_contacts"]])
    df[["gc_s","tf_s","cons_s","hic_s"]] = scaled

    # Priority scoring
    df["priority"] = df["gc_s"]*0.25 + df["tf_s"]*0.30 + df["cons_s"]*0.30 + df["hic_s"]*0.15

    # ML functional prediction
    X_train = np.random.rand(500,4)
    y_train = np.random.randint(0,2,500)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(X_train, y_train)
    X_pred = df[["gc","tf_hits","conservation","hi_c_contacts"]].values
    df["ml_prediction"] = clf.predict_proba(X_pred)[:,1]

    df.sort_values("priority", ascending=False, inplace=True)
    return df

# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Simulation Settings")
chrom_count = st.sidebar.slider("Chromosome count", 1, 5, 2)
chrom_length = st.sidebar.slider("Chromosome length", 200, 2000, 800)
window = st.sidebar.slider("Window size", 25, 200, 100)
step = st.sidebar.slider("Step size", 10, 100, 50)
seed = st.sidebar.slider("Random seed", 1, 100, 42)
run_button = st.sidebar.button("🚀 Run Genome Analysis")

# ---------------- Main UI ----------------
st.title("🧬 Genome Unknown-Function Explorer")
st.write("Interactive exploration of potential functional unknown genome regions.")

if run_button:
    with st.spinner("Running genome pipeline..."):
        df = run_pipeline(chrom_count, chrom_length, window, step, seed)
    st.success("Analysis complete!")

    # Top regions table
    st.subheader("🔬 Top Candidate Unknown Regions")
    st.dataframe(df.head(20), use_container_width=True)

    # Priority scatter plot
    st.subheader("🔥 Priority Score Distribution")
    fig = px.scatter(df, x="start", y="priority", color="ml_prediction", facet_row="chrom", height=800)
    st.plotly_chart(fig, use_container_width=True)

    # Feature relationships
    st.subheader("📊 Feature Relationships")
    fig2 = px.scatter_matrix(df, dimensions=["gc","tf_hits","conservation","hi_c_contacts","priority"], color="ml_prediction")
    st.plotly_chart(fig2, use_container_width=True)

    # Download results
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(label="⬇️ Download Results CSV", data=csv, file_name="functional_unknown_regions.csv", mime="text/csv")
else:
    st.info("Adjust settings in the sidebar and click **Run Genome Analysis**.")
