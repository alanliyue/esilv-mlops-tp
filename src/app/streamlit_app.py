import streamlit as st
import pandas as pd
import mlflow.sklearn
import mlflow
from mlflow.tracking import MlflowClient

st.set_page_config(page_title="Titanic ML Explorer")
st.title("🚢 Titanic Model Explorer")

model = mlflow.sklearn.load_model("models:/titanic_model/Production")

st.header("Passenger information")
age = st.slider("Age", 0, 80, 30)
fare = st.slider("Fare", 0.0, 500.0, 50.0)
sex = st.selectbox("Sex", ["male", "female"])
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

input_df = pd.DataFrame([{
    "Age": age,
    "Fare": fare,
    "Sex": sex,
    "Embarked": embarked
}])

if st.button("Predict survival"):
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    st.subheader("Result")
    st.write("Survival:", "✅ Yes" if prediction else "❌ No")
    st.write(f"Probability: {proba:.2f}")

# client = MlflowClient()
# experiment = mlflow.get_experiment_by_name("titanic")
# runs = client.search_runs(
#     experiment_ids=[experiment.experiment_id],
#     order_by=["metrics.test_score DESC"]
# )

# data = [{
#     "run_id": r.info.run_id,
#     "test_score": r.data.metrics.get("test_score"),
#     "n_trees": r.data.params.get("n_trees")
# } for r in runs]

# st.subheader("Experiment history")
# st.dataframe(pd.DataFrame(data))