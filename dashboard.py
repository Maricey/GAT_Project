import streamlit as st
from utils import (smiles_to_mol, mol_file_to_mol,
                   draw_molecule, mol_to_tensor_graph, get_model_predictions)

# ----------- General things
st.title('HIV Inhibitor Dashboard')

# ----------- Sidebar
page = st.sidebar.selectbox('Page Navigation', ["Predictor", "Model analysis"])
st.sidebar.markdown("""---""")

if page == "Predictor":
    # ----------- Inputs
    st.markdown("Select input molecule.")
    upload_columns = st.columns([2, 1])

    # File upload
    file_upload = upload_columns[0].expander(label="Upload a mol file")
    uploaded_file = file_upload.file_uploader("Choose a mol file", type=['mol'])

    # Smiles input
    smiles_select = upload_columns[0].expander(label="Specify SMILES string")
    smiles_string = smiles_select.text_input('Enter a valid SMILES string.')

    # Determine loaded molecule
    loaded_molecule = None

    if uploaded_file and smiles_string:
        selection = upload_columns[1].radio("Select input option", ["File", "SMILES"])
        if selection == "File":
            temp_filename = "temp.mol"
            with open(temp_filename, "wb") as f:
                f.write(uploaded_file.getbuffer())
            loaded_molecule = mol_file_to_mol(temp_filename)
        else:
            loaded_molecule = smiles_to_mol(smiles_string)
    elif uploaded_file:
        temp_filename = "temp.mol"
        with open(temp_filename, "wb") as f:
            f.write(uploaded_file.getbuffer())
        loaded_molecule = mol_file_to_mol(temp_filename)
    elif smiles_string:
        loaded_molecule = smiles_to_mol(smiles_string)

    # Display molecule validation and visualization
    if loaded_molecule is None and (smiles_string or uploaded_file):
        st.error("This molecule appears to be invalid :no_entry_sign:")

    if loaded_molecule is not None:
        st.info("This molecule appears to be valid :ballot_box_with_check:")
        pil_img = draw_molecule(loaded_molecule)
        upload_columns[1].image(pil_img)
        submit = upload_columns[1].button("Get predictions")
    else:
        submit = False

    # ----------- Submission
    st.markdown("""---""")
    if submit:
        try:
            with st.spinner(text="Fetching model prediction..."):
                graph = mol_to_tensor_graph(loaded_molecule)
                prediction = get_model_predictions(graph)

            # ----------- Outputs
            outputs = st.columns([2, 1])
            outputs[0].markdown("HIV Inhibitor Prediction: ")

            if prediction == 1:
                outputs[1].success("Yes")
            else:
                outputs[1].error("No")

            prediction_details = st.expander(label="Model details")
            details = prediction_details.columns([2, 1])

            details[0].markdown("Model Name: ")
            details[0].markdown("Model Version: ")
            details[0].markdown("MLflow URI: ")
            details[1].markdown("GraphTransformer")
            details[1].markdown("latest")
            details[1].markdown("models:/GraphTransformer/latest")

        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")
            st.info("Please check:\n- MLflow server is running at http://localhost:5000\n- Model is registered")

else:
    st.markdown("This page is not implemented yet :no_entry_sign:")