# Student Performance Predictor V2

Separate upgraded Streamlit project. Original desktop and training scripts are copied unchanged; web_app_original.py preserves the uploaded web app.

## Windows setup
1. Extract this ZIP into a NEW folder, not your original project.
2. The original model and recovered dataset are included in `models/` and `dataset/`. No copying or retraining is necessary. Only use trusted model pickle files.
3. Open the new folder in VS Code. Use the same Python version as your working original. Create a separate environment:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run web_app.py --server.port 8502
```

Or run with the original project's Python interpreter by specifying its full path; do not edit original files. The requirements are copied from your working project. If the pinned versions fail to install, check the original environment and Python version.

The new web app provides three sidebar pages. It retains the original nine inputs, percentage conversion, performance labels and passing threshold. The scenario page uses the saved model live. Analytics reads the saved model and fits comparison models in memory only; it never writes the model. No need to run train_models.py. The original desktop scripts are retained; their extra plotting dependency matplotlib is not needed for the web application.

## Deployment
No GitHub push has been performed. Use a NEW repository and separate Streamlit deployment if you want the original live application to stay intact. Select web_app.py as entry point.

## Verification
The supplied model was loaded and prediction, scenario and dataset evaluation functions were tested in the verification environment (scikit-learn 1.8.0, versus the original model version 1.9.1). Use the original pinned environment for reliable results. Full Streamlit browser testing was not performed because Streamlit was not installed in the verification environment.
