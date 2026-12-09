from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from predictor import FEATURES, LABELS, STUDY, HEALTH, DEFAULT, predict, classify, recommendations, evaluate

st.set_page_config(page_title='Student Performance AI', page_icon='🎓', layout='wide')
BASE = Path(__file__).resolve().parent
MODEL = BASE / 'models' / 'best_model.pkl'
DATA = BASE / 'dataset' / 'student-mat.csv'
CYAN = '#39D9F5';
PURPLE = '#A78BFA'
st.markdown('''<style>
    .block-container {max-width: 1500px; padding-top: 4rem !important; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {background: #10182A; border-right: 1px solid #27354D;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color:#2B3955; border-radius:16px; background:#10192B;}
    [data-testid="stMetric"] {background:#172238; border:1px solid #2B3955; padding:15px; border-radius:12px;}
    [data-testid="stMetricValue"] {color:#39D9F5; font-size:1.65rem;}
    [data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {background:linear-gradient(100deg,#39D9F5,#A78BFA); color:#090F1E; border:0; font-weight:700;}
    .kicker {color:#A78BFA; font-size:.78rem; font-weight:700; letter-spacing:.15em;}
    .hero {color:#E8EDF8; font-size:2rem; font-weight:750; margin:0;}
    .subtle {color:#AAB7CD; margin-bottom:1.5rem;}
    </style>''', unsafe_allow_html=True)


@st.cache_resource
def load_model(path, mtime): return joblib.load(path)


@st.cache_data
def analytics(data_path, data_mtime, model_path, model_mtime):
    return evaluate(data_path, load_model(model_path, model_mtime))


def heading(title, subtitle):
    st.markdown('<div class="kicker">ACADEMIC INTELLIGENCE</div>', unsafe_allow_html=True)
    st.title(title);
    st.caption(subtitle)


def score_cards(score):
    level, outcome, risk = classify(score)
    a, b = st.columns(2);
    a.metric('Predicted score', f'{score:.2f}%');
    b.metric('Performance', level)
    a, b = st.columns(2);
    a.metric('Predicted outcome', outcome);
    b.metric('Academic risk', risk)
    st.progress(score / 100);
    st.caption('Customized passing threshold: 33%')


def trend(x, score):
    df = pd.DataFrame({'Stage': ['1 · Assessment 1', '2 · Assessment 2', '3 · Predicted final'],
                       'Score (%)': [x['G1'] * 5, x['G2'] * 5, score]})
    st.bar_chart(df, x='Stage', y='Score (%)', color=CYAN)


with st.sidebar:
    st.markdown('### Student Performance AI')
    st.caption('ACADEMIC ANALYTICS')
    st.divider()
    page = st.radio('Navigation', ['Performance Predictor', 'What-if Analysis', 'Model Analytics'],
                    label_visibility='collapsed')
    st.divider()
    st.caption('Random Forest · UCI Student Performance')

if not MODEL.exists():
    heading('Welcome to Student Performance AI', 'Your academic analytics workspace')
    st.warning('Model file missing. Place best_model.pkl in the models folder, then reload.')
    st.stop()
try:
    model = load_model(str(MODEL), MODEL.stat().st_mtime_ns)
except Exception as exc:
    st.error(
        f'Unable to load the model. Use the same Python and package versions as your original project. Details: {exc}')
    st.stop()
if 'baseline' not in st.session_state: st.session_state.baseline = None

if page == 'Performance Predictor':
    heading('Performance Predictor', 'Estimate academic performance and explore your results.')
    left, right = st.columns([1, 1.15], gap='large')
    with left:
        with st.container(border=True):
            st.subheader('Student information')
            prev = st.session_state.baseline
            x = prev['inputs'] if prev else DEFAULT
            with st.form('student_form'):
                course = st.text_input('Course name', value=prev['course'] if prev else '',
                                       placeholder='Enter your course name')
                a, b = st.columns(2)
                age = a.number_input('Age', 15, 50, int(x['age']))
                study = b.selectbox('Weekly study time', list(STUDY), index=x['studytime'] - 1, format_func=STUDY.get)
                failures = a.number_input('Previous failures', 0, 5, int(x['failures']))
                absences = b.number_input('Absences', 0, 93, int(x['absences']))
                health = a.selectbox('Health condition', list(HEALTH), index=x['health'] - 1, format_func=HEALTH.get)
                support = b.selectbox('Educational support', [0, 1], index=x['schoolsup'],
                                      format_func=lambda v: 'Yes' if v else 'No')
                internet = st.selectbox('Internet access', [1, 0], index=0 if x['internet'] else 1,
                                        format_func=lambda v: 'Yes' if v else 'No')
                g1 = st.number_input('Assessment 1 (%)', 0., 100., float(x['G1'] * 5), step=1.)
                g2 = st.number_input('Assessment 2 (%)', 0., 100., float(x['G2'] * 5), step=1.)
                submit = st.form_submit_button('Predict performance', type='primary', use_container_width=True)
            if submit and not course.strip():
                st.session_state.invalid_course = True
                st.warning("Please enter your course name.")
            elif submit:
                inputs = dict(age=age, studytime=study, failures=failures, absences=absences, schoolsup=support,
                              internet=internet, health=health, G1=g1 / 5, G2=g2 / 5)
                try:
                    score = predict(model, inputs)
                    st.session_state.baseline = {'inputs': inputs, 'score': score, 'course': course.strip()}
                    st.session_state.invalid_course = False
                    st.session_state.scenario_version = st.session_state.get('scenario_version', 0) + 1
                except Exception as exc:
                    st.error(f'Prediction failed: {exc}')
    with right:
        with st.container(border=True):
            st.subheader('Prediction results')
            result = None if st.session_state.get('invalid_course', False) else st.session_state.baseline
            if result is None:
                st.info('Enter your information and select Predict performance to see your dashboard.')
            else:
                st.caption(result['course'] or 'Selected course')
                score_cards(result['score'])
                st.markdown('**Assessment comparison**');
                trend(result['inputs'], result['score'])
        if result:
            with st.container(border=True):
                st.subheader('Personalized recommendations')
                for tip in recommendations(result['inputs'], result['score']): st.markdown('• ' + tip)
                st.caption('Rule-based study suggestions, not causal estimates.')
elif page == 'What-if Analysis':
    heading('What-if Analysis', 'Explore alternative inputs without changing your original prediction.')
    result = st.session_state.baseline
    if result is None:
        st.info('Create a prediction on the Performance Predictor page first.')
    else:
        original = result['inputs'];
        score = result['score']
        left, right = st.columns([1, 1.15], gap='large')
        version = st.session_state.get('scenario_version', 0)
        if st.sidebar.button('Reset scenario'):
            version += 1;
            st.session_state.scenario_version = version
        with left:
            with st.container(border=True):
                st.subheader('Adjust your scenario')
                scenario = original.copy()
                scenario['studytime'] = st.selectbox('Weekly study time', list(STUDY), index=original['studytime'] - 1,
                                                     format_func=STUDY.get, key=f'study{version}')
                scenario['absences'] = st.slider('Absences', 0, 93, int(original['absences']), key=f'abs{version}')
                scenario['G1'] = st.slider('Assessment 1 (%)', 0., 100., float(original['G1'] * 5), step=.1,
                                           key=f'g1{version}') / 5
                scenario['G2'] = st.slider('Assessment 2 (%)', 0., 100., float(original['G2'] * 5), step=.1,
                                           key=f'g2{version}') / 5
                st.caption('All other inputs remain unchanged.')
        with right:
            with st.container(border=True):
                st.subheader('Scenario comparison')
                changed = predict(model, scenario);
                delta = changed - score
                a, b = st.columns(2);
                a.metric('Original prediction', f'{score:.2f}%');
                b.metric('Scenario prediction', f'{changed:.2f}%', f'{delta:+.2f} pp')
                st.bar_chart(pd.DataFrame({'Score (%)': [score, changed]}, index=['Original', 'Scenario']),
                             color=PURPLE)
                st.caption(
                    'Both scores are generated by the same saved model. Changes are simulated associations, not guaranteed improvements.')
                if abs(delta) < .005: st.info('The model predicts no measurable change for these inputs.')
                st.markdown('**Changed inputs**')
                for key in ['studytime', 'absences', 'G1', 'G2']:
                    if scenario[key] != original[key]:
                        fmt = lambda v: STUDY[v] if key == 'studytime' else f'{v * 5:.1f}%' if key in ['G1',
                                                                                                       'G2'] else str(v)
                        st.write(f'{LABELS[key]}: {fmt(original[key])} → {fmt(scenario[key])}')
else:
    heading('Model Analytics', 'Explore the data and understand the machine learning model.')
    a, b = st.columns(2);
    a.metric('Input features', len(FEATURES));
    b.metric('Saved model', type(model).__name__.replace('Regressor', ''))
    with st.container(border=True):
        st.subheader('Feature importance')
        if hasattr(model, 'feature_importances_'):
            names = getattr(model, 'feature_names_in_', FEATURES)
            importance = pd.DataFrame({'Feature': [LABELS.get(k, k) for k in names],
                                       'Importance (%)': model.feature_importances_ * 100}).sort_values(
                'Importance (%)', ascending=False)
            st.bar_chart(importance, x='Feature', y='Importance (%)', color=PURPLE)
            st.dataframe(importance.round(2), hide_index=True, use_container_width=True)
            st.caption('Global model importance is not an individual explanation or evidence of causation.')
        else:
            st.info('This saved model does not expose tree feature importance.')
    with st.container(border=True):
        st.subheader('Dataset & algorithm comparison')
        if not DATA.exists():
            st.info(
                'Copy dataset/student-mat.csv from your original project to unlock dataset statistics and model comparisons.')
        else:
            try:
                df, metrics, ntrain, ntest = analytics(str(DATA), DATA.stat().st_mtime_ns, str(MODEL),
                                                       MODEL.stat().st_mtime_ns)
                a, b, c = st.columns(3);
                a.metric('Student records', len(df));
                b.metric('Training records', ntrain);
                c.metric('Test records', ntest)
                st.dataframe(metrics.round(4), hide_index=True, use_container_width=True)
                st.bar_chart(metrics.set_index('Model')[['MAE (pp)', 'RMSE (pp)']], color=[CYAN, PURPLE])
                st.caption(
                    'Lower MAE and RMSE are better; higher R² is better. Decision Tree and KNN are fitted in memory using the original 80/20 split (seed 42). Saved model is not retrained or overwritten. Comparison assumes the original model was trained using this same dataset and split.')
                st.markdown('**Final score distribution**')
                counts = (df['G3'] * 5).value_counts().sort_index().rename('Students')
                st.bar_chart(counts, color=CYAN)
            except Exception as exc:
                st.error(f'Unable to calculate analytics: {exc}')
st.divider()
st.caption(
    'Educational prototype · Portuguese secondary-school data · Predictions are estimates. Ages outside 15–22 and university use may be outside the training population. The 33% passing threshold is customized; risk labels are heuristic, not calibrated probabilities.')
