from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from predictor import FEATURES,LABELS,STUDY,HEALTH,DEFAULT,predict,classify,recommendations,evaluate

st.set_page_config(page_title='Student Performance AI',page_icon='🎓',layout='wide')
BASE=Path(__file__).resolve().parent
MODEL=BASE/'models'/'best_model.pkl'
DATA=BASE/'dataset'/'student-mat.csv'
CYAN='#39D9F5'; PURPLE='#A78BFA'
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
</style>''',unsafe_allow_html=True)

@st.cache_resource
def load_model(path,mtime): return joblib.load(path)
@st.cache_data
def analytics(data_path,data_mtime,model_path,model_mtime):
    return evaluate(data_path,load_model(model_path,model_mtime))

def heading(title,subtitle):
    st.markdown('<div class="kicker">ACADEMIC INTELLIGENCE</div>',unsafe_allow_html=True)
    st.title(title); st.caption(subtitle)

def score_cards(score):
    level,outcome,risk=classify(score)
    a,b=st.columns(2); a.metric('Predicted score',f'{score:.2f}%'); b.metric('Performance',level)
    a,b=st.columns(2); a.metric('Predicted outcome',outcome); b.metric('Academic risk',risk)
    st.progress(score/100); st.caption('Customized passing threshold: 33%')

def trend(x,score):
    df=pd.DataFrame({'Stage':['1 · Assessment 1','2 · Assessment 2','3 · Predicted final'],'Score (%)':[x['G1']*5,x['G2']*5,score]})
    st.bar_chart(df,x='Stage',y='Score (%)',color=CYAN)

def goal_scenarios(model, original, historical):
    """Evaluate a bounded grid of scenarios without modifying the original inputs."""
    from itertools import product

    choices = {
        'studytime': list(range(int(original['studytime']), 5)),
        'schoolsup': sorted({int(original['schoolsup']), 1}),
    }
    if historical:
        absence = int(original['absences'])
        choices['absences'] = sorted({absence, max(0, absence-3), max(0, absence-5), max(0, absence-10)})
        for key in ('G1', 'G2'):
            start = float(original[key])
            choices[key] = sorted({min(20., start + offset) for offset in (0, 1, 2, 3, 4)})
    keys = list(choices)
    scenarios = [dict(original, **dict(zip(keys, values)))
                 for values in product(*(choices[k] for k in keys))]
    frame = pd.DataFrame(scenarios, columns=FEATURES)
    predictions = model.predict(frame)
    baseline = predict(model, original)
    rows = []
    for scenario, raw in zip(scenarios, predictions):
        score = max(0., min(100., float(raw)*5))
        changes = [k for k in keys if scenario[k] != original[k]]
        # Relative change is a simple ranking heuristic, not a learned cost.
        scales = {'studytime':3, 'schoolsup':1, 'absences':10, 'G1':4, 'G2':4}
        effort = sum(abs(scenario[k]-original[k])/scales[k] for k in changes)
        rows.append(dict(inputs=scenario, score=score, changes=changes, effort=effort))
    singles = []
    for key in keys:
        candidates = [r for r in rows if r['changes']==[key] and r['score']>baseline+0.005]
        if candidates:
            singles.append(max(candidates, key=lambda r:(r['score'], -r['effort'])))
    singles.sort(key=lambda r:r['score'], reverse=True)
    return baseline, rows, singles


def goal_value(key, value):
    if key == 'studytime': return STUDY[value]
    if key == 'schoolsup': return 'Yes' if value else 'No'
    if key in ('G1','G2'): return f'{value*5:g}%'
    return str(value)


def goal_planner(model):
    heading('Academic Goal Planner','Set a target and explore model-driven areas for improvement.')
    result = st.session_state.baseline
    if result is None or st.session_state.get('invalid_course',False):
        st.info('Create a valid prediction on the Performance Predictor page first.')
        return
    original = result['inputs']
    current = result['score']
    version = st.session_state.get('scenario_version',0)
    st.caption('Course: ' + result['course'])
    with st.container(border=True):
        a,b,c = st.columns(3)
        a.metric('Current prediction',f'{current:.2f}%')
        target = b.number_input('Target score (%)',min_value=0.,max_value=100.,value=float(min(100,max(80,current))),step=1.,key=f'goal_target_{version}')
        c.metric('Improvement needed',f'{max(0,target-current):.2f} pp')
        historical = st.checkbox('Include hypothetical changes to previous assessments and absences',key=f'goal_history_{version}')
        st.caption('Study time and educational support are explored by default. Previous grades and recorded absences cannot be changed retroactively. Hypothetical mode tests up to +20 percentage points per assessment and up to 10 fewer absences.')
        submitted = st.button('Find improvement plan',type='primary',use_container_width=True)
    signature = (version,float(target),historical)
    if submitted:
        with st.spinner('Evaluating scenarios using Random Forest...'):
            try:
                baseline,rows,singles = goal_scenarios(model,original,historical)
                st.session_state.goal_results = (signature,baseline,rows,singles)
            except Exception as exc:
                st.session_state.pop('goal_results',None)
                st.error(f'Unable to evaluate scenarios: {exc}')
    saved = st.session_state.get('goal_results')
    if not saved or saved[0] != signature:
        st.info('Select Find improvement plan to evaluate the current goal settings.')
        return
    _,baseline,rows,singles = saved
    feasible = [r for r in rows if r['score'] >= target-1e-9]
    if feasible:
        selected = min(feasible,key=lambda r:(len(r['changes']),r['effort'], -r['score']))
    else:
        selected = max(rows,key=lambda r:(r['score'],-len(r['changes']),-r['effort']))
    with st.container(border=True):
        st.subheader('Suggested goal scenario')
        a,b,c=st.columns(3)
        a.metric('Scenario prediction',f"{selected['score']:.2f}%",f"{selected['score']-baseline:+.2f} pp")
        b.metric('Target',f'{target:.2f}%')
        c.metric('Scenarios tested',len(rows))
        if baseline >= target:
            st.success('Your current prediction already meets the target.')
        elif feasible:
            st.success('A tested scenario meets your target.')
        else:
            st.warning('No tested scenario reaches your target. Showing the best prediction found within the tested ranges.')
        if selected['changes']:
            st.dataframe(pd.DataFrame([{'Area':LABELS[k],'Current':goal_value(k,original[k]),'Suggested scenario':goal_value(k,selected['inputs'][k])} for k in selected['changes']]),hide_index=True,use_container_width=True)
        else:
            st.info('No changes are needed or no tested changes improve the prediction.')
        st.bar_chart(pd.DataFrame({'Score (%)':[baseline,selected['score'],target]},index=['1 · Current','2 · Scenario','3 · Target']),color=CYAN)
        st.caption('For a reachable target, the search prefers fewer changed inputs, then smaller normalized changes. This is a bounded search, not a guarantee or a causal estimate.')
    with st.container(border=True):
        st.subheader('Areas to improve — ranked by model impact')
        if singles:
            impact = pd.DataFrame([{'Area':LABELS[r['changes'][0]],'Current':goal_value(r['changes'][0],original[r['changes'][0]]),'Suggested scenario':goal_value(r['changes'][0],r['inputs'][r['changes'][0]]),'Estimated gain (pp)':round(r['score']-baseline,2)} for r in singles])
            st.dataframe(impact,hide_index=True,use_container_width=True)
            st.bar_chart(impact,x='Area',y='Estimated gain (pp)',color=PURPLE)
        else:
            st.info('No individual change tested produced a positive model prediction difference.')
        st.caption('Each gain changes only one input. Gains cannot simply be added together. Historical changes are hypothetical; focus on achievable study habits and support. The model was trained on secondary-school data, so these estimates are not guaranteed.')


with st.sidebar:
    st.markdown('### Student Performance AI')
    st.caption('ACADEMIC ANALYTICS')
    st.divider()
    page=st.radio('Navigation',['Performance Predictor','What-if Analysis','Academic Goal Planner','Model Analytics'],label_visibility='collapsed')
    st.divider()
    st.caption('Random Forest · UCI Student Performance')

if not MODEL.exists():
    heading('Welcome to Student Performance AI','Your academic analytics workspace')
    st.warning('Model file missing. Place best_model.pkl in the models folder, then reload.')
    st.stop()
try:
    model=load_model(str(MODEL),MODEL.stat().st_mtime_ns)
except Exception as exc:
    st.error(f'Unable to load the model. Use the same Python and package versions as your original project. Details: {exc}')
    st.stop()
if 'baseline' not in st.session_state: st.session_state.baseline=None

if page=='Performance Predictor':
    heading('Performance Predictor','Estimate academic performance and explore your results.')
    left,right=st.columns([1,1.15],gap='large')
    with left:
        with st.container(border=True):
            st.subheader('Student information')
            prev=st.session_state.baseline
            x=prev['inputs'] if prev else DEFAULT
            with st.form('student_form'):
                course = st.text_input('Course name', value=prev['course'] if prev else '',
                                       placeholder='Enter your course name')
                a,b=st.columns(2)
                age=a.number_input('Age',15,50,int(x['age']))
                study=b.selectbox('Weekly study time',list(STUDY),index=x['studytime']-1,format_func=STUDY.get)
                failures=a.number_input('Previous failures',0,5,int(x['failures']))
                absences=b.number_input('Absences',0,93,int(x['absences']))
                health=a.selectbox('Health condition',list(HEALTH),index=x['health']-1,format_func=HEALTH.get)
                support=b.selectbox('Educational support',[0,1],index=x['schoolsup'],format_func=lambda v:'Yes' if v else 'No')
                internet=st.selectbox('Internet access',[1,0],index=0 if x['internet'] else 1,format_func=lambda v:'Yes' if v else 'No')
                g1=st.number_input('Assessment 1 (%)',0.,100.,float(x['G1']*5),step=1.)
                g2=st.number_input('Assessment 2 (%)',0.,100.,float(x['G2']*5),step=1.)
                submit=st.form_submit_button('Predict performance',type='primary',use_container_width=True)
            if submit and not course.strip():
                st.session_state.invalid_course = True
                st.warning("Please enter your course name.")
            elif submit:
                inputs=dict(age=age,studytime=study,failures=failures,absences=absences,schoolsup=support,internet=internet,health=health,G1=g1/5,G2=g2/5)
                try:
                    score=predict(model,inputs)
                    st.session_state.baseline={'inputs':inputs,'score':score,'course':course.strip()}
                    st.session_state.invalid_course = False
                    st.session_state.scenario_version=st.session_state.get('scenario_version',0)+1
                except Exception as exc: st.error(f'Prediction failed: {exc}')
    with right:
        with st.container(border=True):
            st.subheader('Prediction results')
            result=None if st.session_state.get('invalid_course',False) else st.session_state.baseline
            if result is None: st.info('Enter your information and select Predict performance to see your dashboard.')
            else:
                st.caption(result['course'] or 'Selected course')
                score_cards(result['score'])
                st.markdown('**Assessment comparison**'); trend(result['inputs'],result['score'])
        if result:
            with st.container(border=True):
                st.subheader('Personalized recommendations')
                for tip in recommendations(result['inputs'],result['score']): st.markdown('• '+tip)
                st.caption('Rule-based study suggestions, not causal estimates.')
elif page=='What-if Analysis':
    heading('What-if Analysis','Explore alternative inputs without changing your original prediction.')
    result=st.session_state.baseline
    if result is None: st.info('Create a prediction on the Performance Predictor page first.')
    else:
        original=result['inputs']; score=result['score']
        left,right=st.columns([1,1.15],gap='large')
        version=st.session_state.get('scenario_version',0)
        if st.sidebar.button('Reset scenario'):
            version+=1; st.session_state.scenario_version=version
        with left:
            with st.container(border=True):
                st.subheader('Adjust your scenario')
                scenario=original.copy()
                scenario['studytime']=st.selectbox('Weekly study time',list(STUDY),index=original['studytime']-1,format_func=STUDY.get,key=f'study{version}')
                scenario['absences']=st.slider('Absences',0,93,int(original['absences']),key=f'abs{version}')
                scenario['G1']=st.slider('Assessment 1 (%)',0.,100.,float(original['G1']*5),step=.1,key=f'g1{version}')/5
                scenario['G2']=st.slider('Assessment 2 (%)',0.,100.,float(original['G2']*5),step=.1,key=f'g2{version}')/5
                st.caption('All other inputs remain unchanged.')
        with right:
            with st.container(border=True):
                st.subheader('Scenario comparison')
                changed=predict(model,scenario); delta=changed-score
                a,b=st.columns(2); a.metric('Original prediction',f'{score:.2f}%'); b.metric('Scenario prediction',f'{changed:.2f}%',f'{delta:+.2f} pp')
                st.bar_chart(pd.DataFrame({'Score (%)':[score,changed]},index=['Original','Scenario']),color=PURPLE)
                st.caption('Both scores are generated by the same saved model. Changes are simulated associations, not guaranteed improvements.')
                if abs(delta)<.005: st.info('The model predicts no measurable change for these inputs.')
                st.markdown('**Changed inputs**')
                for key in ['studytime','absences','G1','G2']:
                    if scenario[key]!=original[key]:
                        fmt=lambda v: STUDY[v] if key=='studytime' else f'{v*5:.1f}%' if key in ['G1','G2'] else str(v)
                        st.write(f'{LABELS[key]}: {fmt(original[key])} → {fmt(scenario[key])}')
elif page=='Academic Goal Planner':
    goal_planner(model)
else:
    heading('Model Analytics','Explore the data and understand the machine learning model.')
    a,b=st.columns(2); a.metric('Input features',len(FEATURES)); b.metric('Saved model',type(model).__name__.replace('Regressor',''))
    with st.container(border=True):
        st.subheader('Feature importance')
        if hasattr(model,'feature_importances_'):
            names=getattr(model,'feature_names_in_',FEATURES)
            importance=pd.DataFrame({'Feature':[LABELS.get(k,k) for k in names],'Importance (%)':model.feature_importances_*100}).sort_values('Importance (%)',ascending=False)
            st.bar_chart(importance,x='Feature',y='Importance (%)',color=PURPLE)
            st.dataframe(importance.round(2),hide_index=True,use_container_width=True)
            st.caption('Global model importance is not an individual explanation or evidence of causation.')
        else: st.info('This saved model does not expose tree feature importance.')
    with st.container(border=True):
        st.subheader('Dataset & algorithm comparison')
        if not DATA.exists(): st.info('Copy dataset/student-mat.csv from your original project to unlock dataset statistics and model comparisons.')
        else:
            try:
                df,metrics,ntrain,ntest=analytics(str(DATA),DATA.stat().st_mtime_ns,str(MODEL),MODEL.stat().st_mtime_ns)
                a,b,c=st.columns(3); a.metric('Student records',len(df)); b.metric('Training records',ntrain); c.metric('Test records',ntest)
                st.dataframe(metrics.round(4),hide_index=True,use_container_width=True)
                st.bar_chart(metrics.set_index('Model')[['MAE (pp)','RMSE (pp)']],color=[CYAN,PURPLE])
                st.caption('Lower MAE and RMSE are better; higher R² is better. Decision Tree and KNN are fitted in memory using the original 80/20 split (seed 42). Saved model is not retrained or overwritten. Comparison assumes the original model was trained using this same dataset and split.')
                st.markdown('**Final score distribution**')
                counts=(df['G3']*5).value_counts().sort_index().rename('Students')
                st.bar_chart(counts,color=CYAN)
            except Exception as exc: st.error(f'Unable to calculate analytics: {exc}')
st.divider()
st.caption('Educational prototype · Portuguese secondary-school data · Predictions are estimates. Ages outside 15–22 and university use may be outside the training population. The 33% passing threshold is customized; risk labels are heuristic, not calibrated probabilities.')
