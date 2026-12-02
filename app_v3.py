from pathlib import Path
import json, re, base64
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import simulation as sim
from simulation_v3 import HybridSimulation

HYBRID = "MADQN + A* recovery"

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='MultiRobot | Warehouse Lab', page_icon='🤖', layout='wide')
st.markdown('''<style>
.block-container{max-width:1420px;padding-top:2.3rem;padding-bottom:3rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #dce5ee;border-radius:16px;padding:16px 19px;box-shadow:0 3px 12px rgba(23,40,61,.035)}
[data-testid="stMetricLabel"]{color:#52677d;font-weight:600}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-.04em;color:#17283d}
[data-testid="stSidebar"]{border-right:1px solid #dce5ee}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #dce5ee;border-radius:18px;padding:8px;overflow:hidden}
.stButton button{border-radius:10px;min-height:42px;font-weight:600}
.lab-eyebrow{color:#42638a;font-size:.74rem;letter-spacing:.14em;font-weight:700;margin-bottom:.45rem}
.lab-header{padding:1.1rem 0 .6rem;border-bottom:1px solid #dce5ee;margin-bottom:1.15rem}
.lab-header h1{font-size:clamp(1.9rem,3.2vw,2.8rem);letter-spacing:-.045em;margin:0;padding:0;line-height:1.14}
.lab-header p{color:#52677d;font-size:.92rem;margin:.5rem 0 1rem}
@media(prefers-color-scheme:dark){[data-testid="stMetric"],[data-testid="stPlotlyChart"]{box-shadow:none}}
</style>''', unsafe_allow_html=True)

def heading(kicker,title,subtitle):
    st.markdown(f'<div class="lab-header"><div class="lab-eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

COLORS = {'Robot 1':'#3478f6','Robot 2':'#ef9934','Robot 3':'#20a77c'}

@st.cache_resource
def model():
    return sim.load_saved_model()

@st.cache_data
def notebook():
    return json.loads((ROOT/'MultiRobot_Project_Cell196.ipynb').read_text(encoding='utf-8'))['cells']

def new_run(mode):
    if mode == 'A* visual demo':
        return sim.VisualSimulation()
    if mode == HYBRID:
        return HybridSimulation(model())
    return sim.MADQNSimulation(model())

def chart(run):
    fig = go.Figure(go.Heatmap(z=run.grid, x=list(range(10)),y=list(range(10)), zmin=0,zmax=1,
        colorscale=[[0,'#edf2f7'],[0.49,'#edf2f7'],[0.5,'#64748b'],[1,'#64748b']], showscale=False,
        xgap=2,ygap=2,hovertemplate='Row %{y}, column %{x}<extra></extra>'))
    for n,p in run.positions.items():
        color=COLORS[n]; route=run.routes.get(n)
        trace=[h[n] for h in run.history]
        fig.add_trace(go.Scatter(x=[p[1] for p in trace],y=[p[0] for p in trace],mode='lines',line=dict(color=color,width=3),opacity=.35,showlegend=False,hoverinfo='skip'))
        if route:
            fig.add_trace(go.Scatter(x=[p[1] for p in route],y=[p[0] for p in route],mode='lines',line=dict(color=color,dash='dot',width=2.5),showlegend=False,hoverinfo='skip'))
        g=sim.GOALS[n]; pickup=sim.task_assignments[n]['pickup']
        fig.add_trace(go.Scatter(x=[pickup[1]],y=[pickup[0]],mode='markers',marker=dict(symbol='square-open',size=14,color='#c18a13',line=dict(width=2)),showlegend=False,name=f'{n} pickup'))
        fig.add_trace(go.Scatter(x=[g[1]],y=[g[0]],mode='markers',marker=dict(symbol='star',size=21,color=color,line=dict(color='white',width=1)),showlegend=False,name=f'{n} goal'))
        fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers+text',text=[n[-1]],textfont=dict(color='white',size=13),textposition='middle center',marker=dict(size=28,color=color,line=dict(color='white',width=2)),name=n))
    if run.dynamic:
        fig.add_trace(go.Scatter(x=[p[1] for p in run.dynamic],y=[p[0] for p in run.dynamic],mode='markers',marker=dict(symbol='x',color='#ef4444',size=19),name='Added obstacle'))
    fig.update_layout(height=610, margin=dict(l=44,r=20,t=20,b=70),legend=dict(orientation='h',y=-.11,x=.5,xanchor='center'),xaxis=dict(title='Column',tickmode='linear',tick0=0,dtick=1,range=[-.5,9.5],fixedrange=True,constrain='domain',showgrid=False,zeroline=False),yaxis=dict(title='Row',tickmode='linear',tick0=0,dtick=1,range=[9.5,-.5],scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain',showgrid=False,zeroline=False),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    return fig

st.sidebar.title('Warehouse Lab')
st.sidebar.caption('AUTONOMOUS SYSTEMS / RESEARCH')
page=st.sidebar.radio('Workspace',['Live simulation','Saved notebook results','Project notes'])
st.sidebar.caption('MultiRobot · A* / MADQN / Hybrid · Python')

if page == 'Live simulation':
    heading('01 / LIVE SIMULATION','MultiRobot Intelligence','Autonomous warehouse · interactive research demonstrator')
    mode=st.sidebar.radio('Algorithm',['A* visual demo','MADQN saved policy',HYBRID])
    if st.session_state.get('mode') != mode or 'run' not in st.session_state:
        try:
            st.session_state.run = new_run(mode)
        except Exception as e:
            st.error(f'Model/environment could not be loaded: {e}'); st.stop()
        st.session_state.mode=mode; st.session_state.running=False
    if mode=='A* visual demo':
        st.info('Original CELL 188/190 navigation demo. Stars are destinations; squares are pickup points for reference. Reaching a star here is not a verified pickup-and-delivery task.')
    elif mode == HYBRID:
        st.info('CELL 147 → 149C → 149D: run the saved MADQN policy first, then recover Robot 2 with A* if it is carrying an undelivered package. No retraining. Other robots wait during recovery.')
    else:
        st.info('Saved MADQN weights + recovered original training environment. No A* fallback, no retraining. Incomplete deliveries are displayed as such.')
    speed=st.sidebar.select_slider('Simulation speed',options=['Slow','Normal','Fast'],value='Normal',key='simulation_speed')
    interval={'Slow':1.0,'Normal':0.5,'Fast':0.2}[speed]
    st.sidebar.caption('Speed changes playback only, not the algorithms.')
    @st.fragment(run_every=interval if st.session_state.running else None)
    def live():
        run=st.session_state.run
        if st.session_state.running and not run.done:
            run.step()
        if run.done and st.session_state.running:
            st.session_state.running=False
            st.rerun()
        a,b,c,d=st.columns(4)
        a.metric('Robots',len(run.positions)); b.metric('Goals reached' if mode=='A* visual demo' else 'Deliveries',f'{sum(run.completed.values())}/{len(run.positions)}'); c.metric('Steps',run.steps); d.metric('Observed conflicts',run.collisions)
        st.progress(sum(run.completed.values())/len(run.positions),text=f'{sum(run.completed.values())} of {len(run.positions)} '+('destinations reached' if mode=='A* visual demo' else 'deliveries completed'))
        if mode == HYBRID:
            st.caption(f'Phase: {run.phase} · MADQN steps: {run.policy_steps} · A* recovery steps: {run.recovery_steps}')
            if run.policy_deliveries is not None:
                st.caption(f'Deliveries before recovery: {run.policy_deliveries}/3 · MADQN reward: {run.policy_reward:.1f} · A* recovery reward: {run.recovery_reward:.1f} · Action agreements: {run.agreements}/{run.recovery_steps}')
        main,side=st.columns([1.85,1],gap='large')
        with main:
            st.subheader('Warehouse map')
            st.plotly_chart(chart(run),use_container_width=True,config={'displayModeBar':False,'scrollZoom':False})
            st.caption('Solid faint lines: executed movement · dotted lines: current A* routes · stars: goals · squares: pickup points.')
        with side:
            st.subheader('Simulation controls')
            x,y=st.columns(2)
            if x.button('▶ Start',disabled=st.session_state.running or run.done,use_container_width=True,type='primary'):
                st.session_state.running=True; st.rerun()
            if y.button('⏸ Pause',disabled=not st.session_state.running,use_container_width=True):
                st.session_state.running=False; st.rerun()
            x,y=st.columns(2)
            if x.button('Next step',disabled=st.session_state.running or run.done,use_container_width=True):
                run.step(); st.rerun()
            if y.button('Reset',use_container_width=True):
                st.session_state.run=new_run(mode);st.session_state.running=False;st.rerun()
            if mode=='A* visual demo':
                st.subheader('Dynamic obstacles')
                r,c=st.columns(2)
                row=r.number_input('Row',min_value=0,max_value=9,value=0,step=1)
                col=c.number_input('Column',min_value=0,max_value=9,value=4,step=1)
                if st.button('Add & replan',disabled=st.session_state.running,use_container_width=True):
                    run.add_obstacle((int(row),int(col)));st.rerun()
            else:
                st.metric('Cumulative reward',f'{run.reward:.1f}')
                if mode == HYBRID:
                    st.metric('A* recovery steps',run.recovery_steps)
                    st.caption('Combined reward includes both phases; it is not the original MADQN-only reward.')
            st.subheader('Robot status')
            for n,p in run.positions.items():
                status='Reached goal' if run.completed[n] else 'Navigating'
                if mode!='A* visual demo':
                    status='Delivered' if run.completed[n] else 'Carrying' if run.carrying[n] else 'Pickup pending'
                with st.container(border=True):
                    left,right=st.columns([1,1])
                    left.markdown(f'**{n}**')
                    right.caption(f'Row {p[0]} · Col {p[1]}')
                    st.caption(('✓ ' if run.completed[n] else '· ')+status)
            st.text(run.message)
            if run.done:
                if all(run.completed.values()): st.success('All destinations reached.' if mode=='A* visual demo' else 'All deliveries completed.')
                else: st.warning('Run ended with incomplete goals or deliveries.')
                st.caption('Reset to start again.')
    live()

elif page=='Saved notebook results':
    st.session_state.running=False
    heading('02 / RESEARCH ARCHIVE','Research results archive','Original saved outputs, not recalculated. Python source is hidden.')
    try: cells=notebook()
    except Exception as e: st.error(str(e));st.stop()
    entries=[(i,c) for i,c in enumerate(cells) if c.get('outputs')]
    def label(i):
        source=''.join(cells[i].get('source',[])); first=next((l.strip().lstrip('# ') for l in source.splitlines() if l.strip()),'Output')
        return f'{i+1:03d} · {first[:100]}'
    kind=st.radio('Show',['Visual results','All saved outputs','Saved images','Saved HTML / animations','Jupyter widgets'],horizontal=True)
    types={'Visual results':{'image/png','image/jpeg','text/html','application/vnd.jupyter.widget-view+json'},'Saved images':{'image/png','image/jpeg'},'Saved HTML / animations':{'text/html'},'Jupyter widgets':{'application/vnd.jupyter.widget-view+json'}}
    if kind in types:
        entries=[(i,c) for i,c in entries if any(set(o.get('data',{})) & types[kind] for o in c['outputs'])]
    search=st.text_input('Find a result',placeholder='e.g. animation, CELL 150, benchmark')
    if search.strip():
        entries=[(i,c) for i,c in entries if search.casefold().strip() in label(i).casefold() or search.casefold().strip() in ''.join(c.get('source',[])).casefold()]
    st.caption(f'{len(entries)} matching notebook cells')
    if not entries:
        st.info('No matching results. Change the filter or search.')
        st.stop()
    choice=st.selectbox('Notebook result', [i for i,c in entries],format_func=label)
    allow_html=st.checkbox('Enable saved interactive HTML for this view (only if you trust the notebook)',value=False)
    for o in cells[choice]['outputs']:
        data=o.get('data',{}); typ=o.get('output_type')
        if 'application/vnd.jupyter.widget-view+json' in data:
            st.warning('Original Jupyter widget requires a Jupyter kernel. Its controls are not replayed from saved output. Use Live simulation for the rebuilt controls.')
        elif 'image/png' in data: st.image(base64.b64decode(''.join(data['image/png'])))
        elif 'image/jpeg' in data: st.image(base64.b64decode(''.join(data['image/jpeg'])))
        elif 'text/html' in data:
            if allow_html: components.html(''.join(data['text/html']),height=760,scrolling=True)
            else: st.info('Saved HTML/animation available. Enable the checkbox to render it.')
        elif typ=='stream': st.text(''.join(o.get('text',[])))
        elif typ=='error': st.code('\n'.join(o.get('traceback',[])),language=None)
        elif 'text/plain' in data: st.text(''.join(data['text/plain']))

else:
    st.session_state.running=False
    heading('03 / DOCUMENTATION','Project notes','Methods, sources and limitations of the research demonstrator.')
    st.markdown('''**Source:** MultiRobot_Project_Cell196.ipynb · 259 cells.

- A* demo: recovery cell 143, map from cells 179/182, movement from cell 190. Two blocked goal cells were cleared in the original demonstration copy; the training map remains unchanged.
- MADQN: saved model selected in cell 174, original environment from cell 143, greedy inference as in cell 147. Observed conflicts count actual same-cell/swap outcomes, not blocked attempts.
- Archive: previously saved plots, logs and animations. Jupyter widgets require their own kernel; auction and moving-obstacle experiments are archived rather than integrated into the live panel.
- Hybrid: CELL 147 policy followed by CELL 149C/149D recovery for Robot 2 only, using a fresh environment with restored positions, carrying flags and completion flags. Total steps include both phases. This is not a separate multi-episode benchmark.
- No notebook execution, no weight modification and no model training occurs when opening this app.
- This is a research demonstration, not an industrial robot safety controller.''')
